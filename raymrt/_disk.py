"""Disposable, trusted local geometry snapshots. No Python object deserialization."""
import hashlib
import json
import mmap
import os
from pathlib import Path
import platform
import struct
import tempfile
import warnings
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from .pedestrian import Pedestrians
from .visibility import Visibility, as_visibility

_BLOCK = 32 << 20
_FOOTER = struct.Struct('<QI8s')
_MAGIC = b'RAYGEO01'


def fingerprint(key):
    digest, device, stream, dtype, *rest = key
    lib, trace, flags = rest[-3:]
    hw = (torch.cuda.get_device_name(device), torch.cuda.get_device_capability(device)) if device.type == 'cuda' else platform.machine()
    h = hashlib.sha256(digest)
    h.update(repr((device.type, hw, dtype, rest[:-3], trace, sorted(flags),
                   torch.__version__, torch.version.cuda, np.__version__,
                   torch.are_deterministic_algorithms_enabled(), torch.get_default_dtype())).encode())
    for name in ('_disk', '_geometry_cache', 'geometry', 'rasters', 'pedestrian', 'visibility',
                 'rays', '_native', '_cpu_trace', 'device'):
        h.update(Path(__file__).with_name(name+'.py').read_bytes())
    if lib:
        h.update(Path(lib).read_bytes())
    return h.hexdigest()


def _encode(value, ped):
    if not ped:
        return [dict(zip(('target','crown','through'),as_visibility(value)))]
    return [{k:v for k,v in vars(w).items() if k not in ('scene','crown_terms')} for w in value]


def _decode(records, scene):
    if scene is None:
        r, = records
        return r['target'] if r['crown'] is None else Visibility(**r)
    walkers = []
    for r in records:
        w = object.__new__(Pedestrians)
        vars(w).update(r)
        w.scene, w.crown_terms = scene, []
        walkers.append(w)
    return walkers


def _write(path, value, ped):
    path.parent.mkdir(parents=True,exist_ok=True)
    records = _encode(value,ped)
    seen, arrays = {}, []
    # Stream bounded slices even for a multi-GiB surface table.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            for r in records:
                for name,t in r.items():
                    if not torch.is_tensor(t):
                        if t is not None and type(t) not in (int,bool):
                            raise ValueError('unsupported geometry metadata')
                        continue
                    if id(t) not in seen:
                        seen[id(t)] = len(arrays)
                        flat = t.detach().reshape(-1)
                        checks = []
                        arrays.append((list(t.shape),flat[:0].cpu().numpy().dtype.str,checks))
                        for part in flat.split(_BLOCK//t.element_size()):
                            raw = memoryview(part.contiguous().cpu().numpy()).cast('B')
                            if len(raw):
                                checks.append(zlib.crc32(raw))
                                f.write(raw)
                    r[name] = [seen[id(t)]]
            data = json.dumps([path.name,records,arrays],separators=(',',':')).encode()
            f.write(data)
            f.write(_FOOTER.pack(len(data),zlib.crc32(data),_MAGIC))
            f.close()
            os.replace(temp,path)
        finally:
            temp.unlink(missing_ok=True)


def _load(path,device,scene):
    with path.open('rb') as f:
        f.seek(-_FOOTER.size,2)
        length,crc,magic = _FOOTER.unpack(f.read(_FOOTER.size))
        if magic!=_MAGIC or length > 64<<20:
            raise ValueError('invalid header')
        end = f.seek(-_FOOTER.size-length,2)
        data = f.read(length)
        if zlib.crc32(data)!=crc:
            raise ValueError('bad manifest')
        key,records,arrays = json.loads(data)
        if key!=path.name:
            raise ValueError('incorrect cache identity')
        # A private mapping lets CPU tensors outlive the file and isolates writes.
        mapped = mmap.mmap(f.fileno(),0,access=mmap.ACCESS_COPY)
    tensors, offset = [], 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for shape,dtype,checks in arrays:
            a = np.ndarray(shape,dtype=dtype,buffer=mapped,offset=offset)
            offset += a.nbytes
            if offset>end or a.dtype.kind not in 'iufb':
                raise ValueError('bad tensor')
            raw = memoryview(a.reshape(-1)).cast('B')
            jobs = [pool.submit(zlib.crc32,raw[i:i+_BLOCK]) for i in range(0,len(raw),_BLOCK)]
            t = torch.from_numpy(a).to(device)
            if [j.result() for j in jobs]!=checks:
                raise ValueError('bad geometry block')
            tensors.append(t)
    if offset!=end:
        raise ValueError('incorrect snapshot length')
    for r in records:
        for k,v in r.items():
            if isinstance(v,list):
                r[k] = tensors[v[0]]
    return _decode(records,scene)


def cached(directory, name, device, build, scene=None):
    path = Path(directory)/(name+'.raygeo')
    try:
        return _load(path, device, scene), True
    except FileNotFoundError:
        pass
    except (OSError, ValueError, KeyError, IndexError, TypeError, OverflowError, struct.error) as exc:
        warnings.warn(f'Rebuilding invalid geometry {path}: {exc}')
    value = build()
    try:
        _write(path,value,scene is not None)
    except (OSError,ValueError) as exc:
        warnings.warn(f'Geometry not saved at {path}: {exc}')
    return value, False
