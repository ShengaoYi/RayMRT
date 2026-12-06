"""True orientation of walls that the raster shows as a staircase.

A wall that is not parallel to the grid appears as a chain of short faces
with two alternating face codes. Its true normal is the direction of the sum
of the outward normals of the faces along a stretch of the chain (the sum of
the faces between two points is perpendicular to the straight line between
them), and its true area is the staircase area divided by
|n_x| + |n_y|.

A stretch of the chain is a staircase when the face code changes at least
``min_changes`` times in it (a corner of a grid-aligned building changes it
once) and the shorter of its two kinds of steps is at most ``max_step`` cells
long (longer steps are the corners of overlapping grid-aligned shapes). The
stretch reaches ``window`` faces to either side and ends where a
third face code appears (the next side of a turned building). Walls within
a few degrees of the grid have runs longer than the window, are not
recognised and keep their raster normals (at 5 degrees the area is 8 % too
large).
"""

from __future__ import annotations

import numpy as np

FACE_XY = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
# start and end vertex (x, y offsets from the cell's corner (col, row)) of each face, the building on one side
EDGE = {0: ((1, 0), (1, 1)), 1: ((0, 1), (0, 0)), 2: ((1, 1), (0, 1)), 3: ((0, 0), (1, 0))}
NEIGHBOUR = ((0, 1), (0, -1), (1, 0), (-1, 0))               # (d_row, d_col) across faces 0..3


def wall_normals(height, min_wall=0.5, window=12, min_changes=3, max_step=2):
    """Unit normal (x, y) of every exposed face: array (rows, cols, 4, 2);
    and a boolean array (rows, cols, 4), True where the face was recognised
    as part of a slanted wall. Other faces keep their own normal."""
    h = np.asarray(height, float)
    rows, cols = h.shape
    padded = np.pad(h, 1, mode="edge")
    normals = np.broadcast_to(FACE_XY, (rows, cols, 4, 2)).copy()
    slanted = np.zeros((rows, cols, 4), bool)
    faces = []                                                # (row, col, code)
    for code, (dr, dc) in enumerate(NEIGHBOUR):
        lower = padded[1 + dr:1 + dr + rows, 1 + dc:1 + dc + cols]
        rr, cc = np.nonzero(h - lower >= min_wall)
        faces += [(int(r), int(c), code) for r, c in zip(rr, cc)]
    if not faces:
        return normals, slanted
    start, end = {}, {}
    for index, (r, c, code) in enumerate(faces):
        (ax, ay), (bx, by) = EDGE[code]
        start.setdefault((c + ax, r + ay), []).append(index)
        end.setdefault((c + bx, r + by), []).append(index)
    code_of = np.array([f[2] for f in faces])

    def step(index, table, key_end):
        r, c, code = faces[index]
        (ax, ay), (bx, by) = EDGE[code]
        vertex = (c + bx, r + by) if key_end else (c + ax, r + ay)
        options = table.get(vertex, [])
        if not options:
            return -1
        same = [o for o in options if code_of[o] == code]     # go straight on where the chain forks
        return same[0] if same else options[0]

    following = np.array([step(i, start, True) for i in range(len(faces))])
    previous = np.array([step(i, end, False) for i in range(len(faces))])
    for index in range(len(faces)):
        own = code_of[index]
        other, sequences = -1, []
        for direction in (following, previous):
            current, codes = index, []
            for _ in range(window):
                current = direction[current]
                if current < 0 or current == index:
                    break
                code = code_of[current]
                if code != own:
                    if code // 2 == own // 2 or (other >= 0 and code != other):
                        break                                 # the opposite face, or a third code: another wall
                    other = code
                codes.append(code)
            sequences.append(codes)
        if other < 0:
            continue
        sequence = np.array(sequences[1][::-1] + [own] + sequences[0])
        edges = np.nonzero(np.diff(sequence))[0]
        if edges.size < min_changes:
            continue
        lengths = np.diff(np.concatenate(([-1], edges, [sequence.size - 1])))
        run_code = sequence[np.concatenate((edges, [sequence.size - 1]))]
        if min(lengths[run_code == own].max(), lengths[run_code == other].max()) > max_step:
            continue                                          # steps this long are corners, not a staircase
        total = (sequence == own).sum() * FACE_XY[own] + (sequence == other).sum() * FACE_XY[other]
        r, c, code = faces[index]
        normals[r, c, code] = total / np.linalg.norm(total)
        slanted[r, c, code] = True
    # second pass: the faces of one wall should share one normal. Average the first estimates along the same
    # stretch (faces whose estimate lies within 30 degrees: the next side of the building is left out).
    first = normals.copy()
    flagged = np.array([slanted[r, c, code] for r, c, code in faces])
    estimate = np.array([first[r, c, code] for r, c, code in faces])
    for index in np.nonzero(flagged)[0]:
        total = estimate[index].copy()
        for direction in (following, previous):
            current = index
            for _ in range(window):
                current = direction[current]
                if current < 0 or current == index or not flagged[current] or \
                        estimate[current] @ estimate[index] < 0.866:
                    break
                total += estimate[current]
        r, c, code = faces[index]
        normals[r, c, code] = total / np.linalg.norm(total)
    return normals, slanted
