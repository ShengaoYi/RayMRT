// Optional RayMRT kernel. Compile without fast math or contracted operations.
#include <cmath>
#include <cstdint>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define DEVICE __device__
#else
#define DEVICE
#endif
template<class T> struct Bundle {
    const T *o, *v, *h, *base, *top, *rate, *maximum;
    int64_t *kind, *cell, *face;
    T *height, *depth;
    int64_t *crown;
    bool *below;
    int rows, cols, dirs;
    T res;
    const int64_t *base_id, *level0, *levels, *tree_index;
    int64_t tree_start;
    template<bool targets> DEVICE void march(int i) const {
        int hit=0, pixel=-1, normal=-1;
        T hit_z=0;
        int a=3*(dirs ? i/dirs : i), d=3*(dirs ? i%dirs : i);
        T x=o[a], y=o[a+1], z=o[a+2];
        T dx=v[d], dy=v[d+1], dz=v[d+2];
        int ix=int(floor(x/res)), iy=int(floor(y/res));
        int sx=(dx>0)-(dx<0), sy=(dy>0)-(dy<0);
        T tx=dx==0 ? T(1e30) : (T(ix+(sx>0))*res-x)/dx;
        T ty=dy==0 ? T(1e30) : (T(iy+(sy>0))*res-y)/dy;
        T stepx=dx==0 ? T(1e30) : (T(1)/fabs(dx))*res;
        T stepy=dy==0 ? T(1e30) : (T(1)/fabs(dy))*res;
        T start=0, tau=0;
        int first=-1;
        for(int j=0;j<rows+cols+2;j++) {
            if(ix<0 || iy<0 || ix>=cols || iy>=rows) {hit=dz<0 ? 3 : 0; break;}
            int id=iy*cols+ix;
            T t=tx<=ty ? tx : ty, end=z+dz*t;
            if(rate[id]>0) {
                T b=base[id], u=top[id], len;
                if(fabs(dz)<T(1e-12)) len=(z>=b && z<=u)? t-start : 0;
                else {
                    T a=(b-z)/dz, c=(u-z)/dz;
                    T lo=a<c?a:c, hi=a<c?c:a;
                    len=(hi<t?hi:t)-(lo>start?lo:start);
                }
                if(len>0) {
                    if(first<0) first=id;
                    tau+=rate[id]*len;
                }
            }
            if(end<h[id]) {hit=1; pixel=id; normal=4; hit_z=h[id]; break;}
            if(dz>=0 && end>=maximum[0]) break;
            start=t;
            int side;
            if(tx<=ty){ix+=sx; tx+=stepx; side=sx>0?1:0;}
            else {iy+=sy; ty+=stepy; side=sy>0?3:2;}
            if(ix<0 || iy<0 || ix>=cols || iy>=rows){hit=dz<0?3:0; break;}
            id=iy*cols+ix;
            if(end<h[id]) {hit=2; pixel=id; normal=side; hit_z=end; break;}
        }
        depth[i]=tau;
        if constexpr(targets) {
            // Unit wall voxels only. Keep exp(-depth) and byte rounding in Torch.
            int64_t target=hit==3 ? -2 : pixel;
            if(hit==2) {
                int64_t k=int64_t(pixel)*4+normal;
                if(base_id[k]>=0) {
                    int64_t level=int64_t(floor(hit_z))-level0[k];
                    if(level>=levels[k]) level=levels[k]-1;
                    target=base_id[k]+(level>0 ? level : 0);
                }
            }
            kind[i]=target;
            crown[i]=first<0 ? -1 : tree_start+2*tree_index[first]+(dz>0);
        } else {
            kind[i]=hit;
            cell[i]=pixel;
            face[i]=normal;
            height[i]=hit_z;
            crown[i]=first;
            below[i]=first>=0 && dz>0;
        }
    }
};
#ifdef __CUDACC__
template<class T,bool targets> __global__ void kernel(Bundle<T> b, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) b.template march<targets>(i);
}
#endif
template<class T,bool targets=false> int launch(void **p,int n,int rows,int cols,double res,void *stream,int dirs=0,int64_t tree_start=0) {
    Bundle<T> b={(T*)p[0],(T*)p[1],(T*)p[2],(T*)p[3],(T*)p[4],(T*)p[5],(T*)p[6],
                 (int64_t*)p[7],(int64_t*)p[8],(int64_t*)p[9],(T*)p[10],(T*)p[11],
                 (int64_t*)p[12],(bool*)p[13],rows,cols,dirs,T(res),nullptr,nullptr,nullptr,nullptr,tree_start};
    if constexpr(targets) {
        b.base_id=(int64_t*)p[14]; b.level0=(int64_t*)p[15];
        b.levels=(int64_t*)p[16]; b.tree_index=(int64_t*)p[17];
    }
#ifdef __CUDACC__
    kernel<T,targets><<<(n+127)/128,128,0,(cudaStream_t)stream>>>(b,n);
    return int(cudaGetLastError());
#else
    for(int i=0;i<n;i++) b.template march<targets>(i);
    return 0;
#endif
}
extern "C" int march(void **p,int n,int rows,int cols,double res,void *stream,int bytes) {
    return bytes==4 ? launch<float>(p,n,rows,cols,res,stream) : launch<double>(p,n,rows,cols,res,stream);
}
extern "C" int march_grid(void **p,int n,int rows,int cols,double res,void *stream,int bytes,int dirs) {
    if(dirs<=0 || n%dirs) return -1;
    return bytes==4 ? launch<float>(p,n,rows,cols,res,stream,dirs) : launch<double>(p,n,rows,cols,res,stream,dirs);
}
extern "C" int march_targets(void **p,int n,int rows,int cols,double res,void *stream,int bytes,int dirs,int64_t start) {
    if(dirs<0 || (dirs && n%dirs)) return -1;
    return bytes==4 ? launch<float,true>(p,n,rows,cols,res,stream,dirs,start)
                    : launch<double,true>(p,n,rows,cols,res,stream,dirs,start);
}
extern "C" int is_gpu(){
#ifdef __CUDACC__
    return 1;
#else
    return 0;
#endif
}
#ifdef __CUDACC__
// One thread per column. Boundary conditions are still formed by the model.
template<class T> __global__ void thomas(const T *a,const T *b,const T *c,
                                          const T *r,T *x,int rows,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=rows) return;
    int base=i*n;
    T cp[32], dp[32];
    cp[0]=c[base]/b[base];
    dp[0]=r[base]/b[base];
    for(int j=1;j<n;j++) {
        int k=base+j;
        T den=b[k]-a[k]*cp[j-1];
        cp[j]=c[k]/den;
        dp[j]=(r[k]-a[k]*dp[j-1])/den;
    }
    x[base+n-1]=dp[n-1];
    for(int j=n-2;j>=0;j--) x[base+j]=dp[j]-cp[j]*x[base+j+1];
}
template<class T> void columns(void **p,int rows,int n,void *stream) {
    thomas<<<(rows+127)/128,128,0,(cudaStream_t)stream>>>(
        (T*)p[0],(T*)p[1],(T*)p[2],(T*)p[3],(T*)p[4],rows,n);
}
extern "C" int solve_columns(void **p,int rows,int n,void *stream,int bytes){
    if(n<1 || n>32 || rows<=0) return -1;
    if(bytes==4) columns<float>(p,rows,n,stream);
    else columns<double>(p,rows,n,stream);
    return int(cudaGetLastError());
}
#endif
#ifdef __CUDACC__
// Keep PyTorch's original direction reduction and exact table of byte fractions.
template<class T,class I> __global__ void light(const I *ids, const I *crown, const unsigned char *share,
        const T *pass, const T *value, const T *sky, T *out, int n, int dirs) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    int target=ids[i];
    T v=value[target+2], p=1;
    if(share && share[i]!=255) {
        p=pass[share[i]];
        v=p*v+(T(1)-p)*value[crown[i]+2];
    }
    if(target==-1) v+=p*sky[i%dirs];
    out[i]=v;
}
template<class T,class I=int> void project(void **p,int n,int d,void *stream){
    light<<<(n+255)/256,256,0,(cudaStream_t)stream>>>(
        (I*)p[0],(I*)p[1],(unsigned char*)p[2],(T*)p[3],(T*)p[4],(T*)p[5],(T*)p[6],n,d);
}
extern "C" int ray_light(void **p,int n,int d,void *stream,int bytes){
    if(bytes==4) project<float>(p,n,d,stream);
    else project<double>(p,n,d,stream);
    return int(cudaGetLastError());
}
#endif

#ifdef __CUDACC__
// Each warp owns a row. The tree correction remains the original index_add.
template<class T,bool wide> __global__ void gather128(const int *ids,const T *v,T *out,int rows){
    int row=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x%32;
    if(row>=rows) return;
    int offset=row*128;
    T s=0;
    // PyTorch's 128-wide contiguous mean accumulates four neighbours per lane here.
    if constexpr(wide) {
        // Adjacent lanes now request adjacent int4s. Same four scalar
        // additions in the same lane, followed by the identical shuffle.
        int4 k=reinterpret_cast<const int4*>(ids)[row*32+lane];
        T a=v[k.x+2], b=v[k.y+2], c=v[k.z+2], d=v[k.w+2];
        s+=a; s+=b; s+=c; s+=d;
    } else {
        for(int i=0;i<4;i++) s+=v[ids[offset+4*lane+i]+2];
    }
    for(int d=16;d;d/=2) s+=__shfl_down_sync(0xffffffff,s,d);
    if(!lane) out[row]=s*T(1.0/128);
}
template<bool wide> int surface_dispatch(void **p,int n,void *stream,int bytes){
    dim3 grid((n+3)/4);
    if(bytes==4) gather128<float,wide><<<grid,128,0,(cudaStream_t)stream>>>((int*)p[0],(float*)p[1],(float*)p[2],n);
    else gather128<double,wide><<<grid,128,0,(cudaStream_t)stream>>>((int*)p[0],(double*)p[1],(double*)p[2],n);
    return int(cudaGetLastError());
}

// Stage a 512-direction row per warp in shared memory. Seven lanes consume
// the same ordered values, with explicit FP64 FMA to match the reference GEMM.
template<class I> __global__ void sensors512(const I *ids,const I *crown,const unsigned char *share,
        const double *pass,const double *value,const double *sky,const double *weights,double *out,int rows){
    __shared__ double radiance[4][512];
    int warp=threadIdx.x/32, lane=threadIdx.x%32, row=blockIdx.x*4+warp;
    if(row>=rows) return;
    for(int d=lane;d<512;d+=32){
        int i=row*512+d, t=ids[i];
        double v=value[t+2], p=1;
        if(share && share[i]!=255){
            p=pass[share[i]];
            v=p*v+(1-p)*value[crown[i]+2];
        }
        if(t==-1) v+=p*sky[d];
        radiance[warp][d]=v;
    }
    __syncwarp();
    if(lane<7){
        double acc=0;
        #pragma unroll 8
        for(int d=0;d<512;d++) acc=__fma_rn(radiance[warp][d],weights[7*d+lane],acc);
        out[7*row+lane]=acc;
    }
}
template<class I> void dispatch_sensors(void **p,int rows,void *stream){
    sensors512<<<(rows+3)/4,128,0,(cudaStream_t)stream>>>((I*)p[0],(I*)p[1],(unsigned char*)p[2],
        (double*)p[3],(double*)p[4],(double*)p[5],(double*)p[6],(double*)p[7],rows);
}
extern "C" int ray_sensors(void **p,int rows,int small,void *stream){
    if(small) dispatch_sensors<int16_t>(p,rows,stream);
    else dispatch_sensors<int>(p,rows,stream);
    return int(cudaGetLastError());
}
extern "C" int ray_light16(void **p,int n,int d,void *stream,int bytes){
    if(bytes==4) project<float,int16_t>(p,n,d,stream);
    else project<double,int16_t>(p,n,d,stream);
    return int(cudaGetLastError());
}
extern "C" int ray_surface(void **p,int n,void *stream,int bytes){
    return surface_dispatch<false>(p,n,stream,bytes);
}
extern "C" int ray_surface4(void **p,int n,void *stream,int bytes){
    if(reinterpret_cast<uintptr_t>(p[0])%16) return -1;
    return surface_dispatch<true>(p,n,stream,bytes);
}
#endif

#ifdef __CUDACC__
struct Beam { double normal, cosine[6], ak, al, sbc, up, side; };
template<class T> __global__ void six_body(const T *k,const T *l,const T *lit,double *tm,int n,Beam b){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    T *out=reinterpret_cast<T*>(tm+n)+6*i;
    k+=7*i;
    l+=7*i;
    double sun=b.normal*double(lit[i]), a[6];
    for(int j=0;j<6;j++) a[j]=double(k[j])+sun*b.cosine[j];
    double sw=b.up*(a[0]+a[1])+b.side*(a[2]+a[3]+a[4]+a[5]);
    T lateral=l[2]+l[3]+l[4]+l[5];
    T lw=T(b.up)*(l[0]+l[1])+T(b.side)*lateral;
    double energy=b.ak*sw+double(T(b.al)*lw);
    tm[i]=pow(energy/(b.al*b.sbc),0.25)-273.15;
    out[0]=k[0]; out[1]=k[1]; out[2]=l[0]; out[3]=l[1]; out[4]=lit[i]; out[5]=lateral/T(4);
}
extern "C" int ray_body(void **p,int n,double *args,void *stream,int bytes){
    Beam b{args[0],{},args[7],args[8],args[9],args[10],args[11]};
    for(int j=0;j<6;j++) b.cosine[j]=args[j+1];
    if(bytes==4) six_body<<<(n+127)/128,128,0,(cudaStream_t)stream>>>(
        (float*)p[0],(float*)p[1],(float*)p[2],(double*)p[3],n,b);
    else six_body<<<(n+127)/128,128,0,(cudaStream_t)stream>>>(
        (double*)p[0],(double*)p[1],(double*)p[2],(double*)p[3],n,b);
    return int(cudaGetLastError());
}
#endif

#ifdef __CUDACC__
// One offset and one bit mask per 32 consecutive directions. Packed records
// include even the faint crowns whose byte share rounded to 255.
template<class T,class I,bool reduce,bool packed> __global__ void paired(
        const I *target,const I *crown,const unsigned char *share,const unsigned *map,
        const T *pass,const T *sw,const T *lw,const T *sky_s,const T *sky_l,
        const T *weights,T *k,T *l,int rows,const unsigned char *high){
    __shared__ T tile[reduce ? 2*4*512 : 1];
    int warp=threadIdx.x/32,lane=threadIdx.x%32,row=blockIdx.x*4+warp;
    if(row>=rows) return;
    for(int d=lane;d<512;d+=32){
        int i=row*512+d;
        int t=packed ? (int(reinterpret_cast<const uint16_t*>(target)[i]) + (int(high[i])<<16) - 2) : int(target[i]);
        int record=i;
        bool hit=share!=nullptr;
        if(map){
            unsigned mask=map[2*(i/32)],bit=1u<<lane;
            hit=(mask&bit)!=0;
            record=map[2*(i/32)+1]+__popc(mask&(bit-1));
        }
        T a=sw[t+2],b=lw[t+2],p=1;
        if(hit && share[record]!=255){
            p=pass[share[record]];
            int tree=crown[record]+2;
            a=p*a+(T(1)-p)*sw[tree];
            b=p*b+(T(1)-p)*lw[tree];
        }
        if(t==-1){a+=p*sky_s[d];b+=p*sky_l[d];}
        if(reduce){
            tile[warp*512+d]=a;
            tile[(4+warp)*512+d]=b;
        }else{k[i]=a;l[i]=b;}
    }
    if(reduce){
        __syncwarp();
        if(lane<14){
            int ch=lane%7,base=(warp+(lane>=7?4:0))*512;
            double acc=0;
            #pragma unroll 8
            for(int d=0;d<512;d++) acc=__fma_rn(tile[base+d],weights[d*7+ch],acc);
            (lane<7?k:l)[row*7+ch]=acc;
        }
    }
}
template<class T,class I,bool reduce,bool packed=false> void paired_launch(void **p,int rows,void *stream){
    paired<T,I,reduce,packed><<<(rows+3)/4,128,0,(cudaStream_t)stream>>>(
        (I*)p[0],(I*)p[1],(unsigned char*)p[2],(unsigned*)p[3],
        (T*)p[4],(T*)p[5],(T*)p[6],(T*)p[7],(T*)p[8],(T*)p[9],(T*)p[10],(T*)p[11],rows,packed ? (unsigned char*)p[12] : nullptr);
}
extern "C" int ray_pair24(void **p,int rows,void *stream,int bytes,int,int reduce){
    if(rows<=0 || rows>INT32_MAX/512 || !p[12]) return -1;
    if(bytes==4 && !reduce) paired_launch<float,int,false,true>(p,rows,stream);
    else if(bytes==8 && reduce) paired_launch<double,int,true,true>(p,rows,stream);
    else if(bytes==8) paired_launch<double,int,false,true>(p,rows,stream);
    else return -2;
    return int(cudaGetLastError());
}
extern "C" int ray_pair(void **p,int rows,void *stream,int bytes,int small,int reduce){
    if(rows<=0 || rows>INT32_MAX/512) return -1;
    if(bytes==4){
        if(reduce) return -2;
        if(small) paired_launch<float,int16_t,false>(p,rows,stream);
        else paired_launch<float,int,false>(p,rows,stream);
    }else if(reduce){
        if(small) paired_launch<double,int16_t,true>(p,rows,stream);
        else paired_launch<double,int,true>(p,rows,stream);
    }else{
        if(small) paired_launch<double,int16_t,false>(p,rows,stream);
        else paired_launch<double,int,false>(p,rows,stream);
    }
    return int(cudaGetLastError());
}
#endif

// Read just the two updated boundary entries; unroll typical layer counts.
template<class T,int N,bool guess> DEVICE void edge_one(const T* a,const T* diag,const T* c,
        const T* rhs,const T* d0,const T* r0,T* x,int i){
    int base=i*N;
    T cp[N],dp[N];
    cp[0]=c[base]/d0[i];
    dp[0]=r0[i]/d0[i];
    #pragma unroll
    for(int j=1;j<N;++j){
        int k=base+j;
        T den=diag[k]-a[k]*cp[j-1];
        cp[j]=c[k]/den;
        dp[j]=(rhs[k]-a[k]*dp[j-1])/den;
    }
    T v=dp[N-1];
    if constexpr(!guess) x[base+N-1]=v;
    #pragma unroll
    for(int j=N-2;j>=0;--j){
        v=dp[j]-cp[j]*v;
        if constexpr(!guess) x[base+j]=v;
    }
    if constexpr(guess) x[i]=v;
}
#ifdef __CUDACC__
template<class T,int N,bool guess> __global__ void edge_columns(const T* a,const T* diag,const T* c,
        const T* rhs,const T* d0,const T* r0,T* x,int rows){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<rows) edge_one<T,N,guess>(a,diag,c,rhs,d0,r0,x,i);
}
template<class T,int N,bool guess> void launch_edge(void **p,int rows,void *stream){
    edge_columns<T,N,guess><<<(rows+127)/128,128,0,(cudaStream_t)stream>>>(
        (T*)p[0],(T*)p[1],(T*)p[2],(T*)p[3],(T*)p[4],(T*)p[5],(T*)p[6],rows);
}
template<bool guess> int edge_dispatch(void **p,int rows,int n,void *stream,int bytes){
    if(rows<=0 || (n!=13 && n!=15)) return -1;
    if(bytes==4){
        if(n==13) launch_edge<float,13,guess>(p,rows,stream);
        else launch_edge<float,15,guess>(p,rows,stream);
    }else{
        if(n==13) launch_edge<double,13,guess>(p,rows,stream);
        else launch_edge<double,15,guess>(p,rows,stream);
    }
    return int(cudaGetLastError());
}

extern "C" int solve_edge(void **p,int rows,int n,void *stream,int bytes){
    return edge_dispatch<false>(p,rows,n,stream,bytes);
}
extern "C" int solve_guess(void **p,int rows,int n,void *stream,int bytes){
    return edge_dispatch<true>(p,rows,n,stream,bytes);
}

// Preserve the original index_add reduction, fuse the two lookups and scale.
template<class T> __global__ void changes(const T* v,const int* tree,const int* behind,
        const T* share,T* delta,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) delta[i]=share[i]*(v[tree[i]]-v[behind[i]])*T(1.0/128);
}
template<class T> void launch_changes(void **p,int n,void *stream){
    changes<<<(n+255)/256,256,0,(cudaStream_t)stream>>>(
        (T*)p[0],(int*)p[1],(int*)p[2],(T*)p[3],(T*)p[4],n);
}
extern "C" int ray_changes(void **p,int n,void *stream,int bytes){
    if(bytes==4) launch_changes<float>(p,n,stream);
    else launch_changes<double>(p,n,stream);
    return int(cudaGetLastError());
}
#endif

#ifdef __CUDACC__
// A row is 32 groups of four rays. Two masks select full groups and
// repeated non-sky ids. Other groups are sky. Preserve every lane's order.
namespace lw {
__global__ void classify(const int4 *table,unsigned *masks,int *counts,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x, r=i/32;
    if(r>=n) return;
    int4 a=table[i];
    bool same=a.x==a.y && a.x==a.z && a.x==a.w;
    unsigned full=__ballot_sync(0xffffffff,!same);
    unsigned one=__ballot_sync(0xffffffff,same && a.x!=-1);
    if(!(i%32)) {
        masks[r*2]=full; masks[r*2+1]=one;
        counts[r+1]=4*__popc(full)+4*((__popc(one)+3)/4);
    }
}
template<class T,bool encode,bool fast=false>
__global__ void codec(const int4 *table,const unsigned *masks,const int *offset,
                      int *data,const T *v,T *out,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x, r=i/32, l=i%32;
    if(r>=n) return;
    unsigned full=masks[r*2], one=masks[r*2+1], bit=1u<<l;
    if constexpr(fast && !encode) {
        // The sky entry in the extended field is exactly zero.
        if(!(full|one) && v[1]==T(0)) {
            if(!l) out[r]=T(0);
            return;
        }
    }
    int pos=offset[r];
    T s=0;
    if(full & bit) {
        int4 *slot=reinterpret_cast<int4*>(data+pos)+__popc(full & (bit-1));
        if constexpr(encode) *slot=table[i];
        else {
            int4 a=*slot;
            s+=v[a.x+2]; s+=v[a.y+2]; s+=v[a.z+2]; s+=v[a.w+2];
        }
    } else {
        int id=-1;
        if(one & bit) {
            int j=pos+4*__popc(full)+__popc(one & (bit-1));
            if constexpr(encode) data[j]=table[i].x;
            else id=data[j];
        }
        if constexpr(!encode) {
            T a=v[id+2];
            s+=a; s+=a; s+=a; s+=a;
        }
    }
    if constexpr(!encode) {
        for(int d=16;d;d/=2) s+=__shfl_down_sync(0xffffffff,s,d);
        if(!l) out[r]=s*T(1./128);
    }
}

// For deterministic index_add on the pinned PyTorch CUDA build, reduce
// complete 32-term groups lane-wise, then append the remaining terms.
template<class T,bool fast=false> __global__ void correct(const int *rows,const int *bounds,
        const int *tree,const int *back,const T *share,const T *v,T *out,int n) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x%32;
    if(i>=n) return;
    int start=bounds[i],end=bounds[i+1],tail=end-(end-start)%32;
    T s=0;
    for(int j=start+l;j<tail;j+=32)
        s+=share[j]*(v[tree[j]]-v[back[j]])*T(1./128);
    if(tail!=start)
        for(int d=16;d;d/=2) s+=__shfl_down_sync(0xffffffff,s,d);
    // Preload the tail concurrently, then add it strictly left to right.
    T a=0;
    if(tail+l<end) a=share[tail+l]*(v[tree[tail+l]]-v[back[tail+l]])*T(1./128);
    int j=0;
    if constexpr(fast) {
        // Fetch independent lanes together, still add strictly left to right.
        for(; j+4<=end-tail; j+=4) {
            T b0=__shfl_sync(0xffffffff,a,j);
            T b1=__shfl_sync(0xffffffff,a,j+1);
            T b2=__shfl_sync(0xffffffff,a,j+2);
            T b3=__shfl_sync(0xffffffff,a,j+3);
            s+=b0; s+=b1; s+=b2; s+=b3;
        }
    }
    for(;j<end-tail;j++) s+=__shfl_sync(0xffffffff,a,j);
    if(!l) out[rows[i]]+=s;
}

template<class T> __global__ void update(const T *sky,const T *incoming,
        const T *old,const T *scale,const T *emit,T *incident,T *light,T *maxima,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    T change=0;
    if(i<n) {
        T next=sky[i]+incoming[i];
        // old and incident may alias on graph replay.
        change=fabs(next-old[i]);
        incident[i]=next;
        light[i]=emit[i]+scale[i]*next;
    }
    // Propagate NaNs to match torch.max; retain strict < tolerance on host.
    for(int d=16;d;d/=2) {
        T b=__shfl_down_sync(0xffffffff,change,d);
        if(isnan(b) || b>change) change=b;
    }
    if(!(threadIdx.x%32)) maxima[i/32]=change;
}
template<class T> void dispatch(int op,void **a,int n,cudaStream_t stream) {
    int blocks=(n+3)/4;
    if(op==0) classify<<<blocks,128,0,stream>>>((int4*)a[0],(unsigned*)a[1],(int*)a[2],n);
    if(op==1) codec<T,true><<<blocks,128,0,stream>>>((int4*)a[0],(unsigned*)a[1],
            (int*)a[2],(int*)a[3],nullptr,nullptr,n);
    if(op==2) codec<T,false><<<blocks,128,0,stream>>>(nullptr,(unsigned*)a[0],
            (int*)a[1],(int*)a[2],(T*)a[3],(T*)a[4],n);
    if(op==3) correct<T><<<blocks,128,0,stream>>>((int*)a[0],(int*)a[1],
            (int*)a[2],(int*)a[3],(T*)a[4],(T*)a[5],(T*)a[6],n);
    if(op==6) codec<T,false,true><<<blocks,128,0,stream>>>(nullptr,(unsigned*)a[0],
        (int*)a[1],(int*)a[2],(T*)a[3],(T*)a[4],n);
    if(op==7) correct<T,true><<<blocks,128,0,stream>>>((int*)a[0],(int*)a[1],
        (int*)a[2],(int*)a[3],(T*)a[4],(T*)a[5],(T*)a[6],n);
    if(op==4 || op==5) update<T><<<(n+127)/128,128,0,stream>>>((T*)a[0],(T*)a[1],(T*)a[2],
            (T*)a[3],(T*)a[4],(T*)a[5],(T*)a[6],(T*)a[7],n);
}
}
extern "C" int ray_lw(int op,void **a,int n,void *stream,int bytes){
    if(n<=0 || op<0 || op>7) return -1;
    if(bytes==4) lw::dispatch<float>(op,a,n,(cudaStream_t)stream);
    else lw::dispatch<double>(op,a,n,(cudaStream_t)stream);
    return int(cudaGetLastError());
}
#endif

#ifdef __CUDACC__
// Node-major storage. Build each interior RHS only as it enters the
// forward sweep. Keep the same two operations at the interior boundary.
namespace thermal {
template<class T,int N,bool surface>
__global__ void sweep(const T *old,const T *c_dt,const T *diag,const T *g,
                      const T *d0,const T *r0,const T *inside,T *out,int rows){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=rows) return;
    T upper[N-1],right[N];
    upper[0]=-g[i]/d0[i];
    right[0]=r0[i]/d0[i];
    #pragma unroll
    for(int j=1;j<N;++j) {
        int k=j*rows+i;
        T lower=-g[k-rows], den=diag[k]-lower*upper[j-1];
        T rhs=c_dt[k]*old[k];
        if(j==N-1) rhs+=inside[i];
        else upper[j]=-g[k]/den;
        right[j]=(rhs-lower*right[j-1])/den;
    }
    T x=right[N-1];
    if constexpr(!surface) out[(N-1)*rows+i]=x;
    #pragma unroll
    for(int j=N-2;j>=0;--j){
        x=right[j]-upper[j]*x;
        if constexpr(!surface) out[j*rows+i]=x;
    }
    if constexpr(surface) out[i]=x;
}
template<class T,int N,bool surface> void run(void **p,int rows,cudaStream_t stream){
    sweep<T,N,surface><<<(rows+127)/128,128,0,stream>>>(
        (T*)p[0],(T*)p[1],(T*)p[2],(T*)p[3],(T*)p[4],(T*)p[5],(T*)p[6],(T*)p[7],rows);
}
template<class T,int N> void dispatch(void **p,int rows,cudaStream_t stream,bool surface){
    if(surface) run<T,N,true>(p,rows,stream);
    else run<T,N,false>(p,rows,stream);
}
}
extern "C" int ray_layers(void **p,int rows,int n,void *s,int bytes,int surface){
    if((n!=13 && n!=15) || rows<=0 || rows>INT32_MAX/n) return -1;
    cudaStream_t stream=(cudaStream_t)s;
    if(bytes==4) {
        if(n==13) thermal::dispatch<float,13>(p,rows,stream,surface);
        else thermal::dispatch<float,15>(p,rows,stream,surface);
    } else {
        if(n==13) thermal::dispatch<double,13>(p,rows,stream,surface);
        else thermal::dispatch<double,15>(p,rows,stream,surface);
    }
    return int(cudaGetLastError());
}
#endif

#ifdef __CUDACC__
namespace canopy {
template<class I,bool emit>
__global__ void compact(const I *crown,const unsigned char *through,unsigned *map,
                        int *prefix,I *ids,unsigned char *fraction,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;  // n is a multiple of 32.
    int w=i/32,l=i%32;
    if constexpr(!emit) {
        unsigned bits=__ballot_sync(0xffffffff,crown[i]>=0 || through[i]!=255);
        if(!l){map[2*w]=bits; prefix[w+1]=__popc(bits);}
    } else {
        unsigned bits=map[2*w], flag=1u<<l;
        int start=prefix[w];
        if(!l) map[2*w+1]=start;
        if(bits&flag){
            int k=start+__popc(bits&(flag-1));
            ids[k]=crown[i]; fraction[k]=through[i];
        }
    }
}
template<class I,bool emit> void run(void **p,int n,cudaStream_t s) {
    compact<I,emit><<<((n-1)/256+1),256,0,s>>>((I*)p[0],(unsigned char*)p[1],
        (unsigned*)p[2],(int*)p[3],(I*)p[4],(unsigned char*)p[5],n);
}
}
extern "C" int ray_compact(void **p,int n,void *s,int small,int emit) {
    if(n<=0 || n%32) return -1;
    cudaStream_t stream=(cudaStream_t)s;
    if(small){
        if(emit) canopy::run<int16_t,true>(p,n,stream);
        else canopy::run<int16_t,false>(p,n,stream);
    } else {
        if(emit) canopy::run<int,true>(p,n,stream);
        else canopy::run<int,false>(p,n,stream);
    }
    return int(cudaGetLastError());
}
#endif
