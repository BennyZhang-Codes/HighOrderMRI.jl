#include <cuda_runtime.h>

namespace highorder_rank {
// An 8³ bin of stencil origins covers a 13³ grid tile with half-support 3.
constexpr int W=13, NW=W*W*W;
// The first two words are zero-based indices stored as bit patterns.
struct Point { int sample,first; float w[18]; };
// Same 20 words. Separate axis arrays reduce register use in the batched kernel.
struct BatchPoint { int sample,first; float x[6],y[6],z[6]; };
static_assert(sizeof(Point)==5*sizeof(float4) && sizeof(BatchPoint)==sizeof(Point),
              "Unexpected gather point layout");

template<typename T>
__device__ __forceinline__ T read_point(const float4* __restrict__ p) {
    const float4 a=p[0], b=p[1], c=p[2], d=p[3], e=p[4];
    return {__float_as_int(a.x),__float_as_int(a.y),
            a.z,a.w,b.x,b.y,b.z,b.w,c.x,c.y,c.z,c.w,d.x,d.y,d.z,d.w,e.x,e.y,e.z,e.w};
}

__device__ __forceinline__ int wrap(int i,int n) { return i>=n ? i-n : i; }

__device__ __forceinline__ float weight(const Point& a,int axis,int i) {
    return a.w[axis*6+i];
}
__device__ __forceinline__ float weight(const BatchPoint& a,int axis,int i) {
    return axis==0 ? a.x[i] : (axis==1 ? a.y[i] : a.z[i]);
}

// Four lanes per ADC, each covering a disjoint 3 × 3 × 6 stencil.
template<typename T>
__device__ __forceinline__ void gather4(float2* __restrict__ samples,
        const float2* __restrict__ grid,const float4* __restrict__ records,
        const int4* __restrict__ tiles,int nx,int ny,int nz,float scale) {
    const int4 tile=tiles[blockIdx.x];
    int lane=threadIdx.x&3;
    const unsigned mask=15u << (threadIdx.x&28);
    for(int i=tile.x+threadIdx.x/4;i<tile.y;i+=blockDim.x/4) {
        T a=read_point<T>(records+i*5);
        int x0=(tile.z&65535)+a.first%W,y0=(tile.z>>16)+(a.first/W)%W,z0=tile.w+a.first/(W*W);
        float2 v={0.f,0.f};
        #pragma unroll
        for(int z=0;z<6;++z) {
            int oz=wrap(z0+z,nz)*ny;
            float wz=scale*weight(a,2,z);
            #pragma unroll
            for(int b=0;b<6;b+=2) {
                int yi=b+(lane>>1);
                int oy=(oz+wrap(y0+yi,ny))*nx;
                float wyz=wz*weight(a,1,yi);
                #pragma unroll
                for(int j=0;j<6;j+=2) {
                    int xi=j+(lane&1);
                    float2 q=grid[oy+wrap(x0+xi,nx)];
                    float w=wyz*weight(a,0,xi);
                    v.x=fmaf(q.x,w,v.x);
                    v.y=fmaf(q.y,w,v.y);
                }
            }
        }
        #pragma unroll
        for(int n=2;n;n>>=1) {
            v.x+=__shfl_xor_sync(mask,v.x,n,4);
            v.y+=__shfl_xor_sync(mask,v.y,n,4);
        }
        if(lane==0) samples[a.sample]=v;
    }
}

extern "C" __global__ void rank_gather4(float2* __restrict__ samples,
        const float2* __restrict__ grid,const float4* __restrict__ records,
        const int4* __restrict__ tiles,int nx,int ny,int nz,float scale) {
    gather4<Point>(samples,grid,records,tiles,nx,ny,nz,scale);
}

// One owner per stencil point. Synchronize between ADCs because their
// stencils can overlap. Only the final tile flush needs atomic adds.
extern "C" __global__ void rank_output216(float2* grid,const float2* samples,
        const Point* records,const int4* tiles,int nx,int ny,int nz) {
    __shared__ float re[NW], im[NW];
    __shared__ float w[64][18];
    __shared__ int start[64];
    __shared__ float2 coef[64];
    int t=threadIdx.x;
    int4 b=tiles[blockIdx.x];
    int x=t%6,y=t/6%6,z=t/36;
    int sh=x+W*y+W*W*z;
    for(int i=t;i<NW;i+=blockDim.x) re[i]=im[i]=0;
    for(int k=b.x;k<b.y;k+=64) {
        int n=min(64,b.y-k);
        if(t<n) {
            start[t]=records[k+t].first;
            coef[t]=samples[records[k+t].sample];
            #pragma unroll
            for(int j=0;j<18;++j) w[t][j]=records[k+t].w[j];
        }
        __syncthreads();
        for(int i=0;i<n;++i) {
            if(t<216) {
                int j=sh+start[i];
                float c=w[i][12+z]*w[i][6+y]*w[i][x];
                re[j]=fmaf(coef[i].x,c,re[j]);
                im[j]=fmaf(coef[i].y,c,im[j]);
            }
            __syncthreads();
        }
    }
    for(int i=t;i<NW;i+=blockDim.x) {
        float a=re[i], c=im[i];
        if(a!=0.f || c!=0.f) {
            int ix=wrap((b.z&65535)+i%W,nx);
            int iy=wrap((b.z>>16)+(i/W)%W,ny);
            int iz=wrap(b.w+i/(W*W),nz);
            int j=ix+nx*(iy+ny*iz);
            atomicAdd(&grid[j].x,a);
            atomicAdd(&grid[j].y,c);
        }
    }
}

// Each coil uses the same point table and a separate contiguous FFT volume.
extern "C" __global__ void native_gather4_batch(float2* __restrict__ samples,
        const float2* __restrict__ grid,const float4* __restrict__ records,
        const int4* __restrict__ tiles,int nx,int ny,int nz,float scale,int nt) {
    gather4<BatchPoint>(samples+blockIdx.y*nt,grid+blockIdx.y*(nx*ny*nz),records,tiles,nx,ny,nz,scale);
}

} // namespace highorder_rank
