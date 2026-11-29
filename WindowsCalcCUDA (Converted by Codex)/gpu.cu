// CUDA N-body and collision backend (GPU.metal counterpart).
#include "gpu.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include <string>
#include <algorithm>
#include <stdexcept>

namespace {
using namespace cuda_detail;
std::string lastError;
Buffer<float> body;
std::vector<float> staging;
constexpr int BLOCK=256;
__global__ void comp(const float* in, float* out, int N, float dt, float G, bool collision, float k) {
    // Inputs: x,y,z,mass,radius,old vx/vy/vz,old ax/ay/az. Outputs: vx/vy/vz,ax/ay/az,dp xyz.
    __shared__ float sx[BLOCK], sy[BLOCK], sz[BLOCK], sm[BLOCK], sr[BLOCK], svx[BLOCK], svy[BLOCK], svz[BLOCK];
    const int id=blockIdx.x*blockDim.x+threadIdx.x, t=threadIdx.x;
    float x=0,y=0,z=0,m=0,rad=0,vx=0,vy=0,vz=0;
    if(id<N) { x=in[id]; y=in[N+id]; z=in[2*N+id]; m=in[3*N+id]; rad=in[4*N+id]; vx=in[5*N+id]; vy=in[6*N+id]; vz=in[7*N+id]; }
    const float ovx=vx, ovy=vy, ovz=vz;
    float ax=0,ay=0,az=0,dxp=0,dyp=0,dzp=0;
    for(int tile=0;tile<N;tile+=BLOCK) {
        int j=tile+t;
        if(j<N) { sx[t]=in[j]; sy[t]=in[N+j]; sz[t]=in[2*N+j]; sm[t]=in[3*N+j]; sr[t]=in[4*N+j]; svx[t]=in[5*N+j]; svy[t]=in[6*N+j]; svz[t]=in[7*N+j]; }
        __syncthreads();
        int lim=(N-tile<BLOCK?N-tile:BLOCK);
        if(id<N) for(int q=0;q<lim;++q) {
            if(tile+q==id) continue;
            float dx=sx[q]-x,dy=sy[q]-y,dz=sz[q]-z;
            float d2=dx*dx+dy*dy+dz*dz;
            float inv=rsqrtf(d2+1e-9f), f=(G*sm[q])*inv*inv*inv;
            ax+=dx*f; ay+=dy*f; az+=dz*f;
            if(collision && d2>0 && m+sm[q]>0) {
                float dist=sqrtf(d2), R=rad+sr[q];
                if(dist<=R) {
                    float ux=dx/dist,uy=dy/dist,uz=dz/dist;
                    float v1=ovx*ux+ovy*uy+ovz*uz, v2=svx[q]*ux+svy[q]*uy+svz[q]*uz;
                    if(v1>v2) { float dv=-(1+k)*(sm[q]/(m+sm[q]))*(v1-v2); vx+=dv*ux; vy+=dv*uy; vz+=dv*uz; }
                    float D=(R-dist)*(sm[q]/(m+sm[q])); dxp-=D*ux; dyp-=D*uy; dzp-=D*uz;
                }
            }
        }
        __syncthreads();
    }
    if(id>=N) return;
    out[id]=vx+0.5f*(in[8*N+id]+ax)*dt;
    out[N+id]=vy+0.5f*(in[9*N+id]+ay)*dt;
    out[2*N+id]=vz+0.5f*(in[10*N+id]+az)*dt;
    out[3*N+id]=ax; out[4*N+id]=ay; out[5*N+id]=az;
    out[6*N+id]=dxp; out[7*N+id]=dyp; out[8*N+id]=dzp;
}
} // namespace

void cuda_detail::set_error(const char* message) { lastError=message; }
bool gpu_available() { int n=0; cudaError_t e=cudaGetDeviceCount(&n); if(e!=cudaSuccess || n==0) { lastError=e==cudaSuccess?"No CUDA device":cudaGetErrorString(e); return false; } return true; }
const char* gpu_last_error() { return lastError.c_str(); }
bool gpu_nbody_step(int N, const float* nx,const float* ny,const float* nz,const float* mass,const float* radius,
    float* vx,float* vy,float* vz,float* ax,float* ay,float* az,float* dp,float dt,float G,bool collision,float collisionK) {
    if(N<=0) return true;
    try {
        size_t n=N; staging.resize(11*n);
        const float* src[]={nx,ny,nz,mass,radius,vx,vy,vz,ax,ay,az};
        for(int a=0;a<11;++a) std::memcpy(staging.data()+a*n,src[a],n*sizeof(float));
        body.reserve(20*n); ck(cudaMemcpy(body.ptr,staging.data(),11*n*sizeof(float),cudaMemcpyHostToDevice),"N-body H2D");
        comp<<<(N+BLOCK-1)/BLOCK,BLOCK>>>(body.ptr,body.ptr+11*n,N,dt,G,collision,collisionK);
        ck(cudaGetLastError(),"comp launch"); ck(cudaMemcpy(staging.data(),body.ptr+11*n,9*n*sizeof(float),cudaMemcpyDeviceToHost),"N-body D2H");
        float* dst[]={vx,vy,vz,ax,ay,az};
        for(int a=0;a<6;++a) std::memcpy(dst[a],staging.data()+a*n,n*sizeof(float));
        for(int i=0;i<N;++i) for(int j=0;j<3;++j) dp[3*i+j]=staging[(6+j)*n+i];
        return true;
    } catch(const std::exception& e) { cuda_detail::set_error(e.what()); return false; }
}
void gpu_shutdown() {
    body.clear(); staging.clear();
    cuda_detail::shutdown_rtx();
}
