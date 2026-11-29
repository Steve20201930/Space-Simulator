#pragma once
#include <cstdint>
#include <cstddef>

// Shared CPU/CUDA ABI. No SDL pointers, std::string or platform-dependent long.
struct CudaRTXV { float x, y, z; bool intersect = true; float OM = 0; };
struct CudaProjection {
    float x,y,z; int c1,c2,c3,c4; float r;
    float reflection = 0.5f, w_velocity = 0, rotation = 0, inclination = 0;
    float GLERadius = 0, GLEFactorK = 0;
};
struct CudaBVHNode {
    CudaRTXV C1, C2;
    int first = 0, count = 0, escape = 0;
};
struct CudaRenderParams {
    int width, height, sunCount, particleCount, bvhCount, gleCount;
    int reflect, skySize, gleMaxCount;
    bool hasSky, lowGLE;
    float focal;
    CudaRTXV matrix[3];
    CudaProjection sky;
};
static_assert(sizeof(CudaRTXV)==20 && sizeof(CudaProjection)==56 && sizeof(CudaBVHNode)==52, "CPU/CUDA ABI mismatch");

bool gpu_available();
const char* gpu_last_error();
bool gpu_nbody_step(int N, const float* nx, const float* ny, const float* nz,
    const float* mass, const float* radius, float* vx, float* vy, float* vz,
    float* ax, float* ay, float* az, float* dp, float dt, float G,
    bool collision, float collisionK);
bool gpu_render(const CudaRenderParams& params, const CudaProjection* particles,
    const int* suns, const CudaBVHNode* bvh, const int* bvhIndices, size_t bvhIndexCount,
    const CudaBVHNode* gle, const int* gleIndices, size_t gleIndexCount,
    const int* textureIndex, const int* sizes, const uint8_t* texture, size_t textureBytes,
    const uint8_t* skyTexture, size_t skyBytes, bool updateTextures, bool updateSky,
    uint8_t* rgbPlanes);
void gpu_shutdown();

// Internal CUDA helpers shared by gpu.cu and RTX.cu; hidden from main.cpp.
#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <algorithm>
#include <stdexcept>
#include <string>
namespace cuda_detail {
inline void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what)+": "+cudaGetErrorString(e));
}
template<class T> struct Buffer {
    T* ptr = nullptr; size_t cap = 0;
    void clear() { if(ptr) cudaFree(ptr); ptr=nullptr; cap=0; }
    void reserve(size_t n) {
        n = std::max(size_t(1), n);
        if(n<=cap) return;
        clear(); ck(cudaMalloc(reinterpret_cast<void**>(&ptr), n*sizeof(T)), "cudaMalloc"); cap=n;
    }
    void upload(const T* data, size_t n) {
        reserve(n); if(n) ck(cudaMemcpy(ptr,data,n*sizeof(T),cudaMemcpyHostToDevice),"H2D");
    }
};
void set_error(const char* message);
void shutdown_rtx();
} // namespace cuda_detail
#endif
