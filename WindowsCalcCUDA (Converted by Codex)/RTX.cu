// CUDA ray tracing backend (RTX.metal counterpart).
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
Buffer<CudaProjection> dParticles;
Buffer<int> dSuns, dIndices, dGLEIndices, dTexIndex, dSizes;
Buffer<CudaBVHNode> dBVH, dGLE;
Buffer<uint8_t> dTexture, dSky, dRGB;
// RTX device functions translated from RTX.metal.
using RTXV=CudaRTXV;
using projection=CudaProjection;
using metalBVHNode=CudaBVHNode;
template<class T> __device__ T dmin(T a,T b) { return a<b?a:b; }
template<class T> __device__ T dmax(T a,T b) { return a>b?a:b; }
template<class T> __device__ T dclamp(T v,T lo,T hi) { return v<lo?lo:(v>hi?hi:v); }
__device__ float VectorDotMul(RTXV A, RTXV B){
    return A.x * B.x + A.y * B.y + A.z * B.z;
}
__device__ float VectorLength(RTXV A){
    return sqrtf(A.x * A.x + A.y * A.y + A.z * A.z);
}
__device__ RTXV VectorUnit(RTXV A){
    float abs = VectorLength(A);
    if(!(abs>0) || !isfinite(abs)) return {0,0,0,false};
    RTXV Result = {
        A.x / abs, A.y / abs, A.z / abs
    };
    return Result;
}
__device__ RTXV VectorMul(RTXV A, float k){
    return {A.x * k, A.y * k, A.z * k};
}
__device__ RTXV VectorPlus(RTXV A, RTXV B){
    return {A.x + B.x, A.y + B.y, A.z + B.z};
}
__device__ RTXV RTXVectorCalcM(RTXV v, RTXV O, RTXV P, float radius, float VLength){
    /*
     Formula:
     OE = OP * v / |v|
     OM = v/|v| * (OE - sqrtf(r^2 - (OP^2 - OE^2)))
     */
    RTXV M;
    RTXV vUnit = VectorUnit(v);
    if(!vUnit.intersect || radius<=0) return {0,0,0,false};
    RTXV OP = {P.x-O.x, P.y-O.y, P.z-O.z};
    float OE = VectorDotMul(OP, vUnit);
    RTXV EP = VectorPlus(OP, VectorMul(vUnit, -OE));
    float delta = radius * radius - VectorDotMul(EP, EP);
    if(delta < 0){
        return {0,0,0,false};
    }
    
    float t = OE - sqrtf(delta);
    if(t <= 0) t = OE + sqrtf(delta);
    if(t <= 0) return {0,0,0,false};
    
    RTXV OM = VectorMul(vUnit, t);
    M = VectorPlus(OM, O);
    M.OM = t;
    return M;
}
__device__ RTXV RTXGLEVectorCalcM(RTXV v, RTXV O, RTXV P, float radius, float VLength){
    /*
     Formula:
     OE = OP * v / |v|
     OM = v/|v| * (OE - sqrtf(r^2 - (OP^2 - OE^2)))
     */
    RTXV M;
    RTXV vUnit = VectorUnit(v);
    if(!vUnit.intersect || radius<=0) return {0,0,0,false};
    RTXV OP = {P.x-O.x, P.y-O.y, P.z-O.z};
    float OE = VectorDotMul(OP, vUnit);
    RTXV EP = VectorPlus(OP, VectorMul(vUnit, -OE));
    float delta = radius * radius - VectorDotMul(EP, EP);
    if(delta < 0 || OE <= 0){
        return {0,0,0,false};
    }
    
    RTXV OM = VectorMul(vUnit, OE);
    M = VectorPlus(OM, O);
    M.OM = OE;
    return M;
}
__device__ bool RTXBVHRayAABB(const metalBVHNode &nextBVH, const RTXV &vector, const RTXV &camera){
    bool intersect = false;
    float t_enter, t_exit;
    if((camera.x >= nextBVH.C1.x && camera.x <= nextBVH.C2.x) && (camera.y >= nextBVH.C1.y && camera.y <= nextBVH.C2.y) && (camera.z >= nextBVH.C1.z && camera.z <= nextBVH.C2.z)){
        return true;
    }
    if(vector.x == 0 && (camera.x < nextBVH.C1.x || camera.x > nextBVH.C2.x))return false;
    if(vector.y == 0 && (camera.y < nextBVH.C1.y || camera.y > nextBVH.C2.y))return false;
    if(vector.z == 0 && (camera.z < nextBVH.C1.z || camera.z > nextBVH.C2.z))return false;
    /* x-axis */
    float x_tmin = -INFINITY;
    float x_tmax = INFINITY;
    if(vector.x != 0){
        float x_t1 = (nextBVH.C1.x - camera.x) / vector.x;
        float x_t2 = (nextBVH.C2.x - camera.x) / vector.x;
        
        x_tmin = dmin(x_t1, x_t2);
        x_tmax = dmax(x_t1, x_t2);
    }
    /* y-axis */
    float y_tmin = -INFINITY;
    float y_tmax = INFINITY;
    if(vector.y != 0){
        float y_t1 = (nextBVH.C1.y - camera.y) / vector.y;
        float y_t2 = (nextBVH.C2.y - camera.y) / vector.y;
        
        y_tmin = dmin(y_t1, y_t2);
        y_tmax = dmax(y_t1, y_t2);
    }
    /* z-axis */
    float z_tmin = -INFINITY;
    float z_tmax = INFINITY;
    if(vector.z != 0){
        float z_t1 = (nextBVH.C1.z - camera.z) / vector.z;
        float z_t2 = (nextBVH.C2.z - camera.z) / vector.z;
        
        z_tmin = dmin(z_t1, z_t2);
        z_tmax = dmax(z_t1, z_t2);
    }

    t_enter = dmax(dmax(x_tmin, y_tmin), z_tmin);
    t_exit = dmin(dmin(x_tmax, y_tmax), z_tmax);
    if(t_enter <= t_exit && t_exit >= 0)intersect = true;
    
    return intersect;
}

// Stackless, preorder BVH traversal: no recursion or fixed leaf capacity.
__device__ void RTXBVHRayForIntersect(const projection* parti, const metalBVHNode* nodes,
    int nodeCount, const int* indices, RTXV vector, const RTXV& camera,
    float& nearestOM, int& nearestPlanet, RTXV& M, float vectorLength,
    bool GLECalc=false, const int* passedLens=nullptr, int passedCount=0) {
    for(int i=0;i<nodeCount;) {
        const auto& n=nodes[i];
        if(!RTXBVHRayAABB(n,vector,camera)) { i=n.escape; continue; }
        for(int j=0;j<n.count;++j) {
            int p=indices[n.first+j]; bool passed=false;
            if(GLECalc) for(int k=0;k<passedCount;++k) if(passedLens[k]==p) { passed=true; break; }
            if(passed) continue;
            RTXV P={parti[p].x,parti[p].y,parti[p].z};
            RTXV hit=GLECalc?RTXGLEVectorCalcM(vector,camera,P,parti[p].GLERadius,vectorLength):RTXVectorCalcM(vector,camera,P,parti[p].r,vectorLength);
            if(hit.intersect && hit.OM>0 && hit.OM<nearestOM) { nearestOM=hit.OM; nearestPlanet=p; M=hit; }
        }
        ++i;
    }
}
__device__ void RTXBVHRayForShadow(const projection* parti,const metalBVHNode* nodes,int nodeCount,
    const int* indices,RTXV vector,const RTXV& camera,int nearestPlanet,const RTXV& M,
    const RTXV& MS,float MSLength,float& k,int sunIndex,float SSAOI) {
    for(int i=0;i<nodeCount;) {
        const auto& n=nodes[i];
        if(!RTXBVHRayAABB(n,vector,camera)) { i=n.escape; continue; }
        for(int j=0;j<n.count;++j) {
            int p=indices[n.first+j]; if(p==nearestPlanet || p==sunIndex) continue;
            RTXV hit=RTXVectorCalcM(MS,M,{parti[p].x,parti[p].y,parti[p].z},parti[p].r,MSLength);
            if(hit.intersect && hit.OM<MSLength && hit.OM>0) { k=SSAOI; return; }
        }
        ++i;
    }
}
__device__ void StellarHaloDetect(const projection *parti, const int *suns, int suns_size, const RTXV vector, const RTXV camera, uint8_t &R, uint8_t &G, uint8_t &B){
    for(int i = 0;i < suns_size;i++){
        int p = suns[i];
        
        //Check if intersect with halo of the stellar
        RTXV SC = {
            parti[p].x - camera.x, parti[p].y - camera.y, parti[p].z - camera.z
        };
        if(parti[p].r<=0) continue;
        float VLength = VectorLength(vector);
        RTXV VUnit = VectorMul(vector, 1/VLength);
        float CTLength = VectorDotMul(SC, VUnit);
        if(CTLength <= 0)continue;
        float STLength = VectorLength(VectorPlus(SC,VectorMul(VUnit,-CTLength)));
        float I = 0.0f;
        if(STLength > parti[p].r && STLength < 8 * parti[p].r){
            float q = STLength / parti[p].r;
            I += (1 - q * q / 64) / (0.8f * q * q + 0.2f);
        }else if(STLength <= parti[p].r && STLength >= 0){
            float q = STLength / parti[p].r;
            I = 1.5f - 0.5f * q * q;
        }
        R = uint8_t(dclamp(R + parti[p].c1 * I, 0.0f, 255.0f));
        G = uint8_t(dclamp(G + parti[p].c2 * I, 0.0f, 255.0f));
        B = uint8_t(dclamp(B + parti[p].c3 * I, 0.0f, 255.0f));
    }
}
__device__ void getTextureByCube(const projection &planet, const uint8_t *texture, int textureID, int S, const RTXV vector, int &c1, int &c2, int &c3, int &c4){
    if(textureID < 0 || S <= 0)return;
    float inclination = dclamp(planet.inclination, -90.0f, 90.0f) * 3.1415926f / 180.0f;
    
    RTXV rotVector = {
        vector.x * cosf(planet.rotation) + vector.y * sinf(planet.rotation) * sinf(inclination) + vector.z * sinf(planet.rotation) * cosf(inclination),
        vector.y * cosf(inclination) - vector.z * sinf(inclination),
        -vector.x * sinf(planet.rotation) + vector.y * sinf(inclination) * cosf(planet.rotation) + vector.z * cosf(planet.rotation) * cosf(inclination)
    };
    
    rotVector.x = -rotVector.x;
    
    int i, j, face;
    //px
    if(rotVector.x > 0 && rotVector.x >= fabsf(rotVector.y) && rotVector.x >= fabsf(rotVector.z)){
        float t = 1 / rotVector.x;
        
        face = 0;
        i = int((1 - t * rotVector.z) * 0.5f * S);
        j = int((1 - t * rotVector.y) * 0.5f * S);
    }
    //nx
    else if(rotVector.x <= 0 && -rotVector.x >= fabsf(rotVector.y) && -rotVector.x >= fabsf(rotVector.z)){
        float t = -1 / rotVector.x;

        face = 1;
        i = int((1 + t * rotVector.z) * 0.5f * S);
        j = int((1 - t * rotVector.y) * 0.5f * S);
    }
    //py
    else if(rotVector.y > 0 && rotVector.y >= fabsf(rotVector.x) && rotVector.y >= fabsf(rotVector.z)){
        float t = 1 / rotVector.y;

        face = 2;
        i = int((1 + t * rotVector.x) * 0.5f * S);
        j = int((1 + t * rotVector.z) * 0.5f * S);
    }
    //ny
    else if(rotVector.y <= 0 && -rotVector.y >= fabsf(rotVector.x) && -rotVector.y >= fabsf(rotVector.z)){
        float t = -1 / rotVector.y;

        face = 3;
        i = int((1 + t * rotVector.x) * 0.5f * S);
        j = int((1 - t * rotVector.z) * 0.5f * S);
    }
    //pz
    else if(rotVector.z > 0 && rotVector.z >= fabsf(rotVector.x) && rotVector.z >= fabsf(rotVector.y)){
        float t = 1 / rotVector.z;

        face = 4;
        i = int((1 + t * rotVector.x) * 0.5f * S);
        j = int((1 - t * rotVector.y) * 0.5f * S);
    }
    //nz
    else if(rotVector.z <= 0 && -rotVector.z >= fabsf(rotVector.x) && -rotVector.z >= fabsf(rotVector.y)){
        float t = -1 / rotVector.z;

        face = 5;
        i = int((1 - t * rotVector.x) * 0.5f * S);
        j = int((1 - t * rotVector.y) * 0.5f * S);
    }
    else return;
    
    i = dclamp(i, 0, S-1);
    j = dclamp(j, 0, S-1);
    
    size_t p = size_t(textureID) + (size_t(face) * S * S + j * S + i) * 4;
    
    c1 = texture[p];
    c2 = texture[p + 1];
    c3 = texture[p + 2];
    c4 = texture[p + 3];
}

__global__ void RTXPath(CudaRenderParams cfg, const projection* parti, const int* suns,
    const metalBVHNode* metalBVHCollector, const int* bvhIndices,
    const metalBVHNode* metalGLEBVHCollector, const int* gleIndices,
    const int* textureIndex,const uint8_t* texture,const int* S,const uint8_t* skyTexture,
    uint8_t* output) {
    int x=blockIdx.x*blockDim.x+threadIdx.x, y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=cfg.width || y>=cfg.height) return;
    size_t count=size_t(cfg.width)*cfg.height, index=size_t(y)*cfg.width+x;
    uint8_t* R=output; uint8_t* G=output+count; uint8_t* B=output+2*count;
    R[index]=G[index]=B[index]=0;
    RTXV ray={float(x-cfg.width/2),float(cfg.height/2-y),cfg.focal};
    /* Execute BVH & Synchronize Calculate intersect && GLE Calculation*/
    RTXV O = {0,0,0};
    RTXV V = VectorUnit({VectorDotMul(ray,cfg.matrix[0]),VectorDotMul(ray,cfg.matrix[1]),VectorDotMul(ray,cfg.matrix[2])});
    
    float nearestOM = INFINITY;
    int nearestPlanet = -1;
    RTXV M;
    
    int passedLens[16];
    int passedCount = 0;
    
    int maxCount = dclamp(cfg.gleMaxCount, 0, 16);
    
    for(int g = 0;g <= maxCount;g++){
        nearestOM = INFINITY;
        nearestPlanet = -1;
        
        RTXBVHRayForIntersect(parti, metalBVHCollector, cfg.bvhCount, bvhIndices, V, O, nearestOM, nearestPlanet, M, 1.0f);
        
        if(!(cfg.lowGLE) || cfg.gleCount == 0 || g >= maxCount)break;
        
        float GLEnearestOM = INFINITY;
        int GLEnearestPlanet = -1;
        RTXV GLEM;
        
        RTXBVHRayForIntersect(parti, metalGLEBVHCollector, cfg.gleCount, gleIndices, V, O, GLEnearestOM, GLEnearestPlanet, GLEM, 1.0f, true, passedLens, passedCount);
        
        if(GLEnearestPlanet == -1 || nearestOM <= GLEnearestOM)break;
        /* Lensing */
        int p = GLEnearestPlanet;
        RTXV B = {
            parti[p].x - GLEM.x,
            parti[p].y - GLEM.y,
            parti[p].z - GLEM.z
        };
        float b2 = VectorDotMul(B, B);
        if(b2 <= 0) break;
        float k = parti[p].GLEFactorK / b2;
        V = VectorUnit(VectorPlus(V, VectorMul(B, k)));
        O = GLEM;
        passedLens[passedCount++] = p;
    }

    
    bool isStellar = false;
    for(int i = 0;i < cfg.sunCount;i++){
        if(suns[i] == nearestPlanet){
            isStellar = true;
            break;
        }
    }
    if(nearestPlanet == -1 || isStellar){
        int RR = 0, RG = 0, RB = 0, RA = 0;
        if(cfg.hasSky && nearestPlanet == -1){
            getTextureByCube(cfg.sky, skyTexture, 0, cfg.skySize, V, RR, RG, RB, RA);
        }
        uint8_t SR = 0, SG = 0, SB = 0;
        StellarHaloDetect(parti, suns, cfg.sunCount, V, O, SR, SG, SB);
        R[index] = dmin(255, RR + SR);
        G[index] = dmin(255, RG + SG);
        B[index] = dmin(255, RB + SB);
        return ;
    }

    /* Light Magnitude & Shadow Calc*/
    RTXV Npm = {
        (M.x - parti[nearestPlanet].x)/parti[nearestPlanet].r,
        (M.y - parti[nearestPlanet].y)/parti[nearestPlanet].r,
        (M.z - parti[nearestPlanet].z)/parti[nearestPlanet].r,
    };
    float I = 0;
    float SSAOI = 0.10f;
    for(int i = 0;i < cfg.sunCount;i++){
        RTXV MS = {
            parti[suns[i]].x - M.x,
            parti[suns[i]].y - M.y,
            parti[suns[i]].z - M.z
        };
        float MSLength = sqrtf(
                                    MS.x * MS.x +
                                    MS.y * MS.y +
                                    MS.z * MS.z
                                    );
        if(!(MSLength>0)) continue;
        RTXV Nps = {
            MS.x/MSLength,
            MS.y/MSLength,
            MS.z/MSLength
        };
        float k = 1.0f;
        RTXBVHRayForShadow(parti, metalBVHCollector, cfg.bvhCount, bvhIndices, MS, M, nearestPlanet, M, MS, MSLength, k, suns[i], SSAOI);
        I = dmax(Npm.x * Nps.x + Npm.y * Nps.y + Npm.z * Nps.z, 0.0f) * (1 - SSAOI) * k + SSAOI;
        
        //Texture Renderer
        int c1 = parti[nearestPlanet].c1;
        int c2 = parti[nearestPlanet].c2;
        int c3 = parti[nearestPlanet].c3;
        int c4 = parti[nearestPlanet].c4;
        if(textureIndex[nearestPlanet] >= 0){
            getTextureByCube(parti[nearestPlanet], texture, textureIndex[nearestPlanet], S[nearestPlanet], Npm, c1, c2, c3, c4);
        }
        
        R[index] = uint8_t(dclamp(float(R[index]) + (
                         ((parti[suns[i]].c1 - c1) * 0.05f + c1) * I),0.0f,255.0f));
        G[index] = uint8_t(dclamp(float(G[index]) + (
                          ((parti[suns[i]].c2 - c2) * 0.05f + c2) * I),0.0f,255.0f));
        B[index] = uint8_t(dclamp(float(B[index]) + (
                          ((parti[suns[i]].c3 - c3) * 0.05f + c3) * I),0.0f,255.0f));
    }
    
    if(cfg.reflect > 1){
        RTXV MrPre = M;
        RTXV Mr;
        RTXV DirectVector = V;
        projection PreP = parti[nearestPlanet];
        float WR = 1.0f;
        float RRefPre = R[index], GRefPre = G[index], BRefPre = B[index];
        float RR = R[index], GG = G[index], BB = B[index];
        for(int r = 1;r < cfg.reflect;r++){
            WR *= PreP.reflection;
            
            RTXV N = VectorMul(
                               {MrPre.x - PreP.x, MrPre.y - PreP.y, MrPre.z - PreP.z},
                               1 / PreP.r
                               );
            RTXV ReflectVector = VectorPlus(DirectVector, VectorMul(N, VectorDotMul(DirectVector, N) * (-2)));
            DirectVector = ReflectVector;
            float nearestOMRef = INFINITY;
            int nearestPlanetRef = -1;
            RTXBVHRayForIntersect(parti, metalBVHCollector, cfg.bvhCount, bvhIndices, ReflectVector, MrPre, nearestOMRef, nearestPlanetRef, Mr, VectorLength(ReflectVector));
            bool isStellarRef = false;
            for(int i = 0;i < cfg.sunCount;i++){
                if(suns[i] == nearestPlanetRef){
                    isStellarRef = true;
                    break;
                }
            }
            if(nearestPlanetRef == -1 || isStellarRef){
                uint8_t SR = 0, SG = 0, SB = 0;
                StellarHaloDetect(parti, suns, cfg.sunCount, ReflectVector, MrPre, SR, SG, SB);
                RR += (float(SR) - RRefPre) * WR;
                GG += (float(SG) - GRefPre) * WR;
                BB += (float(SB) - BRefPre) * WR;
                break;
            }
            MrPre = Mr;
            PreP = parti[nearestPlanetRef];
            /* Light Magnitude */
            RTXV NpmRef = {
                (Mr.x - parti[nearestPlanetRef].x)/parti[nearestPlanetRef].r,
                (Mr.y - parti[nearestPlanetRef].y)/parti[nearestPlanetRef].r,
                (Mr.z - parti[nearestPlanetRef].z)/parti[nearestPlanetRef].r
            };
            
            float3 RefColor = make_float3(0,0,0);
            for(int i = 0;i < cfg.sunCount;i++){
                float PSRef = sqrtf(
                                         powf(parti[suns[i]].x - parti[nearestPlanetRef].x, 2) + powf(parti[suns[i]].y - parti[nearestPlanetRef].y, 2) + powf(parti[suns[i]].z - parti[nearestPlanetRef].z, 2)
                                         );
                if(!(PSRef>0)) continue;
                RTXV NpsRef = {
                    (parti[suns[i]].x - parti[nearestPlanetRef].x)/PSRef,
                    (parti[suns[i]].y - parti[nearestPlanetRef].y)/PSRef,
                    (parti[suns[i]].z - parti[nearestPlanetRef].z)/PSRef,
                };
                float MSLengthRef = sqrtf(
                                         powf((parti[suns[i]].x - Mr.x), 2) +
                                         powf((parti[suns[i]].y - Mr.y), 2) +
                                         powf((parti[suns[i]].z - Mr.z), 2)
                                         );
                if(!(MSLengthRef>0)) continue;
                RTXV MSRef = {
                    parti[suns[i]].x - Mr.x,
                    parti[suns[i]].y - Mr.y,
                    parti[suns[i]].z - Mr.z,
                };
                float k = 1.0f;
                float Ir = dmax(
                               VectorDotMul(NpmRef, NpsRef) * (1.0f - SSAOI) + SSAOI,
                               0.0f
                               );
                RTXBVHRayForShadow(parti, metalBVHCollector, cfg.bvhCount, bvhIndices, MSRef, Mr, nearestPlanetRef, Mr, MSRef, MSLengthRef, k, suns[i], SSAOI);
                Ir += dmax((NpmRef.x * NpsRef.x + NpmRef.y * NpsRef.y + NpmRef.z * NpsRef.z) * (1 - SSAOI) * k + SSAOI, 0.0f);
                if(k < 1.0f)Ir = SSAOI;
                
                //Texture Renderer
                int c1Ref = parti[nearestPlanetRef].c1;
                int c2Ref = parti[nearestPlanetRef].c2;
                int c3Ref = parti[nearestPlanetRef].c3;
                int c4Ref = parti[nearestPlanetRef].c4;
                if(textureIndex[nearestPlanetRef] >= 0){
                    getTextureByCube(parti[nearestPlanetRef], texture, textureIndex[nearestPlanetRef], S[nearestPlanetRef], NpmRef, c1Ref, c2Ref, c3Ref, c4Ref);
                }
                
                float3 contribution = make_float3((parti[suns[i]].c1 - c1Ref) * 0.05f + c1Ref,
                (parti[suns[i]].c2 - c2Ref) * 0.05f + c2Ref,
                (parti[suns[i]].c3 - c3Ref) * 0.05f + c3Ref);
                RefColor.x += contribution.x*Ir; RefColor.y += contribution.y*Ir; RefColor.z += contribution.z*Ir;
            }
            RR += (RefColor.x - RRefPre) * WR;
            GG += (RefColor.y - GRefPre) * WR;
            BB += (RefColor.z - BRefPre) * WR;
            
            RRefPre = RefColor.x;
            GRefPre = RefColor.y;
            BRefPre = RefColor.z;
        }
        R[index] = uint8_t(dclamp(RR, 0.0f, 255.0f));
        G[index] = uint8_t(dclamp(GG, 0.0f, 255.0f));
        B[index] = uint8_t(dclamp(BB, 0.0f, 255.0f));
    }
}

} // namespace
bool gpu_render(const CudaRenderParams& cfg,const CudaProjection* particles,const int* suns,
    const CudaBVHNode* bvh,const int* bvhIndices,size_t bvhIndexCount,
    const CudaBVHNode* gle,const int* gleIndices,size_t gleIndexCount,
    const int* textureIndex,const int* sizes,const uint8_t* texture,size_t textureBytes,
    const uint8_t* skyTexture,size_t skyBytes,bool updateTextures,bool updateSky,uint8_t* rgbPlanes) {
    if(cfg.width<=0 || cfg.height<=0) return true;
    try {
        dParticles.upload(particles,cfg.particleCount); dSuns.upload(suns,cfg.sunCount);
        dBVH.upload(bvh,cfg.bvhCount); dIndices.upload(bvhIndices,bvhIndexCount);
        dGLE.upload(gle,cfg.gleCount); dGLEIndices.upload(gleIndices,gleIndexCount);
        if(updateTextures || !dTexture.ptr) { dTexIndex.upload(textureIndex,cfg.particleCount); dSizes.upload(sizes,cfg.particleCount); dTexture.upload(texture,textureBytes); }
        if(updateSky || !dSky.ptr) dSky.upload(skyTexture,skyBytes);
        size_t count=size_t(cfg.width)*cfg.height; dRGB.reserve(3*count);
        dim3 block(16,16),grid((cfg.width+15)/16,(cfg.height+15)/16);
        RTXPath<<<grid,block>>>(cfg,dParticles.ptr,dSuns.ptr,dBVH.ptr,dIndices.ptr,dGLE.ptr,dGLEIndices.ptr,dTexIndex.ptr,dTexture.ptr,dSizes.ptr,dSky.ptr,dRGB.ptr);
        ck(cudaGetLastError(),"RTXPath launch"); ck(cudaMemcpy(rgbPlanes,dRGB.ptr,3*count,cudaMemcpyDeviceToHost),"RTX D2H");
        return true;
    } catch(const std::exception& e) { cuda_detail::set_error(e.what()); return false; }
}
void cuda_detail::shutdown_rtx() {
    dParticles.clear(); dSuns.clear(); dIndices.clear(); dGLEIndices.clear(); dTexIndex.clear(); dSizes.clear();
    dBVH.clear(); dGLE.clear(); dTexture.clear(); dSky.clear(); dRGB.clear();
}
