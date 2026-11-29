//
//  pos2.mm
//  Space Simulator App
//
//  Created by Steve William on 2/27/26.
//

#include <metal_stdlib>
using namespace metal;

float VectorCollision(const float m1, const float m2, const float v1, const float v2, const float k){
    return (m1 * v1 + m2 * v2 - k * m2 * (v1 - v2)) / (m1 + m2);
}
static struct RTXV{
    float x, y, z;
};
static float VectorLength(RTXV A){
    return fast::sqrt(A.x * A.x + A.y * A.y + A.z * A.z);
}
static RTXV VectorUnit(RTXV A){
    float abs = VectorLength(A);
    RTXV Result = {
        A.x / abs, A.y / abs, A.z / abs
    };
    return Result;
}
static float VectorDotMul(RTXV A, RTXV B){
    return A.x * B.x + A.y * B.y + A.z * B.z;
}

kernel void comp(device const float* newx[[buffer(0)]],
                 device const float* newy[[buffer(1)]],
                 device const float* newz[[buffer(2)]],
                 device float* vx[[buffer(3)]],
                 device float* vy[[buffer(4)]],
                 device float* vz[[buffer(5)]],
                 device float* ax[[buffer(6)]],
                 device float* ay[[buffer(7)]],
                 device float* az[[buffer(8)]],
                 constant float& dt[[buffer(9)]],
                 device float* mass[[buffer(10)]],
                 device float* radius[[buffer(11)]],
                 constant long& N[[buffer(12)]],
                 device const float* G[[buffer(13)]],
                 device const bool* SpaceShipMode[[buffer(14)]],
                 device const bool *Collision[[buffer(15)]],
                 device const float *Collisionk[[buffer(16)]],
                 device const float *oldvx[[buffer(17)]],
                 device const float *oldvy[[buffer(18)]],
                 device const float *oldvz[[buffer(19)]],
                 device float* dp[[buffer(20)]],
                 uint id [[thread_position_in_grid]]
                 ){
    
    float newax=0;
    float neway=0;
    float newaz=0;
    vx[id] = oldvx[id];
    vy[id] = oldvy[id];
    vz[id] = oldvz[id];
    
    float dpx = 0, dpy = 0, dpz = 0;
    for(long i=0;i<N;i++){
        if(i==id)continue;
        float dx=newx[i]-newx[id];
        float dy=newy[i]-newy[id];
        float dz=newz[i]-newz[id];
        
        float r2 = dx*dx + dy*dy + dz*dz + 1e-9f;
        float r = rsqrt(r2);
        float r_inv3 = r*r*r;
        float cF = *G * mass[i] * r_inv3;
        
        newax+=dx*cF;
        neway+=dy*cF;
        newaz+=dz*cF;
        
        if(*Collision){
            float R = radius[i] + radius[id];
            float dist = sqrt(dx*dx + dy*dy + dz*dz);
            if(dist <= R && dist > 0.0f){
                RTXV vec = {dx, dy, dz};
                vec = VectorUnit(vec);
                
                float v1 = VectorDotMul({oldvx[id], oldvy[id], oldvz[id]}, vec);
                float v2 = VectorDotMul({oldvx[i], oldvy[i], oldvz[i]}, vec);
                
                if(v1 > v2){
                    float dv = VectorCollision(mass[id], mass[i], v1, v2, *Collisionk) - v1;
                    
                    vx[id] += dv * vec.x;
                    vy[id] += dv * vec.y;
                    vz[id] += dv * vec.z;
                }
                
                float D = (R - dist) * mass[i] / (mass[id] + mass[i]);
                dp[id*3]   = dpx;
                dp[id*3+1] = dpy;
                dp[id*3+2] = dpz;
            }
        }
    }
    vx[id]+=0.5*(ax[id]+newax)*dt;
    vy[id]+=0.5*(ay[id]+neway)*dt;
    vz[id]+=0.5*(az[id]+newaz)*dt;
    
    ax[id]=newax;
    ay[id]=neway;
    az[id]=newaz;
}
kernel void shader(texture2d<float, access::write> outTexture [[texture(0)]],
                   constant float2& pos [[buffer(0)]],
                   constant float4& color[[buffer(1)]],
                   device const float* lx[[buffer(2)]],
                   device const float* ly[[buffer(3)]],
                   device const float* lz[[buffer(4)]],
                   device const float* r[[buffer(5)]],
                   uint2 gid[[thread_position_in_grid]]){
    float nx=((float)gid.x/ *r)-1.0f;
    float ny=((float)gid.y/ *r)-1.0f;
    float nz=sqrt(1.0-(nx*nx+ny*ny));
    
    float intensity=nx**lx+ny**ly+nz**lz;
    if(intensity<0)intensity=abs(intensity*0.03);
    float4 final_color=float4(color.rgb*intensity,color.a);
    uint2 final_pos=uint2(pos.x+(float)gid.x-*r,pos.y+(float)gid.y-*r);
    outTexture.write(final_color,final_pos);
}
