#include "params.h"
#include <optix_device.h>
extern "C" __constant__ Params params;

extern "C" __global__ void __miss__empty() {
    optixSetPayload_0(0u);
}
extern "C" __global__ void __closesthit__triangle() {
    optixSetPayload_0(optixGetPrimitiveIndex()+1u);
    optixSetPayload_1(__float_as_uint(optixGetRayTmax()));
}
static __forceinline__ __device__ bool trace(float3 origin, float3 direction, PoseResult& result) {
    unsigned int primitive=0u, t=0u;
    optixTrace(params.gas, origin, direction, 0.f, 1.e20f, 0.f,
               OptixVisibilityMask(255),
               OPTIX_RAY_FLAG_DISABLE_ANYHIT | OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT,
               0, 1, 0, primitive, t);
    ++result.ray_count;
    if (!primitive) return false;
    result.clear=0; result.primitive=int(primitive)-1; result.hit_t=__uint_as_float(t);
    return true;
}
extern "C" __global__ void __raygen__poses() {
    const int i=optixGetLaunchIndex().x;
    if(i>=params.count) return;
    PoseResult result={1,-1,-1,0,-1.f,0};
    const double* c=params.centres+3*i;
    if(params.mode==1) {
        const double* d=params.direct_directions+3*i;
        trace(make_float3(float(c[0]),float(c[1]),float(c[2])),
              make_float3(float(d[0]),float(d[1]),float(d[2])),result);
    } else {
        const int axis=params.choices[i];
        const double* d=params.axes+3*axis;
        const float3 direction=make_float3(float(d[0]),float(d[1]),float(d[2]));
        // Preserve legacy holder-first, then shaft, first-hit early exit.
        // Placement comes directly from the shared float64 snapshot/template.
        for(int order=0;order<303;++order) {
            const int sample=order<158?145+order:order-158;
            const double* offset=params.offsets+(axis*303+sample)*3;
            const float3 origin=make_float3(float(c[0]+offset[0]),float(c[1]+offset[1]),float(c[2]+offset[2]));
            if(trace(origin,direction,result)) {result.sample=sample;break;}
        }
    }
    params.output[i]=result;
}
