#pragma once
#include <optix.h>
#include <cuda_runtime.h>

struct PoseResult {
    int clear, primitive, sample, ray_count;
    float hit_t;
    int reserved;
};
struct Params {
    OptixTraversableHandle gas;
    const double* centres;
    const int* choices;
    const double* offsets;
    const double* axes;
    const double* direct_directions;
    int count, mode;
    PoseResult* output;
};
