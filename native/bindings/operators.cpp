// Torch dispatcher for the statically embedded CUDA translation units.
// The binary ABI is Linux x86-64. No CUDA source is accepted at runtime.
#include <ATen/core/Tensor.h>
#include <torch/library.h>
#include <cuda.h>
#include <array>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#ifdef CG_COLLISION_TEST_ONLY
#define CG_UNITS(X) X(solid)
#else
#define CG_UNITS(X) \
  X(gpu_geometry) X(source_band) X(seed_cache) X(seed_cache_float) X(solid) X(rays0) X(rays1) \
  X(band_cache) X(geometry) X(ray_sign) X(batch) X(precise) X(memory_extend) X(repair_offset) \
  X(jacobi) X(solid_margin) X(shadow) X(shaft_ray) X(stepped) X(exact_distance) X(local_drop_kernel) \
  X(d0_certificate) X(disjoint) X(fast_stops) X(mesh_distance_guard) X(near_changed) \
  X(platform_distance) X(redistance) X(sampling_ops) X(seed_mesh) X(stop_heights) X(verify_guard) X(wave_bnb)
#endif
#define CG_DECLARE(name) extern "C" const unsigned char _binary_##name##_cubin_start[];
CG_UNITS(CG_DECLARE)

namespace {
void check(CUresult result) {
    if (result == CUDA_SUCCESS) return;
    const char* msg = nullptr;
    cuGetErrorString(result, &msg);
    TORCH_CHECK(false, "CUDA Driver API: ", msg ? msg : "unknown error", " (", int(result), ")");
}

struct Module {
    CUmodule image = nullptr;
    std::map<std::string, CUfunction> functions;
};
CUfunction resolve(const std::string& unit, const std::string& name) {
#define CG_ITEM(name) {#name,_binary_##name##_cubin_start},
    static const std::map<std::string,const unsigned char*> images{CG_UNITS(CG_ITEM)};
    static std::mutex mutex;
    static std::map<CUcontext,std::map<std::string, Module>> cache;
    CUcontext current;
    check(cuCtxGetCurrent(&current));
    TORCH_CHECK(current, "initialize a CUDA device before resolving a kernel");
    std::lock_guard<std::mutex> guard(mutex);
    const auto binary = images.find(unit);
    TORCH_CHECK(binary!=images.end(),"unknown device module ",unit);
    auto& mod = cache[current][unit];
    if (!mod.image) check(cuModuleLoadData(&mod.image,binary->second));
    auto& fn=mod.functions[name];
    if (!fn) check(cuModuleGetFunction(&fn,mod.image,name.c_str()));
    return fn;
}

void prepare(const std::string& unit,const std::string& name) {
    (void)resolve(unit,name);
}

// The caller provides a launch stream and the original kernel parameter order.
// Tensor slots bind to storage directly. Non-tensor slots preserve the exact
// bit patterns of typed scalars and array-interface device addresses.
void launch(const std::string& unit, const std::string& name, at::TensorList tensors,
            at::IntArrayRef indices, at::IntArrayRef packed, at::IntArrayRef dims, int64_t stream) {
    TORCH_CHECK(dims.size()==6 && indices.size()==tensors.size(),"invalid CUDA invocation");
    for (auto x:dims) TORCH_CHECK(x>0 && x<=UINT32_MAX,"invalid launch dimension");
    std::vector<int64_t> args(packed.begin(),packed.end());
    for (size_t j=0;j<tensors.size();++j) {
        TORCH_CHECK(tensors[j].is_cuda() && !tensors[j].requires_grad(), "solver expects CUDA tensors without gradients");
        TORCH_CHECK(indices[j]>=0 && size_t(indices[j])<args.size(),"invalid tensor argument index");
        args[indices[j]]=reinterpret_cast<int64_t>(tensors[j].data_ptr());
    }
    std::vector<void*> ptrs;
    ptrs.reserve(args.size());
    for (auto& val:args) ptrs.push_back(&val);
    auto fn=resolve(unit,name);
    check(cuLaunchKernel(fn,dims[0],dims[1],dims[2],dims[3],dims[4],dims[5],0,
                         reinterpret_cast<CUstream>(stream),ptrs.data(),nullptr));
}
} // namespace

TORCH_LIBRARY(carvable_geom, m) {
    m.def("prepare(str unit, str name) -> ()", &prepare);
    m.def("launch(str unit, str name, Tensor(a!)[] tensors, int[] indices, int[] packed, int[] dims, int stream) -> ()", &launch);
}
