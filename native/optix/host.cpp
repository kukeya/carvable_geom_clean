#include "params.h"
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <cuda.h>
extern "C" const char _binary_device_ptx_start[];
extern "C" const char _binary_device_ptx_end[];
#include <stdexcept>
#include <string>
#include <vector>
#include <cstring>

namespace {
thread_local std::string error_message;
void cuda_check(cudaError_t e) {if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
void optix_check(OptixResult e) {if(e!=OPTIX_SUCCESS)throw std::runtime_error(std::string(optixGetErrorName(e))+": "+optixGetErrorString(e));}
template<class T> void allocate(T*& p,size_t n) {cuda_check(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));}
template<class T> void upload(T*& p,const T* a,size_t n) {allocate(p,n);cuda_check(cudaMemcpy(p,a,n*sizeof(T),cudaMemcpyHostToDevice));}
struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) Record {char header[OPTIX_SBT_RECORD_HEADER_SIZE];};
struct Scene {
    OptixDeviceContext context=nullptr;
    OptixModule module=nullptr;
    OptixProgramGroup rg=nullptr,ms=nullptr,hg=nullptr;
    OptixPipeline pipeline=nullptr;
    OptixShaderBindingTable sbt={};
    CUstream stream=nullptr;
    float* vertices=nullptr;unsigned int* faces=nullptr;
    unsigned char* gas_buffer=nullptr;
    Record *rg_record=nullptr,*ms_record=nullptr,*hg_record=nullptr;
    double *centres=nullptr,*axes=nullptr,*offsets=nullptr,*direct=nullptr;
    int* choices=nullptr;PoseResult* results=nullptr;Params* device_params=nullptr;
    Params params={};size_t capacity=0;
    cudaEvent_t ev_a=nullptr,ev_b=nullptr,ev_c=nullptr;
    void reserve(size_t n) {
        if(n<=capacity)return;
        cudaFree(centres);cudaFree(choices);cudaFree(results);cudaFree(direct);
        capacity=n;allocate(centres,3*n);allocate(choices,n);allocate(results,n);allocate(direct,3*n);
    }
    Scene(const char* ptx_path,const float* v,int nv,const unsigned int* f,int nf,const double* off,const double* ax) {
        cuda_check(cudaFree(nullptr));optix_check(optixInit());
        CUcontext current=nullptr;if(cuCtxGetCurrent(&current)!=CUDA_SUCCESS)throw std::runtime_error("CUDA context unavailable");
        OptixDeviceContextOptions dc={};optix_check(optixDeviceContextCreate(current,&dc,&context));
        cuda_check(cudaStreamCreate(&stream));
        const std::string code(_binary_device_ptx_start,_binary_device_ptx_end);
        if(code.empty())throw std::runtime_error("empty PTX");
        OptixModuleCompileOptions mc={};mc.maxRegisterCount=50;mc.optLevel=OPTIX_COMPILE_OPTIMIZATION_DEFAULT;mc.debugLevel=OPTIX_COMPILE_DEBUG_LEVEL_NONE;
        OptixPipelineCompileOptions pc={};pc.traversableGraphFlags=OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
        pc.numPayloadValues=2;pc.numAttributeValues=2;pc.pipelineLaunchParamsVariableName="params";
        pc.usesPrimitiveTypeFlags=OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
        char log[8192];size_t size=sizeof(log);
        auto status=optixModuleCreateFromPTX(context,&mc,&pc,code.data(),code.size(),log,&size,&module);
        if(status!=OPTIX_SUCCESS)throw std::runtime_error(std::string("PTX: ")+log);
        OptixProgramGroupOptions po={};OptixProgramGroupDesc pd={};
        pd.kind=OPTIX_PROGRAM_GROUP_KIND_RAYGEN;pd.raygen.module=module;pd.raygen.entryFunctionName="__raygen__poses";
        size=sizeof(log);optix_check(optixProgramGroupCreate(context,&pd,1,&po,log,&size,&rg));
        pd={};pd.kind=OPTIX_PROGRAM_GROUP_KIND_MISS;pd.miss.module=module;pd.miss.entryFunctionName="__miss__empty";
        size=sizeof(log);optix_check(optixProgramGroupCreate(context,&pd,1,&po,log,&size,&ms));
        pd={};pd.kind=OPTIX_PROGRAM_GROUP_KIND_HITGROUP;pd.hitgroup.moduleCH=module;pd.hitgroup.entryFunctionNameCH="__closesthit__triangle";
        size=sizeof(log);optix_check(optixProgramGroupCreate(context,&pd,1,&po,log,&size,&hg));
        OptixProgramGroup groups[]={rg,ms,hg};OptixPipelineLinkOptions pl={};pl.maxTraceDepth=1;
        size=sizeof(log);optix_check(optixPipelineCreate(context,&pc,&pl,groups,3,log,&size,&pipeline));
        optix_check(optixPipelineSetStackSize(pipeline,0,0,4096,1));
        Record rr={},mr={},hr={};optix_check(optixSbtRecordPackHeader(rg,&rr));optix_check(optixSbtRecordPackHeader(ms,&mr));optix_check(optixSbtRecordPackHeader(hg,&hr));
        upload(rg_record,&rr,1);upload(ms_record,&mr,1);upload(hg_record,&hr,1);
        sbt.raygenRecord=reinterpret_cast<CUdeviceptr>(rg_record);
        sbt.missRecordBase=reinterpret_cast<CUdeviceptr>(ms_record);sbt.missRecordStrideInBytes=sizeof(Record);sbt.missRecordCount=1;
        sbt.hitgroupRecordBase=reinterpret_cast<CUdeviceptr>(hg_record);sbt.hitgroupRecordStrideInBytes=sizeof(Record);sbt.hitgroupRecordCount=1;
        refresh_geometry(v,nv,f,nf);
        upload(offsets,off,401*303*3);upload(axes,ax,401*3);allocate(device_params,1);
        params.offsets=offsets;params.axes=axes;
        cuda_check(cudaEventCreate(&ev_a));cuda_check(cudaEventCreate(&ev_b));cuda_check(cudaEventCreate(&ev_c));
    }
    // Preserve context, PTX pipeline, SBT, tool and query buffers across updates.
    void refresh_geometry(const float* v,int nv,const unsigned int* f,int nf) {
        cuda_check(cudaStreamSynchronize(stream));
        cuda_check(cudaFree(vertices)); vertices=nullptr;
        cuda_check(cudaFree(faces)); faces=nullptr;
        cuda_check(cudaFree(gas_buffer)); gas_buffer=nullptr;
        upload(vertices,v,size_t(nv)*3);upload(faces,f,size_t(nf)*3);
        CUdeviceptr vertex_ptr=reinterpret_cast<CUdeviceptr>(vertices);unsigned int flags=OPTIX_GEOMETRY_FLAG_NONE;
        OptixBuildInput bi={};bi.type=OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        bi.triangleArray.vertexFormat=OPTIX_VERTEX_FORMAT_FLOAT3;bi.triangleArray.vertexStrideInBytes=3*sizeof(float);bi.triangleArray.numVertices=nv;bi.triangleArray.vertexBuffers=&vertex_ptr;
        bi.triangleArray.indexFormat=OPTIX_INDICES_FORMAT_UNSIGNED_INT3;bi.triangleArray.indexStrideInBytes=3*sizeof(unsigned int);bi.triangleArray.numIndexTriplets=nf;bi.triangleArray.indexBuffer=reinterpret_cast<CUdeviceptr>(faces);
        bi.triangleArray.flags=&flags;bi.triangleArray.numSbtRecords=1;
        OptixAccelBuildOptions ao={};ao.buildFlags=OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;ao.operation=OPTIX_BUILD_OPERATION_BUILD;
        OptixAccelBufferSizes bytes;optix_check(optixAccelComputeMemoryUsage(context,&ao,&bi,1,&bytes));
        unsigned char* temporary=nullptr;allocate(temporary,bytes.tempSizeInBytes);allocate(gas_buffer,bytes.outputSizeInBytes);
        optix_check(optixAccelBuild(context,stream,&ao,&bi,1,reinterpret_cast<CUdeviceptr>(temporary),bytes.tempSizeInBytes,reinterpret_cast<CUdeviceptr>(gas_buffer),bytes.outputSizeInBytes,&params.gas,nullptr,0));
        cuda_check(cudaStreamSynchronize(stream));cudaFree(temporary);
    }
    void run(const double* c,const int* axis,const double* directions,int n,int mode,PoseResult* out,double* seconds) {
        if(n<=0)return;reserve(n);
        cuda_check(cudaMemcpyAsync(centres,c,3*size_t(n)*sizeof(double),cudaMemcpyHostToDevice,stream));
        if(mode)cuda_check(cudaMemcpyAsync(direct,directions,3*size_t(n)*sizeof(double),cudaMemcpyHostToDevice,stream));
        else cuda_check(cudaMemcpyAsync(choices,axis,size_t(n)*sizeof(int),cudaMemcpyHostToDevice,stream));
        params.centres=centres;params.choices=choices;params.direct_directions=direct;params.count=n;params.mode=mode;params.output=results;
        cuda_check(cudaMemcpyAsync(device_params,&params,sizeof(params),cudaMemcpyHostToDevice,stream));
        cuda_check(cudaEventRecord(ev_a,stream));
        optix_check(optixLaunch(pipeline,stream,reinterpret_cast<CUdeviceptr>(device_params),sizeof(params),&sbt,n,1,1));
        cuda_check(cudaEventRecord(ev_b,stream));
        cuda_check(cudaMemcpyAsync(out,results,size_t(n)*sizeof(PoseResult),cudaMemcpyDeviceToHost,stream));
        cuda_check(cudaEventRecord(ev_c,stream));cuda_check(cudaStreamSynchronize(stream));
        float a=0,b=0;cuda_check(cudaEventElapsedTime(&a,ev_a,ev_b));cuda_check(cudaEventElapsedTime(&b,ev_b,ev_c));seconds[0]=a*.001;seconds[1]=b*.001;
    }
    ~Scene() {
        cudaFree(centres);cudaFree(choices);cudaFree(results);cudaFree(direct);cudaFree(offsets);cudaFree(axes);cudaFree(vertices);cudaFree(faces);cudaFree(gas_buffer);cudaFree(device_params);
        cudaFree(rg_record);cudaFree(ms_record);cudaFree(hg_record);
        if(pipeline)optixPipelineDestroy(pipeline);if(rg)optixProgramGroupDestroy(rg);if(ms)optixProgramGroupDestroy(ms);if(hg)optixProgramGroupDestroy(hg);if(module)optixModuleDestroy(module);if(context)optixDeviceContextDestroy(context);
        if(ev_a)cudaEventDestroy(ev_a);if(ev_b)cudaEventDestroy(ev_b);if(ev_c)cudaEventDestroy(ev_c);if(stream)cudaStreamDestroy(stream);
    }
};
}
extern "C" {
const char* fogas_error() {return error_message.c_str();}
void* fogas_create(const char* ptx,const float* v,int nv,const unsigned int* f,int nf,const double* offsets,const double* axes) {
    try{return new Scene(ptx,v,nv,f,nf,offsets,axes);}catch(const std::exception& e){error_message=e.what();return nullptr;}
}
int fogas_query(void* handle,const double* centres,const int* choices,const double* directions,int n,int mode,PoseResult* result,double* seconds) {
    try{static_cast<Scene*>(handle)->run(centres,choices,directions,n,mode,result,seconds);return 0;}catch(const std::exception& e){error_message=e.what();return -1;}
}
int refresh_geometry(void* handle,const float* v,int nv,const unsigned int* f,int nf) {
    try {
        static_cast<Scene*>(handle)->refresh_geometry(v,nv,f,nf);
        return 0;
    } catch(const std::exception& e) {
        error_message=e.what();
        return -1;
    }
}
void fogas_destroy(void* handle) {delete static_cast<Scene*>(handle);}
}
