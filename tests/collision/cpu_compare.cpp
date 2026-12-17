// Both kernels use a single independent thread per pose. Emulate that index
// on CPU to test the actual traversal and triangle predicates, not a rewrite.
#include <cmath>
#define __device__
#define __global__
struct float3 { float x,y,z; };
static float3 make_float3(float x,float y,float z) { return {x,y,z}; }
struct Dim { int x; };
static thread_local Dim blockIdx, blockDim{128}, threadIdx;
namespace original {
#define solid_query baseline_query
#include "baseline/solid.cu"
#undef solid_query
}
#include "solid.cu"
static_assert(sizeof(Box32)==6*sizeof(float));

extern "C" void run_poses(int baseline,
 const double* tris,const int* ids,const double* lo,const double* hi,
 const int* left,const int* right,const int* starts,const int* counts,
 const double* q,const double* axes,const int* hit,const int* inv,
 const Box32* nodes,const Box32* leaves,float margin,
 int n,int direct,double R,double L,double H,double guard,
 int* status,int* face,int* component,double* point,double* depth,int* visits,int* tests){
 for(int i=0;i<n;i++){
   blockIdx.x=i/128;
   threadIdx.x=i%128;
   if(baseline)
     original::baseline_query(tris,ids,lo,hi,left,right,starts,counts,q,axes,hit,inv,
       n,direct,R,L,H,guard,status,face,component,point,depth,visits,tests);
   else
     solid_query(tris,ids,lo,hi,left,right,starts,counts,q,axes,hit,inv,nodes,leaves,
       margin,n,direct,R,L,H,guard,status,face,component,point,depth,visits,tests);
 }
}
