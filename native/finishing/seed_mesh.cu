#include "platform_distance.cu"

extern "C" __global__ void seed_mesh_nearest(const double* pts,int n,const double* tri,
 const int* original,const double* low,const double* high,const int* left,const int* right,
 const int* begin,const int* count,double* distances,double* feet){
 int i=threadIdx.x+blockIdx.x*blockDim.x;
 if(i>=n)return;
 NearestResult r=nearest_result(load3(pts+3*i),tri,original,low,high,left,right,begin,count);
 distances[i]=sqrt(r.best);
 feet[3*i]=r.closest.x;feet[3*i+1]=r.closest.y;feet[3*i+2]=r.closest.z;
}
