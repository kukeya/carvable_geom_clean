#include "collision/seed_cache.cu"
#include "collision/source_band.cuh"
extern "C" __global__ void bounded_distance_grid(double h,double cap,
 const double* tris,const double* fn,const double* vn,const double* en,const double* area,const int* original,
 const double* lows,const double* highs,const int* left,const int* right,const int* start,const int* count,
 double* distance,unsigned char* badout,unsigned char* censored){
 int i=blockDim.x*blockIdx.x+threadIdx.x;if(i>=16777216)return;
 double3 p=grid_point(i/65536,(i/256)%256,i%256,h);
 NearestResult r=nearest_capped_result(p,cap*cap,tris,original,lows,highs,left,right,start,count);bool bad=r.bad;
 if(r.face>=0)signed_result(p,r,tris,fn,vn,en,area,bad);
 distance[i]=r.face>=0?sqrt(fmax(0.,r.best)):cap;badout[i]=bad?1:0;censored[i]=r.face<0?1:0;
}
