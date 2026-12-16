#include "collision/gpu_geometry.cu"
#include "collision/source_band.cuh"

extern "C" __global__ void repair_offset(const int* xyz,const float* raw,const float* prior,int n,
 double h,double R,double cap,const double* tris,const double* fn,const double* vn,const double* en,const double* area,const int* original,
 const double* lows,const double* highs,const int* left,const int* right,const int* start,const int* count,
 float* out,unsigned char* status){
 int i=blockDim.x*blockIdx.x+threadIdx.x;if(i>=n)return;
 if(raw[i]<0){out[i]=prior[i];status[i]=0;return;}
 double3 p=make_double3(-1+xyz[3*i]*h,-1+xyz[3*i+1]*h,-1+xyz[3*i+2]*h);
 NearestResult r=nearest_capped_result(p,cap*cap,tris,original,lows,highs,left,right,start,count);
 if(r.bad){out[i]=prior[i];status[i]=3;return;}
 if(r.face<0){out[i]=fmax((double)prior[i],(cap-R)/h);status[i]=1;return;}
 out[i]=(float)((sqrt(fmax(r.best,0.))-R)/h);status[i]=2;
}
