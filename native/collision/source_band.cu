#include "gpu_geometry.cu"
#include "source_band.cuh"
extern "C" __global__ void source_capped_grid(
 const unsigned char* inside,const double* reference,const unsigned char* protected_node,
 int n,double h,double minimum,double R,double cap,double roundoff,double machine_guard,
 const double* tris,const double* fn,const double* vn,const double* en,const double* area,const int* original,
 const double* lows,const double* highs,const int* left,const int* right,const int* start,const int* count,
 float* out_level,unsigned char* out_status){
 int i=blockDim.x*blockIdx.x+threadIdx.x;if(i>=n*n*n)return;
 if(inside[i]||reference[i]<=0){out_level[i]=(float)(-R);out_status[i]=0;return;}
 double3 p=make_double3(minimum+(i/(n*n))*h,minimum+((i/n)%n)*h,minimum+(i%n)*h);
 double initial=protected_node[i]?1.7976931348623157e308:cap*cap;
 NearestResult r=nearest_capped_result(p,initial,tris,original,lows,highs,left,right,start,count);
 bool bad=r.bad;
 if(r.face>=0){double sd=signed_result(p,r,tris,fn,vn,en,area,bad);if(sd<0||fabs(fabs(sd)-roundoff)<=machine_guard)bad=true;}
 else if(protected_node[i])bad=true;
 // Match the baseline's signed float32 intermediate before the float64 min.
 double distance=(double)(float)(r.face>=0?sqrt(fmax(r.best,0.)):cap);
 out_level[i]=(float)(fmin(distance,fmax(reference[i],0.))-R);
 out_status[i]=bad?3:(r.face>=0?2:1);
}
