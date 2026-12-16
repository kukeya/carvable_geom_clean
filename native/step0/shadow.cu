#include "collision/triangle.cuh"

extern "C" __global__ void erosion_shadow_clear(
 const double* tris, const double* lows, const double* highs,
 const int* left, const int* right, const int* begin, const int* count,
 const double* centres, const double* axes, const double* shaft_starts,
 const int n, const double length, const double holder, const double far_radius, const double far_start,
 const double guard, unsigned char* output) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n)return;
 V q=load(centres+3*i),d=load(axes+3*i);d=mul(d,1./len(d));
 double start=shaft_starts[i];
 double shaft=guard*16.;
 int stack[64],top=0;stack[top++]=0;
 output[i]=0;
 while(top){
  int j=stack[--top];
  V lo=load(lows+3*j),hi=load(highs+3*j);
  V half=mul(sub(hi,lo),.5), relative=sub(mul(add(lo,hi),.5),q);
  double reach=len(half)+guard;
  double value=fmin(field(relative,d,start,shaft),field(relative,d,length,holder));
  if(far_radius>0.)value=fmin(value,field(relative,d,far_start,far_radius));
  if(value>reach)continue;
  if(count[j]){
   for(int t=begin[j];t<begin[j]+count[j];t++){
    V witness; double depth;
    if(triangle_part(tris+9*t,q,d,start,shaft,guard,&witness,&depth)!=0)return;
    if(triangle_part(tris+9*t,q,d,length,holder,guard,&witness,&depth)!=0)return;
    if(far_radius>0. && triangle_part(tris+9*t,q,d,far_start,far_radius,guard,&witness,&depth)!=0)return;
   }
  }else{
   if(top>60)return;
   stack[top++]=right[j];stack[top++]=left[j];
  }
 }
 output[i]=1;
}
