#include "collision/triangle.cuh"
#define INCIDENT_SLOTS 64

__device__ bool near_box(V q,V lo,V hi,double pad){
 return q.x>=lo.x-pad && q.x<=hi.x+pad && q.y>=lo.y-pad && q.y<=hi.y+pad
        && q.z>=lo.z-pad && q.z<=hi.z+pad;
}
extern "C" __global__ void shaft_local_faces(
 const double* tris,const double* lows,const double* highs,
 const int* left,const int* right,const int* begin,const int* count,
 const int* face_ids,const double* centres,int n,double pad,int* candidates){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n)return;
 int* out=candidates+i*(INCIDENT_SLOTS+1);out[0]=-1;
 V q=load(centres+3*i);int stack[64],top=0,hits=0;stack[top++]=0;
 while(top){
  int j=stack[--top];
  if(!near_box(q,load(lows+3*j),load(highs+3*j),pad))continue;
  if(count[j]){
   for(int t=begin[j];t<begin[j]+count[j];t++){
    V a=load(tris+9*t),b=load(tris+9*t+3),c=load(tris+9*t+6);
    V lo=v(fmin(a.x,fmin(b.x,c.x)),fmin(a.y,fmin(b.y,c.y)),fmin(a.z,fmin(b.z,c.z)));
    V hi=v(fmax(a.x,fmax(b.x,c.x)),fmax(a.y,fmax(b.y,c.y)),fmax(a.z,fmax(b.z,c.z)));
    if(!near_box(q,lo,hi,pad))continue;
    if(hits==INCIDENT_SLOTS)return;
    out[++hits]=face_ids[t];
   }
  }else{
   if(top>60)return;
   stack[top++]=right[j];stack[top++]=left[j];
  }
 }
 out[0]=hits;
}
extern "C" __global__ void stepped_shaft_tail_clear(
 const double* tris,const double* lows,const double* highs,
 const int* left,const int* right,const int* begin,const int* count,
 const double* centres,const double* axes,const double* steps,
 int n,double far_radius,double far_start,double guard,unsigned char* output){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n)return;
 output[i]=0;
 V q=load(centres+3*i),u=load(axes+3*i);u=mul(u,1./len(u));
 // Tube padding covers rounding in q+delta*u and normalizing u, including
 // the axial start cap. Any grazing/uncertain contact rejects the proof.
 double pad=16.*guard, far_height=far_start-steps[i]-pad;
 int stack[64],top=0;stack[top++]=0;
 while(top){
  int j=stack[--top];
  V lo=load(lows+3*j),hi=load(highs+3*j),c=mul(add(lo,hi),.5);
  double value=field(sub(c,q),u,-pad,pad);
  if(far_radius>0.)value=fmin(value,field(sub(c,q),u,far_height,far_radius+pad));
  if(value>len(mul(sub(hi,lo),.5))+guard)continue;
  if(count[j]){
   for(int t=begin[j];t<begin[j]+count[j];t++){
    V p;double depth;const double* tri=tris+9*t;
    if(triangle_part(tri,q,u,-pad,pad,guard,&p,&depth)!=0)return;
    if(far_radius>0. && triangle_part(tri,q,u,far_height,far_radius+pad,guard,&p,&depth)!=0)return;
   }
  }else{
   if(top>60)return;
   stack[top++]=right[j];stack[top++]=left[j];
  }
 }
 output[i]=1;
}
