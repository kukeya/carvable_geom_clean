#include "collision/triangle.cuh"
#define NEAR_SLOTS 16

// Filter signs with a bound proportional to the absolute expansion terms.
// Exact-zero and ambiguous origin sides are resolved on the host, where the
// binary64 input coordinates can be evaluated as dyadic integers.
__device__ double abs_triple(V a,V b,V c){
 return fabs(a.x)*(fabs(b.y*c.z)+fabs(b.z*c.y))
       +fabs(a.y)*(fabs(b.z*c.x)+fabs(b.x*c.z))
       +fabs(a.z)*(fabs(b.x*c.y)+fabs(b.y*c.x));
}
__device__ bool strictly_positive(double value,double permanent){
 return value>32.*2.2204460492503131e-16*permanent && isfinite(value) && isfinite(permanent);
}
__device__ bool strictly_outward(V u,V ab,V ac){
 const double error=32.*2.2204460492503131e-16;
 const double outward_threshold=1e-9;
 V normal=cross(ab,ac);
 // Compare a lower bound on the dot product to upper bounds on the
 // two vector lengths. This certifies the normalized cosine even when
 // the computed normal comes from nearly cancelling cross products.
 double normal_permanent=abs_triple(v(1.,1.,1.),ab,ac);
 double norm=hypot(hypot(normal.x,normal.y),normal.z);
 double normal_upper=(norm+error*normal_permanent)*(1.+error);
 double axis_upper=hypot(hypot(u.x,u.y),u.z)*(1.+error);
 double lower=dot(u,normal)-error*abs_triple(u,ab,ac);
 double upper=outward_threshold*normal_upper*axis_upper*(1.+error);
 return norm>0. && isfinite(upper) && isfinite(lower) && lower>upper;
}
__device__ bool near_aabb(V q,V a,V b,V c,double r){
 return (q.x>=fmin(a.x,fmin(b.x,c.x))-r && q.x<=fmax(a.x,fmax(b.x,c.x))+r &&
         q.y>=fmin(a.y,fmin(b.y,c.y))-r && q.y<=fmax(a.y,fmax(b.y,c.y))+r &&
         q.z>=fmin(a.z,fmin(b.z,c.z))-r && q.z<=fmax(a.z,fmax(b.z,c.z))+r);
}
extern "C" __global__ void erosion_shaft_ray_clear(
 const double* tris,const double* lows,const double* highs,
 const int* left,const int* right,const int* begin,const int* count,
 const int* face_ids,const double* centres,const double* axes,
 int n,double far_radius,double far_start,double guard,int* candidates){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n)return;
 int* output=candidates+i*(NEAR_SLOTS+1);
 output[0]=-1;
 V q=load(centres+3*i),u=load(axes+3*i);u=mul(u,1./len(u));
 // AABB proximity is an overinclusive test for triangle distance <= 1e-6
 // mm. Round outward at its boundary so none of these faces can be skipped.
 double ray_radius=16.*guard, near_radius=1e-6+64.*guard;
 int stack[64], top=0, uncertain=0; stack[top++]=0;
 while(top){
  int j=stack[--top];
  V lo=load(lows+3*j),hi=load(highs+3*j);
  V half=mul(sub(hi,lo),.5), relative=sub(mul(add(lo,hi),.5),q);
  double value=fmin(field(relative,u,0.,ray_radius),len(relative)-sqrt(3.)*near_radius);
  if(far_radius>0.)value=fmin(value,field(relative,u,far_start,far_radius));
  if(value>len(half)+guard)continue;
  if(count[j]){
   for(int t=begin[j];t<begin[j]+count[j];t++){
    const double* tri=tris+9*t;
    V a=load(tri),b=load(tri+3),c=load(tri+6),p; double dep;
    if(far_radius>0. && triangle_part(tri,q,u,far_start,far_radius,guard,&p,&dep)!=0)return;
    if(near_aabb(q,a,b,c,near_radius)){
     // Every potentially incident face must be strictly outgoing. Moreover,
     // q must be on the non-interior side of its supporting plane; merely
     // being very close to the face does not permit skipping its crossing.
     V ab=sub(b,a),ac=sub(c,a);
     if(!strictly_outward(u,ab,ac))return;
     V aq=sub(a,q),bq=sub(b,q),cq=sub(c,q);
     double side=-dot(aq,cross(bq,cq)), permanent=abs_triple(aq,bq,cq);
     if(strictly_positive(-side,permanent))return;
     if(!strictly_positive(side,permanent)){
      if(uncertain==NEAR_SLOTS)return;
      output[++uncertain]=face_ids[t];
     }
    }else if(triangle_part(tri,q,u,0.,ray_radius,guard,&p,&dep)!=0){
     // Test the closed neighbourhood of the ray. An edge hit, vertex hit,
     // or roundoff-band strike prevents a positive clearance certificate.
     return;
    }
   }
  }else{
   if(top>60)return;
   stack[top++]=right[j];stack[top++]=left[j];
  }
 }
 output[0]=uncertain;
}
