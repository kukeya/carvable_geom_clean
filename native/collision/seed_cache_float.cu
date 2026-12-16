#include "gpu_geometry.cu"


__device__ double box_dist2_conservative(float3 pl,float3 ph,const float* lo,const float* hi){
 float low[3]={pl.x,pl.y,pl.z},high[3]={ph.x,ph.y,ph.z};float sum=0;
 for(int k=0;k<3;k++){float d=fmaxf(0.f,fmaxf(__fsub_rd(lo[k],high[k]),__fsub_rd(low[k],hi[k])));sum=__fadd_rd(sum,__fmul_rd(d,d));}
 return (double)sum;
}
__device__ NearestResult nearest_result_seeded(
 double3 p,const double* tris,const int* original,
 const float* lows,const float* highs,const int* left,const int* right,const int* start,const int* count,int seed){
 float3 pl=make_float3(__double2float_rd(p.x),__double2float_rd(p.y),__double2float_rd(p.z));float3 ph=make_float3(__double2float_ru(p.x),__double2float_ru(p.y),__double2float_ru(p.z));double best=1.7976931348623157e308;int face=-1,origbest=2147483647;double3 closest=make_double3(0,0,0);int stack[64],top=0;stack[top++]=0;bool bad=false;
 if(seed>=0){const double* t=tris+9*seed;closest=triangle_cp(p,load3(t),load3(t+3),load3(t+6));best=dist2(p,closest);face=seed;origbest=original[seed];}
 while(top){int n=stack[--top];if(box_dist2_conservative(pl,ph,lows+3*n,highs+3*n)>best)continue;
  if(count[n]>0){for(int t=start[n];t<start[n]+count[n];t++){const double* x=tris+9*t;double3 q=triangle_cp(p,load3(x),load3(x+3),load3(x+6));double dd=dist2(p,q);int oid=original[t];if(dd<best||(dd==best&&oid<origbest)){best=dd;face=t;origbest=oid;closest=q;}}}
  else {int a=left[n],b=right[n];double da=box_dist2_conservative(pl,ph,lows+3*a,highs+3*a),db=box_dist2_conservative(pl,ph,lows+3*b,highs+3*b);if(top>60){bad=true;break;}if(da<db){if(db<=best)stack[top++]=b;if(da<=best)stack[top++]=a;}else{if(da<=best)stack[top++]=a;if(db<=best)stack[top++]=b;}}
 }
 return {best,face,origbest,closest,bad};
}

__device__ double3 grid_point(int x,int y,int z,double h){return make_double3(__dadd_rn(-1.,__dmul_rn(x,h)),__dadd_rn(-1.,__dmul_rn(y,h)),__dadd_rn(-1.,__dmul_rn(z,h)));}
extern "C" __global__ void seed_face_grid(const int* axis,int ns,double h,
 const double* tris,const double* fn,const double* vn,const double* en,const double* area,const int* original,
 const double* lows,const double* highs,const int* left,const int* right,const int* start,const int* count,
 int* face,double* distance,unsigned char* badout){
 int id=blockDim.x*blockIdx.x+threadIdx.x;if(id>=ns*ns*ns)return;
 double3 p=grid_point(axis[id/(ns*ns)],axis[(id/ns)%ns],axis[id%ns],h);
 NearestResult r=nearest_result(p,tris,original,lows,highs,left,right,start,count);bool bad=r.bad;
 signed_result(p,r,tris,fn,vn,en,area,bad);face[id]=r.face;distance[id]=sqrt(fmax(r.best,0.));badout[id]=bad||r.face<0||!isfinite(r.best);
}
extern "C" __global__ void distance_grid_seeded(double h,const int* axis,const int* near,int ns,const int* seedfaces,int use_seed,
 const double* tris,const double* fn,const double* vn,const double* en,const double* area,const int* original,
 const float* lows,const float* highs,const int* left,const int* right,const int* start,const int* count,
 double* distance,unsigned char* badout){
 int id=blockDim.x*blockIdx.x+threadIdx.x;if(id>=16777216)return;
 int x=id/65536,y=(id/256)%256,z=id%256;
 double3 p=grid_point(x,y,z,h);int seed=use_seed?seedfaces[(near[x]*ns+near[y])*ns+near[z]]:-1;
 NearestResult r=nearest_result_seeded(p,tris,original,lows,highs,left,right,start,count,seed);bool bad=r.bad;
 signed_result(p,r,tris,fn,vn,en,area,bad);distance[id]=sqrt(fmax(r.best,0.));badout[id]=bad||r.face<0||!isfinite(r.best);
}
extern "C" __global__ void init_sign_grid(double h,double guard,const int* axis,const int* near,int ns,const double* signed_seed,signed char* labels){
 int id=blockDim.x*blockIdx.x+threadIdx.x;if(id>=16777216)return;
 int x=id/65536,y=(id/256)%256,z=id%256;int nx=near[x],ny=near[y],nz=near[z];
 double dx=(x-axis[nx])*h,dy=(y-axis[ny])*h,dz=(z-axis[nz])*h;
 double d=sqrt(dx*dx+dy*dy+dz*dz),s=signed_seed[(nx*ns+ny)*ns+nz];
 labels[id]=(fabs(s)>d+2*guard)?(s<0?-1:1):0;
}
extern "C" __global__ void propagate_sign_grid(double h,double guard,const double* distance,const signed char* labels,signed char* out){
 int id=blockDim.x*blockIdx.x+threadIdx.x;if(id>=16777216)return;
 signed char l=labels[id];if(l){out[id]=l;return;}
 int x=id/65536,y=(id/256)%256,z=id%256;
 int nb[6]={x? id-65536:-1,x<255?id+65536:-1,y?id-256:-1,y<255?id+256:-1,z?id-1:-1,z<255?id+1:-1};
 double d=distance[id];
 // A boundary point must retain production winding's signed-zero convention.
 if(d<=2*guard){out[id]=0;return;}
 for(int k=0;k<6;k++){int j=nb[k];if(j>=0&&labels[j]&&d+distance[j]>h+2*guard){l=labels[j];break;}}
 out[id]=l;
}
