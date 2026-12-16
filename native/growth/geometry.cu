#include "collision/seed_cache.cu"
// Same nearest-triangle routines as production; only value/gradient stay on GPU.
#define SCENE(P) const double* P##tris,const double* P##fn,const double* P##vn,const double* P##en,const double* P##area,const int* P##original,const double* P##lo,const double* P##hi,const int* P##left,const int* P##right,const int* P##start,const int* P##count
__device__ double aadd(double a,double b){return __dadd_rn(a,b);}
__device__ double asub(double a,double b){return __dsub_rn(a,b);}
__device__ double amul(double a,double b){return __dmul_rn(a,b);}
__device__ double adiv(double a,double b){return __ddiv_rn(a,b);}
__device__ double q1_grad(const float* phi,double3 p,double h,double* grad){
 double t[3],v[3]={p.x,p.y,p.z};int lo[3];
 for(int k=0;k<3;k++){double x=adiv(asub(v[k],-1.),h);x=fmin(255.,fmax(0.,x));lo[k]=min(254,(int)floor(x));t[k]=asub(x,lo[k]);grad[k]=0.;}
 double value=0.;
 for(int x=0;x<2;x++)for(int y=0;y<2;y++)for(int z=0;z<2;z++){
  int bits[3]={x,y,z};double w[3]={x?t[0]:asub(1.,t[0]),y?t[1]:asub(1.,t[1]),z?t[2]:asub(1.,t[2])};double raw=phi[((lo[0]+x)*256+lo[1]+y)*256+lo[2]+z];
  value=aadd(value,amul(raw,amul(amul(amul(1.,w[0]),w[1]),w[2])));
  for(int k=0;k<3;k++){int u=k==0?1:0,v=k==2?1:2;double product=amul(amul(1.,w[u]),w[v]);double term=adiv(amul(amul(raw,bits[k]?1.:-1.),product),h);grad[k]=aadd(grad[k],term);}
 }
 return value;
}
__device__ int cache_sign(const double* values,double3 p,double h,double guard){
 double v[3]={p.x,p.y,p.z},f[3],error=0.;int lo[3];for(int k=0;k<3;k++){if(v[k]<-1.||v[k]>1.)return 0;double x=(v[k]+1.)/h;lo[k]=min(254,(int)floor(x));f[k]=x-lo[k];error+=f[k]*(1-f[k]);}
 double mean=0.;for(int x=0;x<2;x++)for(int y=0;y<2;y++)for(int z=0;z<2;z++){double weight=(x?f[0]:1-f[0])*(y?f[1]:1-f[1])*(z?f[2]:1-f[2]);mean+=values[((lo[0]+x)*256+lo[1]+y)*256+lo[2]+z]*weight;}
 double bound=h*sqrt(fmax(0.,error))+guard;return mean+bound<0?-1:mean-bound>0?1:0;
}
extern "C" __global__ void geometry_values(const double* points,int n,const int* seed,SCENE(s),const double* values,const float* delta,int raw,double radius,double floor_z,int has_floor,double h,double guard,double* output,double* gradient,int* hints,unsigned char* fallback){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;double3 p=load3(points+3*i);NearestResult r=nearest_result_seeded(p,stris,soriginal,slo,shi,sleft,sright,sstart,scount,seed[i]);bool bad=r.bad;signed_result(p,r,stris,sfn,svn,sen,sarea,bad);int sign=cache_sign(values,p,h,guard);bad|=r.face<0||!isfinite(r.best);fallback[i]=bad?1:sign?0:2;hints[i]=bad?-1:r.face;
 double d=sqrt(fmax(r.best,0.));if(!sign)sign=1;double signed_d=amul(sign,d),value=aadd(signed_d,radius);double pv[3]={p.x,p.y,p.z},closest[3]={r.closest.x,r.closest.y,r.closest.z},g[3]={0,0,0};
 if(d>1e-15)for(int k=0;k<3;k++)g[k]=adiv(amul(sign,asub(pv[k],closest[k])),d);
 double floor_value=asub(floor_z,p.z);if(has_floor&&floor_value>value){g[0]=0.;g[1]=0.;g[2]=-1.;}if(has_floor)value=fmax(value,floor_value);
 if(raw){
  if(p.x<-1||p.x>1||p.y<-1||p.y>1||p.z<-1||p.z>1){fallback[i]=4;}
  double dg[3];double v=q1_grad(delta,p,h,dg);value=aadd(value,v);for(int k=0;k<3;k++)g[k]=aadd(g[k],dg[k]);
 }
 output[i]=value;for(int k=0;k<3;k++)gradient[3*i+k]=g[k];
}
extern "C" __global__ void interpolate_memory(const double* coordinates,int n,const float* load,const float* bad,const float* known,float* a,float* b,float* c){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;const double* p=coordinates+3*i;double f[3];int lo[3];
 for(int k=0;k<3;k++){if(!isfinite(p[k])||p[k]<0.||p[k]>255.){a[i]=b[i]=c[i]=0;return;}lo[k]=min(254,(int)floor(p[k]));f[k]=asub(p[k],lo[k]);}
 double va=0,vb=0,vc=0;for(int x=0;x<2;x++)for(int y=0;y<2;y++)for(int z=0;z<2;z++){
  double w=amul(amul(amul(1.,x?f[0]:asub(1.,f[0])),y?f[1]:asub(1.,f[1])),z?f[2]:asub(1.,f[2]));int j=((lo[0]+x)*256+lo[1]+y)*256+lo[2]+z;
  va=aadd(va,amul(w,load[j]));vb=aadd(vb,amul(w,bad[j]));vc=aadd(vc,amul(w,known[j]));
 }a[i]=__double2float_rn(va);b[i]=__double2float_rn(vb);c[i]=__double2float_rn(vc);
}
