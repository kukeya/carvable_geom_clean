// Float64 full-domain implicit ray certificate. No mesh hit proxy is used.
// Closest-point primitives match the immutable GPUScene triangle distance.
__device__ double3 add3(double3 a,double3 b){return make_double3(a.x+b.x,a.y+b.y,a.z+b.z);}
__device__ double3 sub3(double3 a,double3 b){return make_double3(a.x-b.x,a.y-b.y,a.z-b.z);}
__device__ double3 mul3(double3 a,double s){return make_double3(a.x*s,a.y*s,a.z*s);}
__device__ double dot3(double3 a,double3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ double3 cross3(double3 a,double3 b){return make_double3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
__device__ double3 load3(const double* a){return make_double3(a[0],a[1],a[2]);}
__device__ double dist2(double3 a,double3 b){double3 d=sub3(a,b);return dot3(d,d);}
__device__ double3 segment_cp(double3 p,double3 a,double3 b){double3 d=sub3(b,a);double dd=dot3(d,d);double t=dd>0?dot3(sub3(p,a),d)/dd:0;t=fmin(1.,fmax(0.,t));return add3(a,mul3(d,t));}
__device__ double3 triangle_cp(double3 p,double3 a,double3 b,double3 c){
 double3 ab=sub3(b,a),ac=sub3(c,a),bc=sub3(c,b),nn=cross3(ab,ac);double m=fmax(dot3(ab,ab),fmax(dot3(ac,ac),dot3(bc,bc)));
 if(dot3(nn,nn)<=1e-28*m*m){double3 x=segment_cp(p,a,b),y=segment_cp(p,b,c),z=segment_cp(p,c,a);double xx=dist2(p,x),yy=dist2(p,y),zz=dist2(p,z);return xx<=yy&&xx<=zz?x:yy<=zz?y:z;}
 double3 ap=sub3(p,a);double d1=dot3(ab,ap),d2=dot3(ac,ap);if(d1<=0&&d2<=0)return a;
 double3 bp=sub3(p,b);double d3=dot3(ab,bp),d4=dot3(ac,bp);if(d3>=0&&d4<=d3)return b;
 double vc=d1*d4-d3*d2;if(vc<=0&&d1>=0&&d3<=0)return add3(a,mul3(ab,d1/(d1-d3)));
 double3 cp=sub3(p,c);double d5=dot3(ab,cp),d6=dot3(ac,cp);if(d6>=0&&d5<=d6)return c;
 double vb=d5*d2-d1*d6;if(vb<=0&&d2>=0&&d6<=0)return add3(a,mul3(ac,d2/(d2-d6)));
 double va=d3*d6-d5*d4;if(va<=0&&(d4-d3)>=0&&(d5-d6)>=0)return add3(b,mul3(bc,(d4-d3)/((d4-d3)+(d5-d6))));
 double den=va+vb+vc;return add3(a,add3(mul3(ab,vb/den),mul3(ac,vc/den)));
}
__device__ double box_dist2(double3 p,const double* lo,const double* hi){double d=0,v[3]={p.x,p.y,p.z};for(int k=0;k<3;k++){double x=fmax(fmax(lo[k]-v[k],0.),v[k]-hi[k]);d+=x*x;}return d;}
__device__ bool nearest(double3 p,const double* tris,const double* lows,const double* highs,const int* left,const int* right,const int* start,const int* count,double* result,int* face){
 double best=1.7976931348623157e308;int which=-1,stack[64],top=0;stack[top++]=0;
 while(top){int n=stack[--top];if(box_dist2(p,lows+3*n,highs+3*n)>best)continue;
  if(count[n]>0){for(int t=start[n];t<start[n]+count[n];t++){const double* x=tris+9*t;double3 q=triangle_cp(p,load3(x),load3(x+3),load3(x+6));double dd=dist2(p,q);if(dd<best){best=dd;which=t;}}}
  else{int a=left[n],b=right[n];double da=box_dist2(p,lows+3*a,highs+3*a),db=box_dist2(p,lows+3*b,highs+3*b);if(top>60)return false;if(da<db){if(db<=best)stack[top++]=b;if(da<=best)stack[top++]=a;}else{if(da<=best)stack[top++]=a;if(db<=best)stack[top++]=b;}}
 }
 *result=sqrt(fmax(0.,best));*face=which;return which>=0&&isfinite(*result);
}
__device__ bool cache_bounds(double3 p,const double* cache,double guard,double* lower,double* upper){
 double coord[3]={p.x,p.y,p.z},fraction[3];int cell[3];double variance=0.;const double h=2./255.;
 for(int k=0;k<3;k++){if(coord[k]<-1.||coord[k]>1.)return false;double x=(coord[k]+1.)/h;cell[k]=min(254,max(0,int(floor(x))));fraction[k]=fmin(1.,fmax(0.,x-cell[k]));variance+=fraction[k]*(1.-fraction[k]);}
 double mean=0.,cone_lower=-1.7976931348623157e308,cone_upper=1.7976931348623157e308;
 for(int a=0;a<2;a++)for(int b=0;b<2;b++)for(int c=0;c<2;c++){long id=((long(cell[0]+a)*256)+(cell[1]+b))*256+(cell[2]+c);double v=cache[id];if(!isfinite(v))return false;mean+=v*(a?fraction[0]:1.-fraction[0])*(b?fraction[1]:1.-fraction[1])*(c?fraction[2]:1.-fraction[2]);
 #if CORNER_CONES
  double x=fraction[0]-a,y=fraction[1]-b,z=fraction[2]-c;double distance=h*sqrt(x*x+y*y+z*z);cone_lower=fmax(cone_lower,v-distance-guard);cone_upper=fmin(cone_upper,v+distance+guard);
 #endif
 }
 double error=h*sqrt(fmax(0.,variance))+guard;*lower=fmax(mean-error,cone_lower);*upper=fmin(mean+error,cone_upper);return true;
}
extern "C" __global__ void nodal_bounds(const double* points,int n,const double* cache,double guard,double* lower,double* upper){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;double lo,hi;if(cache_bounds(load3(points+3*i),cache,guard,&lo,&hi)){lower[i]=lo;upper[i]=hi;}else{lower[i]=-1.7976931348623157e308;upper[i]=1.7976931348623157e308;}}
__device__ double triangle_distance(double3 p,const double* tri){return sqrt(dist2(p,triangle_cp(p,load3(tri),load3(tri+3),load3(tri+6))));}
__device__ bool bad_ahead(double3 o,double3 d,double t,double b,double speed,
 const double* cache,double cache_guard,const double* tris,const double* lows,const double* highs,
 const int* left,const int* right,const int* start,const int* count,
 double re,double eps,double guard,double floor_z,int use_floor,int* queries,double3* witness,double* depth){
 // These speculative points can only discover a penetration witness. They
 // NEVER advance the certified-clear prefix or establish clearance.
 double remaining=b-t;double offsets[3]={fmin(.25*(2./255.)/speed,.5*remaining),.5*remaining,.9*remaining};
 for(int j=0;j<3;j++){if(!(offsets[j]>1e-13))continue;double3 p=add3(o,mul3(d,t+offsets[j]));double cl,cu;if(!cache_bounds(p,cache,cache_guard,&cl,&cu))continue;
  double flo=use_floor?floor_z-p.z:-1.7976931348623157e308;
  double upper=fmax(cu+re,flo);if(upper+eps < -guard){*witness=p;*depth=-upper-guard;return true;}
  if(!(cu<0.||cl>0.))continue;double distance;int face;if(!nearest(p,tris,lows,highs,left,right,start,count,&distance,&face))continue;(*queries)++;
  double phi=fmax(cu<0.?re-distance:re+distance,flo);if(phi+eps < -guard){*witness=p;*depth=-phi-guard;return true;}
 }
 return false;
}

extern "C" __global__ void implicit_rays(
 const double* origins,const double* directions,int n,int templated,
 const double* centres,const int* choices,const double* offsets,const double* axes,
 const double* cache,double cache_guard,const double* tris,const double* lows,const double* highs,
 const int* left,const int* right,const int* start,const int* count,
 const double* bbox,double re,double eps,double guard,double floor_z,int use_floor,
 int max_steps,int leap_iterations,int grouped,double input_tmin,double input_tmax,
 unsigned char* status,int* group_flags,int* step_count,int* bvh_count,int* leap_count,
 double* witness,double* penetration){
 int id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=n)return;int group=templated?id/303:id;double3 o,d;
 if(templated){int sample=id%303,choice=choices[group];const double* off=offsets+(choice*303+sample)*3;const double* cc=centres+3*group;const double* dd=axes+3*choice;
  // Explicit float64 centre and tool-template addition; no R2 placement helper.
  o=make_double3(double(cc[0]+off[0]),double(cc[1]+off[1]),double(cc[2]+off[2]));d=make_double3(dd[0],dd[1],dd[2]);
 }else{o=load3(origins+3*id);d=load3(directions+3*id);}
 int state=2,steps=0,bvhs=0,leaps=0;double speed=sqrt(dot3(d,d)),a=fmax(0.,input_tmin),b=input_tmax;double oo[3]={o.x,o.y,o.z},dd[3]={d.x,d.y,d.z};bool hit=speed>0;
 for(int k=0;k<3;k++){if(dd[k]==0.){if(oo[k]<bbox[k]||oo[k]>bbox[k+3])hit=false;}else{double x=(bbox[k]-oo[k])/dd[k],y=(bbox[k+3]-oo[k])/dd[k];a=fmax(a,fmin(x,y));b=fmin(b,fmax(x,y));}}
 if(!hit||b<a){state=0;goto done;}
 {double t=a;bool finished=false;
 for(int iteration=0;iteration<max_steps;iteration++){
  if(grouped&&(atomicAdd(group_flags+group,0)&1)){state=3;break;}
  steps++;double3 p=add3(o,mul3(d,t));double flo=use_floor?floor_z-p.z:-1.7976931348623157e308;
  // A floor halfspace certifies every point up to its analytically known exit.
  if(use_floor&&flo+eps>guard){double to=b;if(d.z>0.)to=fmin(b,(floor_z+eps-guard-o.z)/d.z);if(to>=b){state=0;finished=true;break;}if(to>t+guard/speed){t=to;leaps++;continue;}}
  double cl,cu;if(!cache_bounds(p,cache,cache_guard,&cl,&cu)){state=2;break;}
  double fl=fmax(cl+re,flo)+eps,fu=fmax(cu+re,flo)+eps;
  if(fu < -guard){state=1;witness[3*id]=p.x;witness[3*id+1]=p.y;witness[3*id+2]=p.z;penetration[id]=eps-fu-guard;break;}
  // Far from the implicit boundary the nodal enclosure alone supplies a step.
  if(fl>2./255.){double step=(fl-guard)/speed;if(step>=b-t){state=0;finished=true;break;}t+=step;continue;}
  double distance;int face;if(!nearest(p,tris,lows,highs,left,right,start,count,&distance,&face)){state=2;break;}bvhs++;
  double phi;if(cu<0.)phi=re-distance;else if(cl>0.)phi=re+distance;else{state=2;break;}
  phi=fmax(phi,flo);double F=phi+eps;
  if(F < -guard){state=1;witness[3*id]=p.x;witness[3*id+1]=p.y;witness[3*id+2]=p.z;penetration[id]=-phi-guard;break;}
  // Distance to a convex TRIANGLE is convex on a line. Endpoint bounds imply
  // dist_D <= dist_T <= re+eps-guard for the ENTIRE intervening segment,
  // without any inside-D assumption or repeated BVH traversal.
  double tube=re+eps-guard;const double* tri=tris+9*face;
  if(distance<=tube&&leap_iterations>0){double endpoint=triangle_distance(add3(o,mul3(d,b)),tri);
   if(endpoint<=tube){state=0;leaps++;finished=true;break;}
   double lo=t,hi=b;for(int j=0;j<leap_iterations;j++){double mid=.5*(lo+hi);double value=triangle_distance(add3(o,mul3(d,mid)),tri);if(value<=tube)lo=mid;else hi=mid;}
   if(lo>t+fmax(guard/speed,1e-13)){t=lo;leaps++;continue;}
  }
  double step=(F-guard)/speed;
  if(!(F>guard)||!(step>1e-11)){
   double3 wp;double depth;
   if(bad_ahead(o,d,t,b,speed,cache,cache_guard,tris,lows,highs,left,right,start,count,re,eps,guard,floor_z,use_floor,&bvhs,&wp,&depth)){
    state=1;witness[3*id]=wp.x;witness[3*id+1]=wp.y;witness[3*id+2]=wp.z;penetration[id]=depth;
   }else state=2;
   break;
  }
  if(step>=b-t){state=0;finished=true;break;}t+=step;
 }
 if(!finished&&state==0)state=2;
 }
 done:status[id]=state;step_count[id]=steps;bvh_count[id]=bvhs;leap_count[id]=leaps;if(grouped){if(state==1)atomicOr(group_flags+group,1);else if(state==2)atomicOr(group_flags+group,2);}
}

// Compact host transport only. Ray certification and grouped early exit above
// are unchanged. One block summarizes one complete 303-ray tool placement.
extern "C" __global__ void summarize_rays(
 const unsigned char* status,const int* steps,const int* bvhs,const int* leaps,
 int groups,unsigned long long* totals){
 int group=blockIdx.x;if(group>=groups)return;
 __shared__ unsigned long long partial[128][8];
 int tid=threadIdx.x;unsigned long long local[8]={0,0,0,0,0,0,0,0};
 for(int j=tid;j<303;j+=blockDim.x){int id=group*303+j;int state=status[id];
  local[state]++;local[4]+=steps[id];local[5]+=bvhs[id];local[6]+=leaps[id];
  local[7]=max(local[7],(unsigned long long)steps[id]);
 }
 for(int k=0;k<8;k++)partial[tid][k]=local[k];__syncthreads();
 for(int stride=blockDim.x/2;stride;stride/=2){
  if(tid<stride){for(int k=0;k<7;k++)partial[tid][k]+=partial[tid+stride][k];
   partial[tid][7]=max(partial[tid][7],partial[tid+stride][7]);}
  __syncthreads();
 }
 if(tid==0){for(int k=0;k<7;k++)atomicAdd(totals+k,partial[0][k]);atomicMax(totals+7,partial[0][7]);}
}
