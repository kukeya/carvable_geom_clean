__device__ double3 add3(double3 a,double3 b){return make_double3(a.x+b.x,a.y+b.y,a.z+b.z);}
__device__ double3 sub3(double3 a,double3 b){return make_double3(a.x-b.x,a.y-b.y,a.z-b.z);}
__device__ double3 mul3(double3 a,double s){return make_double3(a.x*s,a.y*s,a.z*s);}
__device__ double dot3(double3 a,double3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ double3 cross3(double3 a,double3 b){return make_double3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
__device__ double3 load3(const double* a){return make_double3(a[0],a[1],a[2]);}
__device__ double3 segment_cp(double3 p,double3 a,double3 b){double3 d=sub3(b,a);double dd=dot3(d,d);double t=dd>0?dot3(sub3(p,a),d)/dd:0;t=fmin(1.,fmax(0.,t));return add3(a,mul3(d,t));}
__device__ double dist2(double3 a,double3 b){double3 d=sub3(a,b);return dot3(d,d);}
// Ericson region tests, with a segment fallback for zero/nearly-zero area.
__device__ double3 triangle_cp(double3 p,double3 a,double3 b,double3 c){
 double3 ab=sub3(b,a),ac=sub3(c,a),bc=sub3(c,b);double3 nn=cross3(ab,ac);double m=fmax(dot3(ab,ab),fmax(dot3(ac,ac),dot3(bc,bc)));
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
struct NearestResult {double best;int face,original;double3 closest;bool bad;};
__device__ NearestResult nearest_result(
 double3 p,const double* tris,const int* original,
 const double* lows,const double* highs,const int* left,const int* right,const int* start,const int* count){
 double best=1.7976931348623157e308;int face=-1,origbest=2147483647;double3 closest=make_double3(0,0,0);int stack[64],top=0;stack[top++]=0;bool bad=false;
 while(top){int n=stack[--top];if(box_dist2(p,lows+3*n,highs+3*n)>best)continue;
  if(count[n]>0){for(int t=start[n];t<start[n]+count[n];t++){const double* x=tris+9*t;double3 q=triangle_cp(p,load3(x),load3(x+3),load3(x+6));double dd=dist2(p,q);int oid=original[t];if(dd<best||(dd==best&&oid<origbest)){best=dd;face=t;origbest=oid;closest=q;}}}
  else {int a=left[n],b=right[n];double da=box_dist2(p,lows+3*a,highs+3*a),db=box_dist2(p,lows+3*b,highs+3*b);if(top>60){bad=true;break;}if(da<db){if(db<=best)stack[top++]=b;if(da<=best)stack[top++]=a;}else{if(da<=best)stack[top++]=a;if(db<=best)stack[top++]=b;}}
 }
 return {best,face,origbest,closest,bad};
}
__device__ double signed_result(double3 p,const NearestResult& result,const double* tris,const double* fn,const double* vn,const double* en,const double* area,bool& bad){
 double best=result.best;int face=result.face;double3 closest=result.closest;
 double signed_value=__longlong_as_double(0x7ff8000000000000ULL);
 if(face>=0){const double* x=tris+9*face;double3 a=load3(x),b=load3(x+3),c=load3(x+6);double3 normal=load3(fn+3*face);bool found=false;
  if(area[face]>1e-4){double3 v0=sub3(b,a),v1=sub3(c,a),v2=sub3(closest,a);double d00=dot3(v0,v0),d01=dot3(v0,v1),d11=dot3(v1,v1),d20=dot3(v2,v0),d21=dot3(v2,v1),den=d00*d11-d01*d01;double bar[3];bar[1]=(d11*d20-d01*d21)/den;bar[2]=(d00*d21-d01*d20)/den;bar[0]=1-bar[1]-bar[2];int zeros=0;for(int k=0;k<3;k++)zeros+=bar[k]<=1e-12;if(zeros>=2){for(int k=0;k<3;k++)if(bar[k]>1e-12){normal=load3(vn+9*face+3*k);break;}}else if(zeros==1){for(int k=0;k<3;k++)if(bar[k]<=1e-12){normal=load3(en+9*face+3*k);break;}}}
  else {double3 vert[3]={a,b,c};for(int k=0;k<3;k++)if(dist2(closest,vert[k])<1e-24){normal=load3(vn+9*face+3*k);found=true;break;}for(int k=0;k<3&&!found;k++){double3 q=segment_cp(closest,vert[(k+1)%3],vert[(k+2)%3]);if(dist2(q,closest)<1e-24){normal=load3(en+9*face+3*k);found=true;}}}
  double nn=dot3(normal,normal);if(!(nn>1e-300)||!isfinite(nn))bad=true;double side=dot3(sub3(p,closest),normal);if(fabs(side)<=1e-13*sqrt(fmax(nn,0.))*fmax(1.,sqrt(best))&&best>1e-20)bad=true;signed_value=(side>=0?1.:-1.)*sqrt(fmax(0.,best));
 }
 if(!isfinite(signed_value))bad=true;return signed_value;
}
extern "C" __global__ void nearest_signed(
 const double* points,int nq,const double* tris,const double* fn,const double* vn,const double* en,const double* area,const int* original,
 const double* lows,const double* highs,const int* left,const int* right,const int* start,const int* count,
 double* out_d2,double* out_sd,int* out_face,double* out_cp,unsigned char* out_bad){
 int qi=blockDim.x*blockIdx.x+threadIdx.x;if(qi>=nq)return;double3 p=load3(points+3*qi);
 NearestResult r=nearest_result(p,tris,original,lows,highs,left,right,start,count);bool bad=r.bad;
 double sd=signed_result(p,r,tris,fn,vn,en,area,bad);
 out_d2[qi]=r.best;out_sd[qi]=sd;out_face[qi]=r.face<0?-1:r.original;
 out_cp[3*qi]=r.closest.x;out_cp[3*qi+1]=r.closest.y;out_cp[3*qi+2]=r.closest.z;out_bad[qi]=bad?1:0;
}
extern "C" __global__ void nearest_distance_only(
 const double* points,int nq,const double* tris,const double* fn,const double* vn,const double* en,const double* area,const int* original,
 const double* lows,const double* highs,const int* left,const int* right,const int* start,const int* count,
 double* out_d2,unsigned char* out_bad){
 int qi=blockDim.x*blockIdx.x+threadIdx.x;if(qi>=nq)return;double3 p=load3(points+3*qi);
 NearestResult r=nearest_result(p,tris,original,lows,highs,left,right,start,count);bool bad=r.bad;
 // Preserve the complete query's CPU-distance fallback on undefined feature
 // normals. No signed value, nearest point, or face array leaves this kernel.
 signed_result(p,r,tris,fn,vn,en,area,bad);
 out_d2[qi]=r.best;out_bad[qi]=(bad||r.face<0||!isfinite(r.best))?1:0;
}
extern "C" __global__ void nearest_signed_only(
 const double* points,int nq,const double* tris,const double* fn,const double* vn,const double* en,const double* area,const int* original,
 const double* lows,const double* highs,const int* left,const int* right,const int* start,const int* count,
 double* out_sd,unsigned char* out_bad){
 int qi=blockDim.x*blockIdx.x+threadIdx.x;if(qi>=nq)return;double3 p=load3(points+3*qi);
 NearestResult r=nearest_result(p,tris,original,lows,highs,left,right,start,count);bool bad=r.bad;
 out_sd[qi]=signed_result(p,r,tris,fn,vn,en,area,bad);out_bad[qi]=bad?1:0;
}
