// Directed-rounding intervals enclose the exact predicates on float64 inputs.
// Count oriented crossings, not parity: nested same-orientation components
// retain winding>0.5 semantics. Edge/vertex/plane ambiguities return unknown.
struct I {double lo,hi;};
__device__ I val(double x){return {x,x};}
__device__ I add(I a,I b){return {__dadd_rd(a.lo,b.lo),__dadd_ru(a.hi,b.hi)};}
__device__ I sub(I a,I b){return {__dsub_rd(a.lo,b.hi),__dsub_ru(a.hi,b.lo)};}
__device__ I neg(I a){return {-a.hi,-a.lo};}
__device__ I mul(I a,I b){
 double l=fmin(fmin(__dmul_rd(a.lo,b.lo),__dmul_rd(a.lo,b.hi)),fmin(__dmul_rd(a.hi,b.lo),__dmul_rd(a.hi,b.hi)));
 double h=fmax(fmax(__dmul_ru(a.lo,b.lo),__dmul_ru(a.lo,b.hi)),fmax(__dmul_ru(a.hi,b.lo),__dmul_ru(a.hi,b.hi)));return {l,h};
}
struct V {I x,y,z;};
__device__ V vec(const double* p){return {val(p[0]),val(p[1]),val(p[2])};}
__device__ V minusv(V a,V b){return {sub(a.x,b.x),sub(a.y,b.y),sub(a.z,b.z)};}
__device__ V crossv(V a,V b){return {sub(mul(a.y,b.z),mul(a.z,b.y)),sub(mul(a.z,b.x),mul(a.x,b.z)),sub(mul(a.x,b.y),mul(a.y,b.x))};}
__device__ I dotv(V a,V b){return add(add(mul(a.x,b.x),mul(a.y,b.y)),mul(a.z,b.z));}
__device__ bool box_hit(const double* p,const double* d,const double* lo,const double* hi){
 double near=0.,far=1.7976931348623157e308;
 for(int k=0;k<3;k++){
  double l,h;
  if(d[k]>0){l=__ddiv_rd(__dsub_rd(lo[k],p[k]),d[k]);h=__ddiv_ru(__dsub_ru(hi[k],p[k]),d[k]);}
  else {l=__ddiv_rd(__dsub_ru(hi[k],p[k]),d[k]);h=__ddiv_ru(__dsub_rd(lo[k],p[k]),d[k]);}
  near=fmax(near,l);far=fmin(far,h);if(far<near)return false;
 }
 return true;
}
// Returns0=certified miss, +/-1=certified oriented hit,2=unknown.
__device__ int triangle_hit(const double* p,const double* d,const double* t){
 double lo[3],hi[3];for(int k=0;k<3;k++){lo[k]=fmin(t[k],fmin(t[k+3],t[k+6]));hi[k]=fmax(t[k],fmax(t[k+3],t[k+6]));}
 if(!box_hit(p,d,lo,hi))return 0;
 V a=vec(t),e1=minusv(vec(t+3),a),e2=minusv(vec(t+6),a),s=minusv(vec(p),a),direction=vec(d);
 V h=crossv(direction,e2),q=crossv(s,e1);I det=dotv(e1,h),u=dotv(s,h),v=dotv(direction,q),tau=dotv(e2,q);
 if(det.lo<=0&&det.hi>=0)return 2;
 int hit=det.lo>0?-1:1;if(det.hi<0){det=neg(det);u=neg(u);v=neg(v);tau=neg(tau);}
 I uv=add(u,v);
 if(u.hi<0||v.hi<0||uv.lo>det.hi||tau.hi<0)return 0;
 if(u.lo>0&&v.lo>0&&uv.hi<det.lo&&tau.lo>0)return hit;
 return 2;
}
extern "C" __global__ void ray_sign(const double* points,int n,const double* d,const double* tris,const double* lo,const double* hi,const int* left,const int* right,const int* start,const int* count,int* winding,unsigned char* unknown){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;const double* p=points+3*i;int stack[64],top=0,sum=0;stack[top++]=0;
 while(top){int node=stack[--top];if(!box_hit(p,d,lo+3*node,hi+3*node))continue;
  if(count[node]){for(int j=start[node];j<start[node]+count[node];j++){int hit=triangle_hit(p,d,tris+9*j);if(hit==2){unknown[i]=1;return;}sum+=hit;}}
  else {if(top>60){unknown[i]=1;return;}stack[top++]=left[node];stack[top++]=right[node];}
 }
 winding[i]=sum;unknown[i]=0;
}
