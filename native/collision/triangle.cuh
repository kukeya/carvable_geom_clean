// Full triangle vs analytic shaft/holder withdrawal volume. Inside is strict.
// Status 0 clear, 1 witnessed interior intersection, 2 numerical uncertainty.
// A finite closed model intersects this connected unbounded tool volume iff
// some model boundary intersects its interior. No sampled cross-section gaps.
struct V { double x,y,z; };
__device__ V v(double x,double y,double z){return {x,y,z};}
__device__ V add(V a,V b){return v(a.x+b.x,a.y+b.y,a.z+b.z);}
__device__ V sub(V a,V b){return v(a.x-b.x,a.y-b.y,a.z-b.z);}
__device__ V mul(V a,double s){return v(a.x*s,a.y*s,a.z*s);}
__device__ double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ V cross(V a,V b){return v(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
__device__ V load(const double* a){return v(a[0],a[1],a[2]);}
__device__ double len(V a){return sqrt(fmax(0.,dot(a,a)));}
__device__ V radial(V a,V d){return sub(a,mul(d,dot(a,d)));}
__device__ double field(V a,V d,double z,double radius){
 double x=len(radial(a,d))-radius,y=z-dot(a,d);
 return hypot(fmax(x,0.),fmax(y,0.))+fmin(fmax(x,y),0.);
}

__device__ int triangle_part(const double* tri,V q,V d,double z,double radius,
 double guard,V* witness,double* depth){
 V a[5],b[5];double ss[3];double smax=-1e300,smin=1e300;
 for(int i=0;i<3;i++){a[i]=sub(load(tri+3*i),q);ss[i]=dot(a[i],d)-z;smax=fmax(smax,ss[i]);smin=fmin(smin,ss[i]);}
 if(smax < -guard)return 0;
 // Clip triangle to axial halfspace. A grazing cap remains uncertain.
 int n=0;
 for(int i=0;i<3;i++){
  int j=(i+1)%3;bool ia=ss[i]>=0.,ib=ss[j]>=0.;
  if(ia)b[n++]=a[i];
  if(ia!=ib){double t=ss[i]/(ss[i]-ss[j]);b[n++]=add(a[i],mul(sub(a[j],a[i]),t));}
 }
 if(n==0)return smax>=-guard?2:0;
 V best=b[0];double best2=dot(radial(best,d),radial(best,d));
 // Every clipped polygon edge, including vertices.
 for(int i=0;i<n;i++){
  V e=sub(b[(i+1)%n],b[i]),re=radial(e,d),p=radial(b[i],d);double den=dot(re,re);
  double t=den>1e-30?fmin(1.,fmax(0.,-dot(p,re)/den)):0.;
  V w=add(b[i],mul(e,t));double r2=dot(radial(w,d),radial(w,d));
  if(r2<best2){best2=r2;best=w;}
 }
 // Interior stationary point on the polygon fan, not merely its vertices.
 for(int i=1;i+1<n;i++){
  V e=sub(b[i],b[0]),f=sub(b[i+1],b[0]);
  double det=dot(cross(e,f),d);
  if(det!=0.){
   double t=dot(cross(mul(b[0],-1.),f),d)/det,s=dot(cross(e,mul(b[0],-1.)),d)/det;
   if(t>=0.&&s>=0.&&t+s<=1.){V x=add(b[0],add(mul(e,t),mul(f,s)));double r2=dot(radial(x,d),radial(x,d));if(r2<best2){best2=r2;best=x;}}
  }
 }
 double rho=sqrt(fmax(0.,best2));
 if(rho>radius+guard)return 0;
 if(radius-rho<=guard||smax<=guard)return 2;
 // Move an axial-plane minimizer a provably small amount toward an interior
 // polygon point, preserving radial clearance. Produces an inspectable witness.
 double axial=dot(best,d)-z;
 if(axial<=guard){
  V mean=v(0,0,0);for(int i=0;i<n;i++)mean=add(mean,b[i]);mean=mul(mean,1./n);
  double movement=len(sub(mean,best));double beta=fmin(.5,(radius-rho)/(4.*fmax(1e-30,movement)));
  best=add(best,mul(sub(mean,best),beta));
 }
 double penetration=fmin(dot(best,d)-z,radius-len(radial(best,d)));
 if(penetration<=guard)return 2;
 *witness=add(q,best);*depth=penetration;return 1;
}


// The broad phase never supplies a contact or changes the FP64 physical guard.
// Box centers are rounded once; half extents include the rounding displacement.
struct Box32 { float3 center, half_size; };
static_assert(sizeof(Box32)==6*sizeof(float),"expected packed center and half-size");
struct Pose32 { float3 q, u; float r, l, h, pad; };
struct Projection32 { float z, extent, rho, bound; };

__device__ float3 narrow(V a) {
 return make_float3((float)a.x,(float)a.y,(float)a.z);
}
__device__ Projection32 project_box(Box32 box, Pose32 p) {
 float3 a=box.center, b=box.half_size, u=p.u;
 float x=a.x-p.q.x,y=a.y-p.q.y,z=a.z-p.q.z;
 float t=x*u.x+y*u.y+z*u.z;
 float e=fabsf(u.x)*b.x+fabsf(u.y)*b.y+fabsf(u.z)*b.z;
 // Behind both start planes. Neither caller needs radial data in this case.
 if(t+e < -p.pad) return {t,e,0.f,0.f};
 x-=u.x*t; y-=u.y*t; z-=u.z*t;
 return {t,e,sqrtf(x*x+y*y+z*z),sqrtf(b.x*b.x+b.y*b.y+b.z*b.z)};
}

__device__ float outside32(Projection32 a,float start,float radius) {
 float r=fmaxf(a.rho-radius,0.f), z=fmaxf(start-a.z,0.f);
 return sqrtf(r*r+z*z);
}

// +1 discards, -1 descends, 0 repeats the original double sphere predicate.
__device__ int node_filter(Box32 box,Pose32 p) {
 Projection32 a=project_box(box,p);
 if(a.z+a.extent < -p.pad) return 1;
 float gap=fminf(outside32(a,0.f,p.r),outside32(a,p.l,p.h))-a.bound;
 if(gap>p.pad) return 1;
 return gap < -p.pad ? -1 : 0;
}

__device__ bool misses_part(Projection32 a,float start,float radius,float pad) {
 // Preserve triangle_part's empty-clip uncertainty at the cap, even when
 // the radial distance alone would certify geometric separation.
 if(a.z+a.extent < start-pad) return true;
 return a.z-a.extent > start+pad && a.rho > radius+a.bound+pad;
}
__device__ bool misses_triangle(Box32 box,Pose32 p) {
 Projection32 a=project_box(box,p);
 return misses_part(a,0.f,p.r,p.pad) && misses_part(a,p.l,p.h,p.pad);
}
