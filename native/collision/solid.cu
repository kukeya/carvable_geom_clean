#include "triangle.cuh"
__device__ int triangle_tool(const double* tri,V q,V d,double R,double L,double H,double guard,
 V* witness,double* depth,int* component){
 int h=triangle_part(tri,q,d,L,H,guard,witness,depth);
 if(h==1){*component=1;return 1;}
 int s=triangle_part(tri,q,d,0.,R,guard,witness,depth);
 if(s==1){*component=0;return 1;}
 return (h==2||s==2)?2:0;
}

extern "C" __global__ void solid_query(const double* tris,const int* face_ids,
 const double* lows,const double* highs,const int* left,const int* right,const int* starts,const int* counts,
 const double* centres,const double* axes,const int* hit_faces,const int* inverse,
 const Box32* nodes,const Box32* leaves,float margin,
 int n,int direct,double R,double L,double H,double guard,
 int* status,int* face,int* component,double* witnesses,double* depth,int* visits,int* tests){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 V q=load(centres+3*i),d=load(axes+3*i);d=mul(d,1./len(d));
 int state=0,which=-1,part=-1,nv=0,nt=0;V w=v(0,0,0);double dep=0.;
 if(direct){
  int f=hit_faces[i];if(f>=0){nt++;state=triangle_tool(tris+9*inverse[f],q,d,R,L,H,guard,&w,&dep,&part);which=f;}
 }else{
  // With |axis|=1, each projection, residual vector and length has
  // absolute error bounded in units of the largest input coordinate.
  // Use 256 FP32 eps of that scale, in addition to the physical guard.
  // Stay on the legacy path outside the bounded normal arithmetic range.
  double extent=fmax(fabs(q.x),fmax(fabs(q.y),fabs(q.z)));
  bool fast=margin>0 && extent<=1.e10 && fabs(dot(d,d)-1.)<1.e-12;
  Pose32 p={narrow(q),narrow(d),(float)R,(float)L,(float)H,
            fmaxf(margin,(float)(guard+extent*(1./32768.)))};
  int stack[64],top=0;stack[top++]=0;
  while(top){
   int node=stack[--top];nv++;
   int decision=fast ? node_filter(nodes[node],p) : 0;
   if(decision>0)continue;
   if(decision==0){
    V lo=load(lows+3*node),hi=load(highs+3*node);
    V c=mul(add(lo,hi),.5),half=mul(sub(hi,lo),.5);double br=len(half);V local=sub(c,q);
    double f=fmin(field(local,d,0.,R),field(local,d,L,H));
    if(f>br+guard)continue;
   }
   if(counts[node]){
    for(int t=starts[node];t<starts[node]+counts[node];t++){
     if(fast && misses_triangle(leaves[t],p))continue;
     nt++;int r=triangle_tool(tris+9*t,q,d,R,L,H,guard,&w,&dep,&part);
     if(r==1){state=1;which=face_ids[t];goto done;}
     if(r==2){state=2;which=face_ids[t];}
    }
   }else{
    if(top>60){state=2;break;}
    stack[top++]=right[node];stack[top++]=left[node];
   }
  }
 }
 done:status[i]=state;face[i]=which;component[i]=part;depth[i]=dep;visits[i]=nv;tests[i]=nt;
 witnesses[3*i]=w.x;witnesses[3*i+1]=w.y;witnesses[3*i+2]=w.z;
}
