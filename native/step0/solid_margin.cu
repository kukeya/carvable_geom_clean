#include "collision/triangle.cuh"
__device__ int triangle_tool(const double* tri,V q,V d,double R,double L,double H,double margin,double far_start,double guard,int holder_only,
 V* witness,double* depth,int* component){
 int h=triangle_part(tri,q,d,L-margin,H+margin,guard,witness,depth);
 if(h==1){*component=1;return 1;}
 if(holder_only)return h;
 int s=triangle_part(tri,q,d,0.,R,guard,witness,depth);
 if(s==1){*component=0;return 1;}
 int far=margin>0.?triangle_part(tri,q,d,far_start,R+margin,guard,witness,depth):0;
 if(far==1){*component=2;return 1;}
 return (h==2||s==2||far==2)?2:0;
}

extern "C" __global__ void solid_query(const double* tris,const int* face_ids,
 const double* lows,const double* highs,const int* left,const int* right,const int* starts,const int* counts,
 const double* centres,const double* axes,const int* hit_faces,const int* inverse,
 int n,int direct,double R,double L,double H,double margin,double far_start,double guard,int holder_only,
 int* status,int* face,int* component,double* witnesses,double* depth,int* visits,int* tests){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 V q=load(centres+3*i),d=load(axes+3*i);d=mul(d,1./len(d));
 int state=0,which=-1,part=-1,nv=0,nt=0;V w=v(0,0,0);double dep=0.;
 if(direct){
  int f=hit_faces[i];if(f>=0){nt++;state=triangle_tool(tris+9*inverse[f],q,d,R,L,H,margin,far_start,guard,holder_only,&w,&dep,&part);which=f;}
 }else{
  int stack[64],top=0;stack[top++]=0;
  while(top){
   int node=stack[--top];nv++;V lo=load(lows+3*node),hi=load(highs+3*node);
   V c=mul(add(lo,hi),.5),half=mul(sub(hi,lo),.5);double br=len(half);V local=sub(c,q);
   double f=field(local,d,L-margin,H+margin);
   if(!holder_only){
    f=fmin(f,field(local,d,0.,R));
    if(margin>0.)f=fmin(f,field(local,d,far_start,R+margin));
   }
   if(f>br+guard)continue;
   if(counts[node]){
    for(int t=starts[node];t<starts[node]+counts[node];t++){
     nt++;int r=triangle_tool(tris+9*t,q,d,R,L,H,margin,far_start,guard,holder_only,&w,&dep,&part);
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
