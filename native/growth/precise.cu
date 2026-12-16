#include "batch.cu"
// All binary64 reduction orders of a three-product dot, including a possible
// multiply-add contraction at either addition. Bounds only used for finalists.
__device__ void dot_bounds(double *x,double *y,double &lo,double &hi) {
    double p[3]={x[0]*y[0],x[1]*y[1],x[2]*y[2]};
    lo=1./0.;hi=-lo;
    #pragma unroll
    for(int k=0;k<3;k++){
        int i=(k+1)%3,j=(k+2)%3;
        double a=p[i]+p[j],b=__fma_rn(x[i],y[i],p[j]),c=__fma_rn(x[j],y[j],p[i]);
        double mi=fmin(a,fmin(b,c)),ma=fmax(a,fmax(b,c));
        lo=fmin(lo,fmin(mi+p[k],__fma_rn(x[k],y[k],mi)));
        hi=fmax(hi,fmax(ma+p[k],__fma_rn(x[k],y[k],ma)));
    }
}
__device__ void absolute_bounds(double lo,double hi,double &l,double &h){
    h=fmax(fabs(lo),fabs(hi));l=lo*hi<=0?0:fmin(fabs(lo),fabs(hi));
}
// One warp per query. The table brackets the monotone analytic profile.
// Keep original CPU evaluation for every pair that can still win.
extern "C" __global__ void shortlist(int n,const double *pts,const int *patch,
 const int *first,const int *owners,int n_patch,const int *qs,const int *nodes,
 const double *cost,const int *rs,const int *ri,const double *rd,
 const double *geom,const int *planar,const double *profile,int bins,
 int *covered,int *used,int capacity,int *outq,int *outs,double *outg,int *uncertain) {
 int thread=blockDim.x*blockIdx.x+threadIdx.x,q=thread/32,lane=thread%32;
 if(q>=n || patch[q]<0 || patch[q]>=n_patch)return;
 double best=0,eps=2.2204460492503131e-16;
 for(int pass=0;pass<2;pass++){
  for(int k=first[patch[q]]+lane;k<first[patch[q]+1];k+=32){
   int s=owners[k];const double *g=geom+s*13;
   double dx=pts[q*3]-g[0],dy=pts[q*3+1]-g[1],dz=pts[q*3+2]-g[2];
   double r2=dx*dx+dy*dy+dz*dz,ball=3*g[11],rad2=ball*ball;
   double re=64*eps*fmax(rad2,r2);
   if(r2>rad2+re)continue;
   double eu=sqrt(r2);
   double a=(dx*g[3]+dy*g[5]+dz*g[7])/g[9];
   double b=(dx*g[4]+dy*g[6]+dz*g[8])/g[10];
   double tan=sqrt(a*a+b*b);
   // Absolute dot-product error bound using unit tangent columns; ample room
   // for BLAS contraction order, division, square root and cancellation.
   double err=256*eps*(1+eu/fmin(g[9],g[10]));
   if(tan-err>=3)continue;
   double ds=eu;
   if(!planar[s]){
    ds=1./0.;
    for(int j=qs[q];j<qs[q+1];j++){
     int z=find_key(ri,rs[s],rs[s+1],nodes[j]);
     if(z>=0)ds=fmin(ds,__dadd_rn(cost[j],rd[z]));
    }
   }
   double intrinsic=ds/g[11],v=fmax(intrinsic,tan);
   if(v-err>=3)continue;
   bool border=r2>=rad2-re;
   if(pass==0 && !border && v+err<2.999999 && g[12]>0)atomicExch(covered+s,1);
   int lo=(int)fmax(0.,floor((v-err)*bins/3)-1);
   int hi=(int)fmin((double)bins,ceil((v+err)*bins/3)+1);
   double pad=256*eps*g[12];
   if(pass==0){
    if(!border)best=fmax(best,g[12]*profile[hi]-pad);
   }else if(g[12]*profile[lo]+pad>=best){
    int ix=atomicAdd(used,1);
    
    if(ix<capacity) {
      bool amb=intrinsic<=tan+err;double result=intrinsic;
      if(amb){
        double x[3]={dx,dy,dz},y[3]={g[3],g[5],g[7]},z[3]={g[4],g[6],g[8]};
        double l,h,al,ah,bl,bh;
        dot_bounds(x,y,l,h);absolute_bounds(l,h,al,ah);
        dot_bounds(x,z,l,h);absolute_bounds(l,h,bl,bh);
        al/=g[9];ah/=g[9];bl/=g[10];bh/=g[10];
        double qlo=fmax(intrinsic,sqrt(al*al+bl*bl));
        double qhi=fmax(intrinsic,sqrt(ah*ah+bh*bh));
        amb=qlo!=qhi;if(!amb)result=qlo;
      }
      outq[ix]=q;outs[ix]=s;outg[ix]=result;uncertain[ix]=border || amb;
    }
   }
  }
  if(pass==0){for(int step=16;step>0;step/=2)best=fmax(best,__shfl_xor_sync(0xffffffff,best,step));}
 }
}
