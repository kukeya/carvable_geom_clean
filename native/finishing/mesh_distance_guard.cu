#include "redistance.cu"
// Test the mesh distance against every possible competing implicit zero cell.
// All coordinates in this unit are in lattice units. The zero-bearing subset
// of each cell lies in its edge-root AABB and in the affine remainder slab.
FN bool below_bracket(const double* f, Vec p, Vec lo, Vec hi, double r) {
    if (r<=0 || box_dist2(p,lo,hi)>=r*r+1.e-10) return false;
    Vec g=mid_grad(f,1.);
    double avg=0., gg=0., fp=0., rem=0., boxval=0.;
    for (int i=0;i<8;++i) avg+=f[i]/8.;
    fp=avg; boxval=avg;
    for (int i=0;i<3;++i) {
        gg+=g.v[i]*g.v[i]; fp+=g.v[i]*(p.v[i]-.5);
        boxval+=g.v[i]*(clip(p.v[i],lo.v[i],hi.v[i])-.5);
    }
    if (gg<1.e-30) return true;
    for (int i=0;i<8;++i) {
        Vec x=corner(make(0,0,0),1.,i);
        double aff=avg;
        for (int j=0;j<3;++j) aff+=g.v[j]*(x.v[j]-.5);
        rem=fmax(rem,fabs(f[i]-aff));
    }
    double protr=fabs(fp)-rem;
    if (protr>0 && protr*protr >= r*r*gg+1.e-15) return false;
    double sign=boxval>=0 ? 1. : -1.;
    if (fabs(boxval)<=rem) return true;
    double lam=fmax(0.,(sign*fp-rem)/gg);
    for (int iter=0;iter<4;++iter) {
        double side=sign*avg-rem, sq=0., slope=0.;
        for (int j=0;j<3;++j) {
            double v=sign*g.v[j], x=p.v[j]-lam*v;
            double x0=clip(x,lo.v[j],hi.v[j]); side+=v*(x0-.5);
            sq+=(p.v[j]-x0)*(p.v[j]-x0);
            if (lo.v[j]<x && x<hi.v[j]) slope+=v*v;
        }
        if (sq+2.*lam*side>=r*r+1.e-10) return false;
        if (slope<=1.e-24 || fabs(side)<1.e-14) break;
        lam=fmax(0.,lam+side/slope);
    }
    return true;
}

// One fixed split sharpens the certificate without running a nearest-point
// search: it only answers whether a zero could lie below the lower bracket.
FN bool child_below(const double* f, Vec p, Vec origin, double size, double r) {
    Vec local,lo=make(1.,1.,1.),hi=make(0.,0.,0.);
    for(int j=0;j<3;++j) local.v[j]=(p.v[j]-origin.v[j])/size;
    double rr=r/size;
    if (box_dist2(local,make(0,0,0),make(1,1,1))>rr*rr+1.e-10) return false;
    double w[8],vmin=1.e100,vmax=-1.e100;
    for(int i=0;i<8;++i) {
        w[i]=value(f,corner(origin,size,i)); vmin=fmin(vmin,w[i]);vmax=fmax(vmax,w[i]);
    }
    if (vmin>0 || vmax<0) return false;
    for(int i=0;i<8;++i) {
        Vec a=corner(make(0,0,0),1.,i);
        if(w[i]==0) for(int k=0;k<3;++k) {lo.v[k]=fmin(lo.v[k],a.v[k]);hi.v[k]=fmax(hi.v[k],a.v[k]);}
        for(int j=0;j<3;++j) {
            int bit=4>>j; if ((bit&i)||w[i]*w[i|bit]>=0.) continue;
            Vec q=a; q.v[j]+=w[i]/(w[i]-w[i|bit]);
            for(int k=0;k<3;++k){lo.v[k]=fmin(lo.v[k],q.v[k]);hi.v[k]=fmax(hi.v[k],q.v[k]);}
        }
    }
    return below_bracket(w,local,lo,hi,rr);
}

extern "C" __global__ void validate_mesh(const double* p_xyz,const double* foot_xyz,
 const double* approx,int n,const double* tree,int leaves,const int* cells,
 const float* values,double eps,unsigned char* ok) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    Vec p=make(p_xyz[3*i],p_xyz[3*i+1],p_xyz[3*i+2]);
    Vec foot=make(foot_xyz[3*i],foot_xyz[3*i+1],foot_xyz[3*i+2]);
    double limit=approx[i]+eps;
    bool upper_certified=false;
    int stack[64],size=1; stack[0]=1;
    while(size) {
        int node=stack[--size]; const double* b=tree+6*node;
        if (b[0]>b[3]) continue;
        Vec lo=make(b[0],b[1],b[2]), hi=make(b[3],b[4],b[5]);
        if (box_dist2(p,lo,hi)>limit*limit+1.e-10) continue;
        if (node<leaves) {stack[size++]=2*node;stack[size++]=2*node+1;continue;}
        int k=node-leaves;
        Vec q=p,guess=foot,near;
        for (int j=0;j<3;++j) {
            double c=cells[3*k+j]; q.v[j]-=c; guess.v[j]=clip(guess.v[j]-c,0.,1.);
            near.v[j]=clip(q.v[j],0.,1.); lo.v[j]-=c;hi.v[j]-=c;
        }
        double f[8]; for (int j=0;j<8;++j) f[j]=values[8*k+j];
        if (below_bracket(f,q,lo,hi,approx[i]-eps)) {
            for(int b=0;b<8;++b) if(child_below(f,q,corner(make(0,0,0),.5,b),.5,approx[i]-eps)){
                ok[i]=0;return;
            }
        }
        if (!upper_certified) {
            double cap=trial(f,q,make(0,0,0),1.,guess,1.e30);
            cap=trial(f,q,make(0,0,0),1.,near,cap);
            upper_certified=cap<=limit-1.e-10;
        }
    }
    ok[i]=upper_certified ? 1 : 2;
}
