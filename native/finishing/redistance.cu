// Distance to the implicit trilinear zero set. No triangulation.
// All coordinates here use lattice units. Bounds exploit the fact that at
// fixed x, y or z a bilinear function takes its extrema at the four corners.
#ifdef __CUDACC__
#define FN __device__ __forceinline__
#else
#include <cmath>
#define FN inline
#endif

struct Vec { double v[3]; };
FN Vec make(double x, double y, double z) { Vec a = {{x,y,z}}; return a; }
FN double clip(double a, double b, double c) { return fmin(fmax(a,b),c); }
FN double box_dist2(Vec p, Vec lo, Vec hi) {
    double d = 0;
    for (int j=0; j<3; ++j) {
        double s = p.v[j] - clip(p.v[j],lo.v[j],hi.v[j]);
        d += s*s;
    }
    return d;
}
FN double value(const double* f, Vec p) {
    double a[2];
    for (int x=0; x<2; ++x) {
        int j=4*x;
        double b=f[j]+p.v[2]*(f[j+1]-f[j]);
        double c=f[j+2]+p.v[2]*(f[j+3]-f[j+2]);
        a[x]=b+p.v[1]*(c-b);
    }
    return a[0]+p.v[0]*(a[1]-a[0]);
}
FN Vec corner(Vec lo, double s, int n) {
    return make(lo.v[0]+s*((n>>2)&1),lo.v[1]+s*((n>>1)&1),lo.v[2]+s*(n&1));
}
FN double point_dist(Vec p, Vec q) { return sqrt(box_dist2(p,q,q)); }
FN Vec mid_grad(const double* f, double scale) {
    return make((f[4]+f[5]+f[6]+f[7]-f[0]-f[1]-f[2]-f[3])/(4*scale),
                (f[2]+f[3]+f[6]+f[7]-f[0]-f[1]-f[4]-f[5])/(4*scale),
                (f[1]+f[3]+f[5]+f[7]-f[0]-f[2]-f[4]-f[6])/(4*scale));
}

// Trial point from affine projection, clipped to the cube. Each coordinate
// line intersects a trilinear zero set at its exact linear root.
FN void record(Vec q,Vec p,double& best,Vec* foot) {
    double d=point_dist(q,p);
    if(d<best){best=d;if(foot)*foot=q;}
}
FN double trial(const double* f, Vec p, Vec lo, double s, Vec start, double best, Vec* foot=nullptr) {
    for (int j=0; j<3; ++j) {
        Vec a=start;
        a.v[j]=lo.v[j];
        double fa=value(f,a);
        a.v[j]+=s;
        double fb=value(f,a);
        if (fa*fb>0) continue;
        a.v[j]=fa==fb ? clip(p.v[j],lo.v[j],lo.v[j]+s) : lo.v[j]+s*(fa/(fa-fb));
        record(a,p,best,foot);
    }
    return best;
}
FN bool subdivide(const double* f, Vec p, Vec lo, double s, double tol, double& best, Vec* foot=nullptr) {
    Vec hi=make(lo.v[0]+s,lo.v[1]+s,lo.v[2]+s);
    if (sqrt(box_dist2(p,lo,hi)) >= best-tol) return false;
    double a[8], fminv=1.e99, fmaxv=-1.e99, avg=0;
    for (int i=0; i<8; ++i) {
        a[i]=value(f,corner(lo,s,i));
        fminv=fmin(fminv,a[i]); fmaxv=fmax(fmaxv,a[i]); avg+=a[i]/8.;
    }
    if (fminv>0 || fmaxv<0) return false;
    if (fminv==0 && fmaxv==0) {
        record(make(clip(p.v[0],lo.v[0],hi.v[0]),clip(p.v[1],lo.v[1],hi.v[1]),clip(p.v[2],lo.v[2],hi.v[2])),p,best,foot); return false;
    }
    Vec minp=hi, maxp=lo, mid, clipped;
    for (int j=0; j<3; ++j) {
        mid.v[j]=lo.v[j]+s/2; clipped.v[j]=clip(p.v[j],lo.v[j],hi.v[j]);
    }
    for (int i=0; i<8; ++i) {
        Vec v=corner(lo,s,i);
        if (a[i]==0.) {
            record(v,p,best,foot);
            for (int j=0; j<3; ++j) {
                minp.v[j]=fmin(minp.v[j],v.v[j]); maxp.v[j]=fmax(maxp.v[j],v.v[j]);
            }
        }
        for (int k=0; k<3; ++k) {
            int bit=4>>k;
            if ((i&bit) || a[i]*a[i|bit]>=0.) continue;
            Vec q=v;
            q.v[k]+=s*(a[i]/(a[i]-a[i|bit]));
            record(q,p,best,foot);
            for (int j=0; j<3; ++j) {
                minp.v[j]=fmin(minp.v[j],q.v[j]); maxp.v[j]=fmax(maxp.v[j],q.v[j]);
            }
        }
    }
    if (sqrt(box_dist2(p,minp,maxp)) >= best-tol) return false;
    Vec g=mid_grad(a,s);
    double gg=0, fp=avg, rem=0.;
    for (int j=0; j<3; ++j) {
        gg+=g.v[j]*g.v[j]; fp+=g.v[j]*(p.v[j]-mid.v[j]);
    }
    for (int i=0; i<8; ++i) {
        Vec v=corner(lo,s,i);
        double affine=avg;
        for (int j=0; j<3; ++j) affine+=g.v[j]*(v.v[j]-mid.v[j]);
        rem=fmax(rem,fabs(a[i]-affine));
    }
    // f minus the affine approximation is trilinear. Its exact corner
    // extrema bound every root inside the slab |affine| <= rem.
    if (gg>1.e-30 && (fabs(fp)-rem)/sqrt(gg) >= best-tol) return false;
    // A support plane alone ignores tangential displacement to the cell.
    // Dualize the slab inequality while retaining the exact root AABB.
    // For any multiplier >= 0, the minimized Lagrangian is a lower bound
    // on squared distance to every feasible point, including curved roots.
    if (gg>1.e-30) {
        double at_box=avg;
        for (int j=0;j<3;++j) at_box+=g.v[j]*(clip(p.v[j],minp.v[j],maxp.v[j])-mid.v[j]);
        double sign=at_box >= 0 ? 1. : -1.;
        if (fabs(at_box)>rem) {
            double lam=fmax(0.,(sign*fp-rem)/gg);
            for (int iter=0;iter<3;++iter) {
                double side=sign*avg-rem, sq=0., slope=0.;
                for (int j=0;j<3;++j) {
                    double normal=sign*g.v[j], x=p.v[j]-lam*normal;
                    double bounded=clip(x,minp.v[j],maxp.v[j]);
                    side+=normal*(bounded-mid.v[j]);
                    double dif=p.v[j]-bounded;
                    sq+=dif*dif;
                    if (minp.v[j]<x && x<maxp.v[j]) slope+=normal*normal;
                }
                double target=fmax(0.,best-tol);
                if (sq+2.*lam*side>=target*target+1.e-12) return false;
                if (slope<=1.e-25 || fabs(side)<1.e-14) break;
                lam=fmax(0.,lam+side/slope);
            }
        }
    }
    Vec start=clipped;
    if (gg>1.e-30) {
        for (int j=0; j<3; ++j) start.v[j]=clip(p.v[j]-fp*g.v[j]/gg,lo.v[j],hi.v[j]);
    }
    best=trial(f,p,lo,s,start,best,foot);
    best=trial(f,p,lo,s,clipped,best,foot);
    if (gg>1.e-30 && (fabs(fp)-rem)/sqrt(gg) >= best-tol) return false;
    return sqrt(box_dist2(p,minp,maxp)) < best-tol && s*1.732050808 > tol;
}
FN double cell_distance(const float* samples, Vec p, double tol, double best, Vec* foot=nullptr) {
    double f[8];
    for (int i=0; i<8; ++i) f[i]=samples[i];
    // Maximum recursion depth is limited by the geometric diameter criterion.
    Vec lo[16];
    int child[16];
    lo[0]=make(0.,0.,0.);
    int depth=0;
    child[0]=-1;
    while (depth>=0) {
        double s=1./(1<<depth);
        if (child[depth]==-1) {
            if (!subdivide(f,p,lo[depth],s,tol,best,foot)) { --depth; continue; }
            child[depth]=0;
        }
        if (child[depth]==8) { --depth; continue; }
        lo[depth+1]=corner(lo[depth],s/2,child[depth]++);
        ++depth; child[depth]=-1;
    }
    return best;
}
FN double nearest(Vec p, double best, const double* tree, int leaves,
                  const int* cells, const float* values, double tol, Vec* foot=nullptr) {
    int stack[64];
    int size=1;
    stack[0]=1;
    while (size>0) {
        int n=stack[--size];
        const double* b=tree+6*n;
        if (b[0]>b[3]) continue;
        Vec lo=make(b[0],b[1],b[2]), hi=make(b[3],b[4],b[5]);
        if (sqrt(box_dist2(p,lo,hi)) >= best-tol) continue;
        if (n<leaves) { stack[size++]=2*n+1; stack[size++]=2*n; continue; }
        int i=n-leaves;
        Vec local=make(p.v[0]-cells[3*i],p.v[1]-cells[3*i+1],p.v[2]-cells[3*i+2]);
        Vec q;
        double candidate=cell_distance(values+8*i,local,tol,best,foot?&q:nullptr);
        if(candidate<best && foot)
            for(int j=0;j<3;++j)foot->v[j]=q.v[j]+cells[3*i+j];
        best=candidate;
    }
    return best;
}

#ifdef __CUDACC__
extern "C" __global__ void redistance(const double* points, double* dist, int n,
      const double* tree, int leaves, const int* cells, const float* values, double tol, double* feet) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
#else
extern "C" void redistance(const double* points, double* dist, int n,
      const double* tree, int leaves, const int* cells, const float* values, double tol, double* feet) {
    #pragma omp parallel for schedule(dynamic, 64)
    for (int i=0; i<n; ++i) {
#endif
    Vec p=make(points[3*i],points[3*i+1],points[3*i+2]);
    Vec q;
    if(feet)q=make(feet[3*i],feet[3*i+1],feet[3*i+2]);
    dist[i]=nearest(p,dist[i],tree,leaves,cells,values,tol,feet?&q:nullptr);
    if(feet)for(int j=0;j<3;++j)feet[3*i+j]=q.v[j];
#ifndef __CUDACC__
    }
#endif
}
