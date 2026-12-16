#include "stop_heights.cu"
// Return sufficient shaft/ball and holder clearances on immutable D0. The
// coordinates are in the axis frame. Every margin below is outward safety.
__device__ double ray_upper(Triangle t,double x,double y,double pad) {
    double zmax=fmax(t.a.z,fmax(t.b.z,t.c.z));
    if(x<fmin(t.a.x,fmin(t.b.x,t.c.x))-pad || x>fmax(t.a.x,fmax(t.b.x,t.c.x))+pad ||
       y<fmin(t.a.y,fmin(t.b.y,t.c.y))-pad || y>fmax(t.a.y,fmax(t.b.y,t.c.y))+pad) return -INFINITY;
    double det=cross2(t.ab.x,t.ab.y,t.ac.x,t.ac.y);
    double mag=fmax(1.,fmax(hypot(t.ab.x,t.ab.y),hypot(t.ac.x,t.ac.y)));
    double err=32*pad*mag;
    if(fabs(det)<err) return zmax;
    double wa=cross2(t.b.x-x,t.b.y-y,t.c.x-x,t.c.y-y)*copysign(1.,det);
    double wb=cross2(t.c.x-x,t.c.y-y,t.a.x-x,t.a.y-y)*copysign(1.,det);
    double wc=cross2(t.a.x-x,t.a.y-y,t.b.x-x,t.b.y-y)*copysign(1.,det);
    if(wa < -err || wb < -err || wc < -err) return -INFINITY;
    if(fmin(wa,fmin(wb,wc))<=err) return zmax;
    double span=fmax(fabs(t.ab.z),fabs(t.ac.z));
    double h=t.a.z+(wb*t.ab.z+wc*t.ac.z)/fabs(det);
    return fmin(zmax,h+8.*err*(1.+span)/fabs(det)+pad);
}
extern "C" __global__
void d0_flags(const double* point,int n,const double* v,const int* faces,const int* nodes,
              const double* bounds,double R,double L,double H,double eps,unsigned char* result) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    double x=point[3*i],y=point[3*i+1],z=point[3*i+2];
    double pad=1.e-8*(1.+fabs(x)+fabs(y)+fabs(z));
    double shaft_limit=z+2*eps-pad, holder_limit=z+L+R+2*eps-pad, h=H-eps+pad;
    int stack[64],top=1,maybe=0; stack[0]=0;
    while(top && maybe!=3) {
        int idx=stack[--top]; const double* box=bounds+5*idx;
        double dx=fmax(0.,fmax(box[0]-x,x-box[2])),dy=fmax(0.,fmax(box[1]-y,y-box[3]));
        bool shaft=!(maybe&1) && dx<=pad && dy<=pad && box[4]>=shaft_limit;
        bool holder=!(maybe&2) && dx*dx+dy*dy<=h*h && box[4]>=holder_limit;
        if(!(shaft||holder))continue;
        const int* node=nodes+4*idx;
        if(node[0]<0){
            for(int k=node[2];k<node[3];++k){
                Triangle t=read_triangle(v,faces,k);
                double zmax=fmax(t.a.z,fmax(t.b.z,t.c.z));
                if(shaft && !(maybe&1) && zmax>=shaft_limit && ray_upper(t,x,y,pad)>=shaft_limit) maybe|=1;
                if(holder && !(maybe&2) && zmax>=holder_limit) {
                    // A triangle's entire height is bounded by its highest
                    // vertex. XY AABB/disk overlap is only a possible hit.
                    double tx=fmax(0.,fmax(fmin(t.a.x,fmin(t.b.x,t.c.x))-x,x-fmax(t.a.x,fmax(t.b.x,t.c.x))));
                    double ty=fmax(0.,fmax(fmin(t.a.y,fmin(t.b.y,t.c.y))-y,y-fmax(t.a.y,fmax(t.b.y,t.c.y))));
                    if(tx*tx+ty*ty<=h*h) maybe|=2;
                }
            }
        }else{
            if(top+2>64){maybe=3;break;}
            int lo=node[0],hi=node[1]; if(bounds[5*lo+4]>bounds[5*hi+4]){int t=lo;lo=hi;hi=t;}
            stack[top++]=lo;stack[top++]=hi;
        }
    }
    result[i]=(unsigned char)maybe;
}
