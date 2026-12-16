__device__ long long packed(int x,int y,int z){
    return ((long long)(x+(1<<20))<<42)|((long long)(y+(1<<20))<<21)|(z+(1<<20));
}
__device__ int index_of(const long long* keys,int n,long long key){
    int a=0,b=n;
    while(a<b){int m=(a+b)/2;if(keys[m]<key)a=m+1;else b=m;}
    return a<n && keys[a]==key ? a:-1;
}
__device__ int floordiv(int x,int d){return x>=0?x/d:-((-x+d-1)/d);}
__device__ int posmod(int x,int d){return x-floordiv(x,d)*d;}
__device__ double tri(const double* v,double x,double y,double z){
    double s=0;
    for(int j=0;j<8;++j)
        s+=v[j]*((j&4)?x:1-x)*((j&2)?y:1-y)*((j&1)?z:1-z);
    return s;
}
__device__ bool cell_data(const float* v,const float* base,int x,int y,int z,double* corner){
    int ix=x*289+y*17+z;
    bool on=false;
    for(int j=0;j<8;++j){
        int row=ix+((j>>2)&1)*289+((j>>1)&1)*17+(j&1);
        corner[j]=v[row]; on|=(v[row]!=base[row]);
    }
    return on;
}
__device__ double mix_lower(double b,double dl,double dh,double v,double h){
    double t=fmin(1.,fmax(0.,-dh/h)),u=fmin(1.,fmax(0.,-dl/h));
    return fmin(b,fmin((1-t)*(b+dl)+t*v,(1-u)*(b+dl)+u*v));
}
extern "C" __global__ void field_bounds(
    const long long* keys,int n,int level,double h,double R,double zm,
    const double* d0, const long long* bricks,const long long* order,int nb,
    const float* values,const float* baselines,const long long* coarse,int nc,
    const double* coarse_min,double* limits){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int k[3];double p[3],off[3];int cell[3],bc[3];
    double width=ldexp(h,level),d=d0[i],lo=d-width*.8660254037844387;
    for(int j=0;j<3;++j){
        k[j]=(int)keys[3*i+j]; p[j]=(k[j]+.5)*width;
        double f=p[j]/h; cell[j]=(int)floor(f);off[j]=f-cell[j];bc[j]=floordiv(cell[j],16);
    }
    if(level>=4){
        int index=index_of(coarse,nc,packed(k[0],k[1],k[2]));
        if(index>=0)lo=fmin(lo,coarse_min[index]);
    } else {
        int den=1<<(4-level);
        int bx=floordiv(k[0],den),by=floordiv(k[1],den),bz=floordiv(k[2],den);
        int b=index_of(bricks,nb,packed(bx,by,bz));
        if(b>=0){
            const float* v=values+4913*order[b],*base=baselines+4913*order[b];
            int a[3];for(int j=0;j<3;++j)a[j]=(int)floor(ldexp((double)posmod(k[j],den),level));
            if(level>=0){
                int side=1<<level;double mn=1e300,dl=1e300,dh=-1e300;bool changed=false;
                for(int x=a[0];x<=a[0]+side;++x)for(int y=a[1];y<=a[1]+side;++y)for(int z=a[2];z<=a[2]+side;++z){
                    int t=x*289+y*17+z;mn=fmin(mn,(double)v[t]);double diff=(double)v[t]-base[t];dl=fmin(dl,diff);dh=fmax(dh,diff);changed|=(v[t]!=base[t]);}
                if(changed)lo=mix_lower(lo,dl,dh,mn,h);
            }else{
                double corners[8];
                if(cell_data(v,base,a[0],a[1],a[2],corners)){
                    double f[3];
                    for(int j=0;j<3;++j)f[j]=ldexp((double)posmod(k[j],den),level)-a[j];
                    double step=ldexp(1.,level),mn=1e300,dl=1e300,dh=-1e300,diff[8];
                    for(int j=0;j<8;j++)diff[j]=corners[j]-base[(a[0]+(j>>2))*289+(a[1]+((j>>1)&1))*17+a[2]+(j&1)];
                    for(int j=0;j<8;++j){double x=f[0]+step*(j>>2),y=f[1]+step*((j>>1)&1),z=f[2]+step*(j&1);
                        mn=fmin(mn,tri(corners,x,y,z));double dx=tri(diff,x,y,z);dl=fmin(dl,dx);dh=fmax(dh,dx);}
                    lo=mix_lower(lo,dl,dh,mn,h);
                }
            }
        }
    }
    int b=index_of(bricks,nb,packed(bc[0],bc[1],bc[2]));
    if(b>=0){
        const float* v=values+4913*order[b],*base=baselines+4913*order[b];double corner[8];
        if(cell_data(v,base,posmod(cell[0],16),posmod(cell[1],16),posmod(cell[2],16),corner))
        {int x=posmod(cell[0],16),y=posmod(cell[1],16),z=posmod(cell[2],16);double dv[8];
           for(int j=0;j<8;j++)dv[j]=corner[j]-base[(x+(j>>2))*289+(y+((j>>1)&1))*17+z+(j&1)];
           double delta=tri(dv,off[0],off[1],off[2]), beta=fmin(1.,fmax(0.,-delta/h));
           d=fmin(d,(1-beta)*(d+delta)+beta*tri(corner,off[0],off[1],off[2]));}
    }
    limits[2*i]=fmax(lo+R,zm-(k[2]+1)*width)-1e-10;
    limits[2*i+1]=fmax(d+R,zm-p[2]);
}
extern "C" __global__ void box_tool(const long long* k,const int* site,int n,
    const double* q,const double* u,const unsigned char* mask,double h,double R,double L,double H,
    const double* bounds,double e,unsigned char* ok,double* tf,unsigned char* component){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    int r=site[i];double p[3],v[3],ax=0,l2=0;bool inside=true;
    for(int j=0;j<3;++j){
        p[j]=(k[3*i+j]+.5)*h;v[j]=p[j]-q[3*r+j];ax+=v[j]*u[3*r+j];l2+=v[j]*v[j];
        inside&=(p[j]+.5*h>=bounds[j] && p[j]-.5*h<=bounds[j+3]);
    }
    double radial=0;
    for(int j=0;j<3;++j){double d=v[j]-ax*u[3*r+j];radial+=d*d;}
    radial=sqrt(radial);
    double vals[3]={sqrt(l2)-R,fmax(radial-R,-ax),fmax(radial-H,L-ax)};
    int best=-1;double value=1e300;
    for(int j=0;j<3;++j)if((mask[r]&(1<<j)) && vals[j]<value){best=j;value=vals[j];}
    ok[i]=inside && value-.8660254037844387*h<=-e+1e-11;
    tf[i]=value;component[i]=best;
}
