extern "C" __global__ void disjoint(const double *p,const double *d,int n,const double *c,const double *r,int m,unsigned char*out){
          int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
          double x=p[3*i],y=p[3*i+1],z=p[3*i+2],a=d[i]+2e-7*fmax(1.,d[i]);
          for(int j=0;j<m;j++){double xx=x-c[3*j],yy=y-c[3*j+1],zz=z-c[3*j+2],t=a+r[j];
            if(xx*xx+yy*yy+zz*zz<=t*t){out[i]=0;return;}}out[i]=1;}