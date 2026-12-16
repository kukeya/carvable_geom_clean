__device__ void grad(const float* p,int id,int n,double h,double* g){
 int x=id/(n*n),y=(id/n)%n,z=id%n,c[3]={x,y,z},stride[3]={n*n,n,1};
 for(int a=0;a<3;a++){int lo=max(0,c[a]-1),hi=min(n-1,c[a]+1);float difference=__fsub_rn(p[id+(hi-c[a])*stride[a]],p[id+(lo-c[a])*stride[a]]);g[a]=(double)difference/((hi-lo)*h);}
}
extern "C" __global__ void active_nodes(const float* phi,int n,double band,unsigned char* mask){int id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=n*n*n)return;int i=id/(n*n),j=(id/n)%n,k=id%n;mask[id]=(i&&j&&k&&i<n-1&&j<n-1&&k<n-1&&fabs((double)phi[id])<=band)?1:0;}
extern "C" __global__ void coefficients(const int* ids,int count,const float* phi,const unsigned char* seeds,int n,double h,double dt,double* weight,int* neighbor,unsigned char* mode){
 int row=blockIdx.x*blockDim.x+threadIdx.x;if(row>=count)return;int id=ids[row];if(seeds[id]){mode[row]=1;return;}double g[3];grad(phi,id,n,h,g);double norm=sqrt((g[0]*g[0]+g[1]*g[1])+g[2]*g[2]);if(norm<=1e-12){mode[row]=0;return;}mode[row]=2;int stride[3]={n*n,n,1};double sign=phi[id]>=0?1.:-1.;
 for(int a=0;a<3;a++){double u=(sign*g[a])/norm;int ni=id+(u>0?-1:1)*stride[a];double d[3];grad(phi,ni,n,h,d);double dot=(g[0]*d[0]+g[1]*d[1])+g[2]*d[2];neighbor[3*row+a]=dot<=0?-1:ni;weight[3*row+a]=(dt*fabs(u))/h;}
}
extern "C" __global__ void initialize_out(const float* a,const float* b,const float* c,int n,float* x,float* y,float* z){
 int id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=n*n*n)return;int i=id/(n*n),j=(id/n)%n,k=id%n;bool edge=i==0||j==0||k==0||i==n-1||j==n-1||k==n-1;x[id]=edge?a[id]:0;y[id]=edge?b[id]:0;z[id]=edge?c[id]:0;
}
extern "C" __global__ void clear_outside(float* a,float* b,float* c,const float* phi,int n,double band){
 int id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=n*n*n)return;int i=id/(n*n),j=(id/n)%n,k=id%n;if(i&&j&&k&&i<n-1&&j<n-1&&k<n-1&&fabs((double)phi[id])>band)a[id]=b[id]=c[id]=0;
}
extern "C" __global__ void extend_memory(const int* ids,int count,const double* weight,const int* neighbor,const unsigned char* mode,const float* a,const float* b,const float* c,float* x,float* y,float* z){
 int row=blockIdx.x*blockDim.x+threadIdx.x;if(row>=count)return;int id=ids[row];if(!mode[row]){x[id]=y[id]=z[id]=0;return;}float v0=a[id],v1=b[id],v2=c[id];if(mode[row]==2)for(int axis=0;axis<3;axis++){int ni=neighbor[3*row+axis];if(ni<0)continue;double w=weight[3*row+axis];float d0=__fsub_rn(a[id],a[ni]),d1=__fsub_rn(b[id],b[ni]),d2=__fsub_rn(c[id],c[ni]);v0=__double2float_rn((double)v0-w*(double)d0);v1=__double2float_rn((double)v1-w*(double)d1);v2=__double2float_rn((double)v2-w*(double)d2);}x[id]=v0;y[id]=v1;z[id]=v2;
}
