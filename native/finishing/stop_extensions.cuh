// The projection arithmetic matches active_max, including its FMA/floor order.
extern "C" __global__ void corner_extent(const double *p,int n,const double *frame,int *extent){
    int tid=threadIdx.x;const int stride=blockDim.x*gridDim.x;
    int lo_x=2147483647,lo_y=2147483647,hi_x=-2147483647,hi_y=-2147483647;
    for(int i=blockIdx.x*blockDim.x+tid;i<n;i+=stride){const double *q=p+3*i;
        int x=(int)floor((q[0]*frame[0]+q[1]*frame[1]+q[2]*frame[2])/.05);
        int y=(int)floor((q[0]*frame[3]+q[1]*frame[4]+q[2]*frame[5])/.05);
        lo_x=min(lo_x,x);lo_y=min(lo_y,y);hi_x=max(hi_x,x+2);hi_y=max(hi_y,y+2);
    }
    __shared__ int bounds[4][128];bounds[0][tid]=lo_x;bounds[1][tid]=lo_y;bounds[2][tid]=hi_x;bounds[3][tid]=hi_y;
    for(int step=64;step;step>>=1){__syncthreads();if(tid<step){bounds[0][tid]=min(bounds[0][tid],bounds[0][tid+step]);bounds[1][tid]=min(bounds[1][tid],bounds[1][tid+step]);bounds[2][tid]=max(bounds[2][tid],bounds[2][tid+step]);bounds[3][tid]=max(bounds[3][tid],bounds[3][tid+step]);}}
    if(!tid){atomicMin(extent,bounds[0][0]);atomicMin(extent+1,bounds[1][0]);atomicMax(extent+2,bounds[2][0]);atomicMax(extent+3,bounds[3][0]);}
}
extern "C" __global__ void mark_corners(const double *p,int n,const double *frame,const int *spec,const float *fused,unsigned char *used){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    const double *q=p+3*i;
    int x=(int)floor((q[0]*frame[0]+q[1]*frame[1]+q[2]*frame[2])/.05-spec[0]);
    int y=(int)floor((q[0]*frame[3]+q[1]*frame[4]+q[2]*frame[5])/.05-spec[1]);
    int s=y*spec[2]+x;
    for(int dy=0;dy<2;dy++)for(int dx=0;dx<2;dx++){
        int col=s+dy*spec[2]+dx;if(isnan(fused[spec[4]+col]))used[col]=1;
    }
}
