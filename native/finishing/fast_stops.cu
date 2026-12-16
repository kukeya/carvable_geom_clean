#include "stop_heights.cu"
// Appended after the fixed-platform FP64 projection/raster and exact D0 ray primitives.
extern "C" __global__ void mark_support(unsigned char *used,int nx,int ny,int ox,int oy,
        const int *origins,int side,int count){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=side*side*count)return;
    const int *o=origins+2*(i/(side*side));
    int j=i%(side*side),x=o[0]-ox+j%side,y=o[1]-oy+j/side;
    if(x>=0&&x<nx&&y>=0&&y<ny)used[y*nx+x]=1;
}
// The pixel support is an outward geometric bound, including sloping and
// vertical triangles. Each max-pyramid node stores the highest entire pixel.
extern "C" __global__ void fast_holder(const unsigned char *used,int count,int nx,int ox,int oy,
        const double *tree,int width,int levels,double x0,double y0,double pitch,
        double holder_radius,double length,double error,float *values){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
    if(!used[i])return;
    double x=(ox+i%nx)*pitch,y=(oy+i/nx)*pitch,enclosed;
    double top=raster_disk_upper(tree,width,levels,x0,y0,pitch,x,y,holder_radius,0.0,&enclosed);
    values[i]=isfinite(top)?nextafterf((float)(top-length+error+1.e-9),__int_as_float(0x7f800000)): (float)top;
}
extern "C" __global__ void fast_ball_and_floor(const unsigned char *used,int count,int nx,int ox,int oy,
        const double* vertices,const int *faces,const int *nodes,const double *bounds,double guard,
        const double *frame,double floor_z,double cap,const float *holder,float *ball,float *fused){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
    if(!used[i])return;
    double x=(ox+i%nx)*.05,y=(oy+i/nx)*.05;
    int stack[48],n=1;stack[0]=0;double top=-INFINITY;
    while(n){int idx=stack[--n];const double *b=bounds+5*idx;
        if(x<b[0]-guard||x>b[2]+guard||y<b[1]-guard||y>b[3]+guard||b[4]<top)continue;
        const int *node=nodes+4*idx;
        if(node[0]<0){for(int j=node[2];j<node[3];++j)top=fmax(top,ray_triangle_top(read_triangle(vertices,faces,j),x,y,guard));}
        else{int first=node[0],second=node[1];if(bounds[5*first+4]<bounds[5*second+4]){int t=first;first=second;second=t;}
             stack[n++]=second;stack[n++]=first;}}
    ball[i]=isfinite(top)?nextafterf((float)top,__int_as_float(0x7f800000)):(float)top;
    double s=fmax((double)ball[i],(double)holder[i]),base=x*frame[2]+y*frame[5];
    if(frame[8]>0.)s=fmax(s,(floor_z-base)/frame[8]);else if(base<floor_z)s=INFINITY;
    fused[i]=(float)fmax(-cap,fmin(cap,s));
}
extern "C" __global__ void active_max(const double *p,int count,const double *frames,const int *shapes,
      const float *values,int axes,double *best_out,int *axis_out,int *missing){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
    double x=p[3*i],y=p[3*i+1],z=p[3*i+2],best=-INFINITY;int win=-1;
    for(int a=0;a<axes;++a){const double *f=frames+9*a;const int *r=shapes+5*a;
        double fx=(x*f[0]+y*f[1]+z*f[2])/.05-r[0],fy=(x*f[3]+y*f[4]+z*f[5])/.05-r[1];
        int ix=(int)floor(fx),iy=(int)floor(fy);
        if(ix<0||iy<0||ix+1>=r[2]||iy+1>=r[3]){atomicExch(missing+a,1);continue;}
        fx-=ix;fy-=iy;const float *t=values+r[4]+iy*r[2]+ix;
        double s=(1.-fy)*((1.-fx)*t[0]+fx*t[1])+fy*((1.-fx)*t[r[2]]+fx*t[r[2]+1]);
        if(!isfinite(s)){atomicExch(missing+a,1);continue;}
        double score=x*f[6]+y*f[7]+z*f[8]-s;
        if(score>best){best=score;win=a;}}
    best_out[i]=best;axis_out[i]=win;
}

// A large projected triangle is cooperatively rasterized. For tiny triangles
// one lane is sufficient; sharing a face among hundreds of lanes avoids a
// serial pixel loop on box faces, the floor and large planar input facets.
extern "C" __global__ void raster_parallel(const double *v,const int *f,int faces,int lanes,int width,
       double x0,double y0,double pitch,double *zbuffer){
    int tid=blockIdx.x*blockDim.x+threadIdx.x,i=tid/lanes;
    if(i>=faces)return;
    Triangle t=read_triangle(v,f,i);
    int xlo=max(0,(int)floor((fmin(t.a.x,fmin(t.b.x,t.c.x))-x0)/pitch-1.e-10));
    int ylo=max(0,(int)floor((fmin(t.a.y,fmin(t.b.y,t.c.y))-y0)/pitch-1.e-10));
    int xhi=min(width-1,(int)floor((fmax(t.a.x,fmax(t.b.x,t.c.x))-x0)/pitch+1.e-10));
    int yhi=min(width-1,(int)floor((fmax(t.a.y,fmax(t.b.y,t.c.y))-y0)/pitch+1.e-10));
    int w=xhi-xlo+1,n=w*(yhi-ylo+1);
    double top=fmax(t.a.z,fmax(t.b.z,t.c.z))+1.e-10;
    for(int j=tid%lanes;j<n;j+=lanes){int x=xlo+j%w,y=ylo+j/w;
        double *dest=zbuffer+y*width+x;
        if(__longlong_as_double(atomicCAS((unsigned long long*)dest,0ull,0ull))>=top)continue;
        double l=x0+x*pitch,b=y0+y*pitch;
        double value=pixel_triangle(t,l,b,l+pitch,b+pitch);
        if(value>-INFINITY)atomic_max_double(dest,value);}
}

#include "stop_extensions.cuh"
