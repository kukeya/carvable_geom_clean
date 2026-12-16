#include "platform_distance.cu"
// Same cell ownership, trilinear gradient and mixed D0 field as SparseTrilinearD.
#define FIELD_ARGS const long long* keys,const long long* order,int nb,const float* values,const float* bases,double h,const double* tri,const double* fn,const double* vn,const double* en,const double* area,const int* orig,const double* lo,const double* hi,const int* left,const int* right,const int* begin,const int* count
#define FIELD_PASS keys,order,nb,values,bases,h,tri,fn,vn,en,area,orig,lo,hi,left,right,begin,count
__device__ double scalar(double3 pt,double3 &g,bool derivative,bool &ok,FIELD_ARGS){
 int cell[3];double f[3],xyz[3]={pt.x,pt.y,pt.z};int local[3];
 long long code=0;
 for(int a=0;a<3;a++){double u=xyz[a]/h;cell[a]=(int)floor(u);f[a]=u-cell[a];int block=(int)floor(cell[a]/16.);code=(code<<21)|(block+(1<<20));local[a]=cell[a]-16*block;}
 int l=0,r=nb;while(l<r){int m=(l+r)/2;if(keys[m]<code)l=m+1;else r=m;}
 bool pure=false,change=false;double iv=0,id=0,gv[3]={0},gd[3]={0};
 if(l<nb&&keys[l]==code){
   int offset=4913*order[l]+local[0]*289+local[1]*17+local[2];pure=true;
   for(int k=0;k<8;k++){
     int ix=offset+289*(k>>2)+17*((k>>1)&1)+(k&1);double v=values[ix],d=v-bases[ix];
     change|=d!=0;pure&=d<=-h;
     double w[3],sign[3];
     for(int j=0;j<3;j++){bool high=k&(4>>j);w[j]=high?f[j]:1.-f[j];sign[j]=high?1.:-1.;}
     double mass=w[0]*w[1]*w[2];iv+=mass*v;id+=mass*d;
     if(derivative)for(int j=0;j<3;j++){double dw=sign[j]*w[(j+1)%3]*w[(j+2)%3]/h;gv[j]+=dw*v;gd[j]+=dw*d;}
   }
 }
 if(pure){g=make_double3(gv[0],gv[1],gv[2]);return iv;}
 NearestResult hit=nearest_result(pt,tri,orig,lo,hi,left,right,begin,count);bool bad=hit.bad;
 double base=d_space_pseudonormal(pt,hit,tri,fn,vn,en,bad);
 if(bad||!isfinite(base)||(derivative&&fabs(base)<1e-9)){ok=false;return 0.;}
 double3 gb=derivative?mul3(sub3(pt,hit.closest),1./base):make_double3(0,0,0);
 if(!change){g=gb;return base;}
 double beta=fmin(1.,fmax(0.,-id/h)),mixed=(1.-beta)*(base+id)+beta*iv;
 if(mixed>base){g=gb;return base;}
 double bg[3]={gb.x,gb.y,gb.z},ans[3];
 for(int j=0;j<3;j++)ans[j]=(1.-beta)*(bg[j]+gd[j])+beta*gv[j]+(iv-base-id)*((id<0&&id>-h)?-gd[j]/h:0);
 g=make_double3(ans[0],ans[1],ans[2]);return mixed;
}
extern "C" __global__ void certified_roots(const double* seed,int n,double* feet,unsigned char* state,FIELD_ARGS){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;bool ok=true;double3 x=load3(seed+3*i),g;
 for(int j=0;j<5 && ok;j++){
    double d=scalar(x,g,true,ok,FIELD_PASS);
    x=sub3(x,mul3(g,fmin(h,fmax(-h,d))/fmax(dot3(g,g),1e-20)));
 }
 if(!ok){state[i]=2;return;}
 scalar(x,g,true,ok,FIELD_PASS);double3 ng=mul3(g,1.e-7/fmax(sqrt(dot3(g,g)),1e-20));
 double3 a=sub3(x,ng),b=add3(x,ng);
 double da=scalar(a,g,false,ok,FIELD_PASS),db=scalar(b,g,false,ok,FIELD_PASS);
 bool cross=da<=0 && db>=0;
 for(int j=0;j<5 && ok;j++){double3 m=mul3(add3(a,b),.5);if(scalar(m,g,false,ok,FIELD_PASS)<=0)a=m;else b=m;}
 x=mul3(add3(a,b),.5);feet[3*i]=x.x;feet[3*i+1]=x.y;feet[3*i+2]=x.z;state[i]=ok?(cross?1:0):2;
}
extern "C" __global__ void chart_rays(const double* starts,const double* ends,int n,double level,double* hits,unsigned char* state,FIELD_ARGS){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=4*n)return;int k=i/n,row=i%n;bool ok=true;double3 g;
 double3 leftpt=load3(starts+3*row),dir=sub3(load3(ends+3*row),leftpt);
 double3 a=add3(leftpt,mul3(dir,.25*k)),b=add3(leftpt,mul3(dir,.25*(k+1)));
 bool neg=scalar(a,g,false,ok,FIELD_PASS)<level,neg2=scalar(b,g,false,ok,FIELD_PASS)<level;
 if(neg==neg2 || !ok){state[i]=ok?0:2;return;}
 for(int j=0;j<16 && ok;j++){double3 m=mul3(add3(a,b),.5);if((scalar(m,g,false,ok,FIELD_PASS)<level)==neg)a=m;else b=m;}
 double3 x=mul3(add3(a,b),.5);hits[3*i]=x.x;hits[3*i+1]=x.y;hits[3*i+2]=x.z;state[i]=ok?1:2;
}
