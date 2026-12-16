#include <omp.h>
// The same exact hierarchical winding-number implementation and arithmetic
// as cached_signed.cpp, without its redundant nearest-distance query.
#include <igl/WindingNumberAABB.h>
#include <Eigen/Core>
#include <cstdint>
#include <exception>
#include <string>

using VMatrix=Eigen::Matrix<double,Eigen::Dynamic,3>;
using FMatrix=Eigen::Matrix<int,Eigen::Dynamic,3>;
using Row=Eigen::Matrix<double,1,3>;
struct WindingQuery {
 VMatrix v;FMatrix f;igl::WindingNumberAABB<double,int> winding;
 WindingQuery(const double* vv,int nv,const int64_t* ff,int nf):v(nv,3),f(nf,3){
  for(int i=0;i<nv;++i)for(int j=0;j<3;++j)v(i,j)=vv[3*i+j];
  for(int i=0;i<nf;++i)for(int j=0;j<3;++j)f(i,j)=int(ff[3*i+j]);
  winding.set_mesh(v,f);
  #pragma omp parallel num_threads(8)
  {
   #pragma omp single
   winding.grow();
  }
 }
};
static thread_local std::string last_error;
extern "C" {
 const char* winding_last_error(){return last_error.c_str();}
 void* winding_create(const double* v,int nv,const int64_t* f,int nf){
  try{return new WindingQuery(v,nv,f,nf);}catch(const std::exception& e){last_error=e.what();return nullptr;}
 }
 void winding_destroy(void* q){delete static_cast<WindingQuery*>(q);}
 int winding_values(void* ptr,const double* pts,int n,double* out){
  try{
   auto& q=*static_cast<WindingQuery*>(ptr);
   #pragma omp parallel for schedule(static) num_threads(n>10000?32:8) if(n>1000)
   for(int i=0;i<n;++i){
    Row p(pts[3*i],pts[3*i+1],pts[3*i+2]);
    out[i]=q.winding.winding_number(p.transpose());
   }
   return 0;
  }catch(const std::exception& e){last_error=e.what();return -1;}
 }
}
