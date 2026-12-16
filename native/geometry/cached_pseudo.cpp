// Signed Euclidean distance using cached feature pseudonormals for a closed,
// consistently oriented, embedded triangle surface (Baerentzen & Aanaes).
#include <igl/AABB.h>
#include <igl/per_face_normals.h>
#include <igl/per_vertex_normals.h>
#include <igl/per_edge_normals.h>
#include <igl/pseudonormal_test.h>
#include <Eigen/Core>
#include <cmath>
#include <cstdint>
#include <exception>
#include <string>
using VMatrix=Eigen::Matrix<double,Eigen::Dynamic,3>;
using FMatrix=Eigen::Matrix<int,Eigen::Dynamic,3>;
using Row=Eigen::Matrix<double,1,3>;
struct Query {
 VMatrix v;FMatrix f;VMatrix fn,vn,en;Eigen::MatrixXi edges;Eigen::VectorXi emap;
 igl::AABB<VMatrix,3> distance;
 Query(const double* vv,int nv,const int64_t* ff,int nf):v(nv,3),f(nf,3){
  for(int i=0;i<nv;++i)for(int j=0;j<3;++j)v(i,j)=vv[3*i+j];
  for(int i=0;i<nf;++i)for(int j=0;j<3;++j)f(i,j)=int(ff[3*i+j]);
  distance.init(v,f);
  igl::per_face_normals(v,f,fn);
  igl::per_vertex_normals(v,f,igl::PER_VERTEX_NORMALS_WEIGHTING_TYPE_ANGLE,fn,vn);
  igl::per_edge_normals(v,f,igl::PER_EDGE_NORMALS_WEIGHTING_TYPE_UNIFORM,fn,en,edges,emap);
 }
};
static thread_local std::string last_error;
extern "C" {
const char* cached_last_error(){return last_error.c_str();}
void* cached_create(const double* v,int nv,const int64_t* f,int nf){
 try{return new Query(v,nv,f,nf);}catch(const std::exception& e){last_error=e.what();return nullptr;}
}
void cached_destroy(void* q){delete static_cast<Query*>(q);}
int cached_signed(void* ptr,const double* pts,int n,double* out){
 try{
  auto& q=*static_cast<Query*>(ptr);
  #pragma omp parallel for schedule(static) num_threads(n>10000?32:8) if(n>1000)
  for(int i=0;i<n;++i){
   Row p(pts[3*i],pts[3*i+1],pts[3*i+2]),closest,normal;int face=-1;double sign;
   double dd=q.distance.squared_distance(q.v,q.f,p,face,closest);
   igl::pseudonormal_test(q.v,q.f,q.fn,q.vn,q.en,q.emap,p,face,closest,sign,normal);
   out[i]=sign*std::sqrt(dd);
  }
  return 0;
 }catch(const std::exception& e){last_error=e.what();return -1;}
}
}
