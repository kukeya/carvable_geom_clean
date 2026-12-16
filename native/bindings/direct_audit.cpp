#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Surface_mesh.h>
#include <CGAL/Polygon_mesh_processing/self_intersections.h>
#include <CGAL/Polygon_mesh_processing/orientation.h>
#include <tbb/global_control.h>
#include <tbb/task_arena.h>
#include <chrono>
#include <cstdint>
namespace py=pybind11;namespace PMP=CGAL::Polygon_mesh_processing;
using K=CGAL::Exact_predicates_inexact_constructions_kernel;
using Mesh=CGAL::Surface_mesh<K::Point_3>;
using Clock=std::chrono::steady_clock;
using V=py::array_t<double,py::array::c_style>;
using F=py::array_t<int64_t,py::array::c_style>;
double elapsed(Clock::time_point p){return std::chrono::duration<double>(Clock::now()-p).count();}
py::dict audit(const V& vertices,const F& faces,bool parallel,int threads){
 if(vertices.ndim()!=2||vertices.shape(1)!=3||faces.ndim()!=2||faces.shape(1)!=3)throw std::invalid_argument("Nx3 buffers required");
 if(threads!=8&&threads!=16)throw std::invalid_argument("same8/16thread audit budget required");
 auto started=Clock::now();auto v=vertices.unchecked<2>();auto f=faces.unchecked<2>();
 bool valid,closed,self,outward;double build,intersection;size_t nv,nf;
 {
  py::gil_scoped_release release;Mesh m;m.reserve(v.shape(0),3*faces.shape(0)/2,faces.shape(0));
  for(py::ssize_t i=0;i<v.shape(0);i++){
   for(int j=0;j<3;j++)if(!std::isfinite(v(i,j)))throw std::invalid_argument("nonfinite vertex");
   m.add_vertex(K::Point_3(v(i,0),v(i,1),v(i,2)));
  }
  for(py::ssize_t i=0;i<f.shape(0);i++){
   for(int j=0;j<3;j++)if(f(i,j)<0||f(i,j)>=v.shape(0))throw std::invalid_argument("face outside vertex buffer");
   if(m.add_face(Mesh::Vertex_index(f(i,0)),Mesh::Vertex_index(f(i,1)),Mesh::Vertex_index(f(i,2)))==Mesh::null_face())throw std::runtime_error("invalid polygon mesh rejected before audit");
  }
  build=elapsed(started);valid=CGAL::is_valid_polygon_mesh(m);closed=CGAL::is_closed(m);auto tick=Clock::now();
  if(parallel){tbb::global_control budget(tbb::global_control::max_allowed_parallelism,threads);tbb::task_arena arena(threads);self=arena.execute([&]{return PMP::does_self_intersect<CGAL::Parallel_tag>(m);});}
  else self=PMP::does_self_intersect<CGAL::Sequential_tag>(m);
  intersection=elapsed(tick);outward=closed&&PMP::is_outward_oriented(m);nv=m.number_of_vertices();nf=m.number_of_faces();
 }
 py::dict r;r["closed"]=closed;r["self_intersection"]=self;r["outward"]=outward;r["valid_polygon_mesh"]=valid;r["vertices"]=nv;r["faces"]=nf;
 r["geometry"]="same float64 values; direct buffer to original EPICK predicates";r["parse_seconds"]=0.;r["buffer_mesh_build_seconds"]=build;r["self_intersection_seconds"]=intersection;r["seconds"]=elapsed(started);r["parallel_audit"]=parallel;r["audit_threads"]=parallel?threads:1;return r;
}
PYBIND11_MODULE(_latency_geometry,m){m.def("audit_mesh",&audit,py::arg("vertices"),py::arg("faces"),py::arg("parallel")=true,py::arg("threads")=8);}
