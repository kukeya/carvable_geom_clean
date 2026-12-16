#include <CGAL/Exact_predicates_exact_constructions_kernel.h>
#include <CGAL/Surface_mesh.h>
#include <CGAL/Polygon_mesh_processing/corefinement.h>
#include <CGAL/Polygon_mesh_processing/self_intersections.h>
#include <CGAL/boost/graph/iterator.h>
#include <tbb/global_control.h>
#include <tbb/task_arena.h>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <chrono>
#include <vector>
#include <cstdint>
using K=CGAL::Exact_predicates_exact_constructions_kernel;
using Mesh=CGAL::Surface_mesh<K::Point_3>;
namespace PMP=CGAL::Polygon_mesh_processing;
using Clock=std::chrono::steady_clock;
static double elapsed(Clock::time_point t) {return std::chrono::duration<double>(Clock::now()-t).count();}
int main(int argc,char**argv){
 if(argc<4)return 2;
 const bool parallel=argc>4 && std::string(argv[4])=="parallel";
 const bool binary=argc>5 && std::string(argv[5])=="binary";
 const auto start=Clock::now();auto t=start;
 Mesh a,b,result;std::ifstream ia(argv[1]),ib(argv[2]);ia>>a;ib>>b;
 const double parse=elapsed(t);
 if(!ia||!ib||!CGAL::is_closed(a)||!CGAL::is_closed(b))return 3;
 t=Clock::now();bool ok=PMP::corefine_and_compute_union(a,b,result);const double boolean=elapsed(t);
 t=Clock::now();bool self=false;
 if(parallel){tbb::global_control limit(tbb::global_control::max_allowed_parallelism,8);tbb::task_arena arena(8);self=arena.execute([&]{return PMP::does_self_intersect<CGAL::Parallel_tag>(result);});}
 else self=PMP::does_self_intersect(result);
 const double audit=elapsed(t);
 if(!ok||!CGAL::is_closed(result)||self)return 4;
 t=Clock::now();result.collect_garbage();std::ofstream out(argv[3],std::ios::binary);out<<std::setprecision(17);
 if(binary){const std::uint64_t n=result.number_of_vertices(),m=result.number_of_faces();out.write((const char*)&n,8);out.write((const char*)&m,8);}
 else out<<"OFF\n"<<result.number_of_vertices()<<" "<<result.number_of_faces()<<" 0\n";
 for(auto v:result.vertices()){const auto&p=result.point(v);double values[]={CGAL::to_double(p.x()),CGAL::to_double(p.y()),CGAL::to_double(p.z())};
  if(binary)out.write((const char*)values,sizeof(values));else out<<values[0]<<" "<<values[1]<<" "<<values[2]<<"\n";}
 for(auto f:result.faces()){
  std::vector<std::uint64_t> ids;for(auto v:CGAL::vertices_around_face(result.halfedge(f),result))ids.push_back(v.idx());
  if(ids.size()!=3)return 5;if(binary)out.write((const char*)ids.data(),24);else out<<"3 "<<ids[0]<<" "<<ids[1]<<" "<<ids[2]<<"\n";
 }
 out.close();const double output=elapsed(t);
 std::cout<<std::setprecision(9)<<"{\"status\":\"EXACT_PREDICATE_CONSTRUCTION_UNION\",\"vertices\":"<<result.number_of_vertices()<<",\"faces\":"<<result.number_of_faces()<<",\"parse_seconds\":"<<parse<<",\"corefine_seconds\":"<<boolean<<",\"exact_audit_seconds\":"<<audit<<",\"output_seconds\":"<<output<<",\"seconds\":"<<elapsed(start)<<",\"parallel\":"<<(parallel?"true":"false")<<",\"binary\":"<<(binary?"true":"false")<<"}\n";
}
