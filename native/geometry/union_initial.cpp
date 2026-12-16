#include <CGAL/Exact_predicates_exact_constructions_kernel.h>
#include <CGAL/Surface_mesh.h>
#include <CGAL/Polygon_mesh_processing/corefinement.h>
#include <CGAL/Polygon_mesh_processing/self_intersections.h>
#include <CGAL/boost/graph/iterator.h>
#include <fstream>
#include <iostream>
#include <iomanip>
using K=CGAL::Exact_predicates_exact_constructions_kernel;
using Mesh=CGAL::Surface_mesh<K::Point_3>;
namespace PMP=CGAL::Polygon_mesh_processing;
int main(int argc,char**argv){
 if(argc!=4)return 2;
 Mesh a,b,result;std::ifstream ia(argv[1]),ib(argv[2]);ia>>a;ib>>b;
 if(!ia||!ib||!CGAL::is_closed(a)||!CGAL::is_closed(b))return 3;
 bool ok=PMP::corefine_and_compute_union(a,b,result);
 if(!ok||!CGAL::is_closed(result)||PMP::does_self_intersect(result))return 4;
 result.collect_garbage();std::ofstream out(argv[3]);out<<std::setprecision(17);
 out<<"OFF\n"<<result.number_of_vertices()<<" "<<result.number_of_faces()<<" 0\n";
 for(auto v:result.vertices()){const auto&p=result.point(v);out<<CGAL::to_double(p.x())<<" "<<CGAL::to_double(p.y())<<" "<<CGAL::to_double(p.z())<<"\n";}
 for(auto f:result.faces()){
  std::vector<std::size_t> ids;for(auto v:CGAL::vertices_around_face(result.halfedge(f),result))ids.push_back(v.idx());
  if(ids.size()!=3)return 5;out<<"3 "<<ids[0]<<" "<<ids[1]<<" "<<ids[2]<<"\n";
 }
 out.close();std::cout<<"{\"status\":\"EXACT_PREDICATE_CONSTRUCTION_UNION\",\"vertices\":"<<result.number_of_vertices()<<",\"faces\":"<<result.number_of_faces()<<"}\n";
}
