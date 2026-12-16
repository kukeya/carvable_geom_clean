// Reference metric only. Never linked to the solver.
#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Surface_mesh.h>
#include <CGAL/Polygon_mesh_processing/distance.h>
#include <iostream>
#include <iomanip>
using Kernel=CGAL::Exact_predicates_inexact_constructions_kernel;
using Mesh=CGAL::Surface_mesh<Kernel::Point_3>;
using Vertex=Mesh::Vertex_index;
namespace PMP=CGAL::Polygon_mesh_processing;

Mesh get_mesh() {
    size_t nv,nf;
    if(!(std::cin>>nv>>nf)||!nv||!nf) throw std::runtime_error("bad counts");
    Mesh mesh;
    mesh.reserve(nv,nf*2,nf);
    for(size_t i=0;i<nv;++i){
        double x,y,z;
        if(!(std::cin>>x>>y>>z)) throw std::runtime_error("bad point");
        mesh.add_vertex({x,y,z});
    }
    for(size_t i=0;i<nf;++i){
        unsigned a,b,c;
        if(!(std::cin>>a>>b>>c)||std::max({a,b,c})>=nv) throw std::runtime_error("bad face");
        if(mesh.add_face(Vertex(a),Vertex(b),Vertex(c))==Mesh::null_face()) throw std::runtime_error("nonmanifold");
    }
    if(!CGAL::is_closed(mesh)) throw std::runtime_error("open");
    return mesh;
}
int main(){
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    Mesh a=get_mesh(), b=get_mesh();
    constexpr double epsilon=1e-6;
    auto from_a=PMP::bounded_error_Hausdorff_distance<CGAL::Sequential_tag>(a,b,epsilon);
    auto from_b=PMP::bounded_error_Hausdorff_distance<CGAL::Sequential_tag>(b,a,epsilon);
    std::cout<<std::setprecision(17)<<from_a<<" "<<from_b<<" "<<epsilon<<"\n";
}
