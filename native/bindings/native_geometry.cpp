#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <CGAL/Exact_predicates_exact_constructions_kernel.h>
#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Surface_mesh.h>
#include <CGAL/Polygon_mesh_processing/corefinement.h>
#include <CGAL/Polygon_mesh_processing/self_intersections.h>
#include <CGAL/Polygon_mesh_processing/orientation.h>
#include <CGAL/boost/graph/iterator.h>
#include <iomanip>
#include <sstream>
#include <chrono>
#include <vector>
#include <cmath>
#include <stdexcept>
#include <array>
#include <tbb/task_arena.h>
#include <tbb/global_control.h>

namespace py = pybind11;
namespace PMP = CGAL::Polygon_mesh_processing;
using ExactKernel = CGAL::Exact_predicates_exact_constructions_kernel;
using AuditKernel = CGAL::Exact_predicates_inexact_constructions_kernel;
using ExactMesh = CGAL::Surface_mesh<ExactKernel::Point_3>;
using AuditMesh = CGAL::Surface_mesh<AuditKernel::Point_3>;
using Vertices = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Faces = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;
using Clock = std::chrono::steady_clock;

// The previous path used np.savetxt(..., fmt="%.17g") and CGAL's OFF reader.
// Keep that reader, including its decimal-to-exact conversion, in memory.
// Constructing EPECK coordinates directly from a double can change semantics.
static std::string legacy_off(const Vertices& vertices, const Faces& faces) {
    if (vertices.ndim()!=2 || vertices.shape(1)!=3 || faces.ndim()!=2 || faces.shape(1)!=3)
        throw std::invalid_argument("vertices and faces must have shape (n,3)");
    auto v=vertices.unchecked<2>();auto f=faces.unchecked<2>();
    std::ostringstream out;out.imbue(std::locale::classic());
    out<<std::setprecision(17)<<"OFF\n"<<v.shape(0)<<" "<<f.shape(0)<<" 0\n";
    for (py::ssize_t i=0;i<v.shape(0);++i) {
        for (int j=0;j<3;++j) if (!std::isfinite(v(i,j))) throw std::invalid_argument("non-finite vertex");
        out<<v(i,0)<<" "<<v(i,1)<<" "<<v(i,2)<<"\n";
    }
    for (py::ssize_t i=0;i<f.shape(0);++i) {
        for (int j=0;j<3;++j) if (f(i,j)<0 || f(i,j)>=v.shape(0)) throw std::invalid_argument("face index outside vertex buffer");
        out<<"3 "<<f(i,0)<<" "<<f(i,1)<<" "<<f(i,2)<<"\n";
    }
    return out.str();
}

template<class Mesh> static Mesh parse_off(const std::string& off) {
    std::istringstream in(off);in.imbue(std::locale::classic());Mesh mesh;in>>mesh;
    if (!in || mesh.number_of_faces()==0) throw std::runtime_error("CGAL could not parse a nonempty triangle mesh");
    return mesh;
}

template<class Mesh> static bool self_intersection(const Mesh& mesh,bool parallel,int threads) {
    if(!parallel) return PMP::does_self_intersect<CGAL::Sequential_tag>(mesh);
    if(threads!=8 && threads!=16) throw std::invalid_argument("parallel audit threads must be 8 or 16");
    tbb::global_control limit(tbb::global_control::max_allowed_parallelism,threads);
    tbb::task_arena arena(threads);
    return arena.execute([&] {return PMP::does_self_intersect<CGAL::Parallel_tag>(mesh);});
}
struct Audit {bool closed, self, outward, valid;std::size_t vertices,faces;double self_seconds;bool parallel;int threads;};
static Audit audit_native(const AuditMesh& mesh,bool parallel=true,int threads=8) {
    const bool valid=CGAL::is_valid_polygon_mesh(mesh);
    const bool closed=CGAL::is_closed(mesh);
    const auto started=Clock::now();
    const bool self=self_intersection(mesh,parallel,threads);
    const double seconds=std::chrono::duration<double>(Clock::now()-started).count();
    const bool outward=closed && PMP::is_outward_oriented(mesh);
    return {closed,self,outward,valid,mesh.number_of_vertices(),mesh.number_of_faces(),seconds,parallel,parallel?threads:1};
}
static py::dict audit_dict(const Audit& a) {
    py::dict out;out["closed"]=a.closed;out["self_intersection"]=a.self;
    out["outward"]=a.outward;out["valid_polygon_mesh"]=a.valid;
    out["vertices"]=a.vertices;out["faces"]=a.faces;
    out["geometry"]= "float64 OFF roundtrip equivalent";
    out["self_intersection_seconds"]=a.self_seconds;out["parallel_audit"]=a.parallel;
    out["audit_threads"]=a.threads;return out;
}
static py::dict audit_mesh(const Vertices& vertices,const Faces& faces,bool parallel=true,int threads=8) {
    const auto started=Clock::now();const auto off=legacy_off(vertices,faces);Audit result;
    double parse_seconds=0;
    {py::gil_scoped_release release;const auto tp=Clock::now();auto mesh=parse_off<AuditMesh>(off);
        parse_seconds=std::chrono::duration<double>(Clock::now()-tp).count();result=audit_native(mesh,parallel,threads);}
    auto report=audit_dict(result);report["parse_seconds"]=parse_seconds;
    report["seconds"]=std::chrono::duration<double>(Clock::now()-started).count();return report;
}

class InitialUnion {
    const std::string initial_off_;
    const ExactMesh initial_;
    static ExactMesh build_initial(const std::string& off) {
        ExactMesh initial;
        {py::gil_scoped_release release;initial=parse_off<ExactMesh>(off);
            if (!CGAL::is_closed(initial)) throw std::runtime_error("immutable initial mesh is not closed");}
        return initial;
    }
public:
    InitialUnion(const Vertices& vertices,const Faces& faces):initial_off_(legacy_off(vertices,faces)),initial_(build_initial(initial_off_)) {}
    py::tuple unite(const Vertices& vertices,const Faces& faces,bool parallel=true,int threads=8,bool initial_before_proposal=true,bool reparse_initial=false) const {
        const auto begin=Clock::now();const auto input_off=legacy_off(vertices,faces);
        std::vector<double> out_vertices;std::vector<std::int64_t> out_faces;
        Audit audit;double boolean_seconds=0,audit_seconds=0,exact_audit_seconds=0;
        {
            py::gil_scoped_release release;
            // corefine mutates both inputs. Never expose or modify initial_.
            // CGAL's corefinement implementation orders several internal maps
            // by the relative addresses of its two input mesh objects. Keep
            // that relation explicit instead of depending on compiler stack
            // layout (main() and a pybind method can otherwise enumerate the
            // same geometric output differently).
            std::array<ExactMesh,3> meshes;
            ExactMesh& a=meshes[initial_before_proposal?0:1];
            ExactMesh& b=meshes[initial_before_proposal?1:0];
            ExactMesh& result=meshes[2];
            if(reparse_initial) a=parse_off<ExactMesh>(initial_off_);
            else a=initial_;
            b=parse_off<ExactMesh>(input_off);
            if (!CGAL::is_closed(a)||!CGAL::is_closed(b)) throw std::runtime_error("union inputs must be closed");
            const auto tb=Clock::now();bool ok=PMP::corefine_and_compute_union(a,b,result);
            boolean_seconds=std::chrono::duration<double>(Clock::now()-tb).count();
            const auto te=Clock::now();
            if (!ok||!CGAL::is_closed(result)||self_intersection(result,parallel,threads)) throw std::runtime_error("exact initial-material union failed");
            exact_audit_seconds=std::chrono::duration<double>(Clock::now()-te).count();
            result.collect_garbage();
            out_vertices.reserve(result.number_of_vertices()*3);out_faces.reserve(result.number_of_faces()*3);
            // Keep exactly the previous union_initial.cpp enumeration and
            // double conversion. %.17g output parses back to these doubles.
            std::ostringstream rounded;rounded.imbue(std::locale::classic());rounded<<std::setprecision(17);
            rounded<<"OFF\n"<<result.number_of_vertices()<<" "<<result.number_of_faces()<<" 0\n";
            for(auto v:result.vertices()) {const auto& p=result.point(v);
                const double x=CGAL::to_double(p.x()),y=CGAL::to_double(p.y()),z=CGAL::to_double(p.z());
                out_vertices.insert(out_vertices.end(),{x,y,z});rounded<<x<<" "<<y<<" "<<z<<"\n";
            }
            for(auto f:result.faces()) {
                std::vector<std::int64_t> ids;
                for(auto v:CGAL::vertices_around_face(result.halfedge(f),result)) ids.push_back(v.idx());
                if(ids.size()!=3)throw std::runtime_error("union result contains a nontriangle face");
                out_faces.insert(out_faces.end(),ids.begin(),ids.end());rounded<<"3 "<<ids[0]<<" "<<ids[1]<<" "<<ids[2]<<"\n";
            }
            // Audit the rounded double consumer, not only exact intermediates.
            const auto ta=Clock::now();audit=audit_native(parse_off<AuditMesh>(rounded.str()),parallel,threads);
            audit_seconds=std::chrono::duration<double>(Clock::now()-ta).count();
            if(!audit.closed || audit.self || !audit.valid || !audit.outward) throw std::runtime_error("rounded float64 union result failed closed/self-intersection/orientation audit");
        }
        py::array_t<double> v({static_cast<py::ssize_t>(out_vertices.size()/3),py::ssize_t(3)});
        py::array_t<std::int64_t> f({static_cast<py::ssize_t>(out_faces.size()/3),py::ssize_t(3)});
        std::copy(out_vertices.begin(),out_vertices.end(),v.mutable_data());std::copy(out_faces.begin(),out_faces.end(),f.mutable_data());
        py::dict report;report["status"]="EXACT_PREDICATE_CONSTRUCTION_UNION";
        report["vertices"]=v.shape(0);report["faces"]=f.shape(0);report["audit"]=audit_dict(audit);
        report["input_semantics"]="in-memory %.17g OFF stream to CGAL EPECK";
        report["initial_mesh_cached"]=true;report["initial_mesh_copied_before_corefine"]=true;
        report["mesh_file_io"]=false;report["boolean_seconds"]=boolean_seconds;report["rounded_audit_seconds"]=audit_seconds;
        report["exact_audit_seconds"]=exact_audit_seconds;report["parallel_audits"]=parallel;
        report["audit_threads"]=parallel?threads:1;
        report["initial_mesh_address_precedes_proposal"]=initial_before_proposal;
        report["diagnostic_reparse_initial"]=reparse_initial;
        report["seconds"]=std::chrono::duration<double>(Clock::now()-begin).count();
        return py::make_tuple(v,f,report);
    }
};

PYBIND11_MODULE(_native_geometry,m) {
    m.doc()="In-memory CGAL geometry with the legacy OFF parsing semantics";
    m.def("audit_mesh",&audit_mesh,py::arg("vertices"),py::arg("faces"),py::arg("parallel")=true,py::arg("threads")=8);
    m.def("legacy_off_text",&legacy_off);
    py::class_<InitialUnion>(m,"InitialUnion").def(py::init<const Vertices&,const Faces&>()).def("union",&InitialUnion::unite,
        py::arg("vertices"),py::arg("faces"),py::arg("parallel")=true,py::arg("threads")=8,
        py::arg("initial_before_proposal")=true,py::arg("reparse_initial")=false);
}
