"""Existing Voronoi/Lloyd-style sampling on the current clipped C256 mesh."""
import time
import numpy as np
from scipy.spatial import cKDTree
from clip_surface import clip_above
import voronoi_core as core


def sample_mesh(mesh,count,seed,min_z,*,radius=1/30,relaxation_iters=8,
                candidate_multiplier=8,coverage_count=200000):
    started=time.perf_counter()
    v,f,owners=clip_above(mesh.vertices,mesh.faces,float(min_z))
    if not len(f):raise ValueError('empty open surface above the floor band')
    area=core._triangle_areas(v,f);normals=core._face_normals(v,f)
    clipped=core.o3d.geometry.TriangleMesh(core.o3d.utility.Vector3dVector(v),
                                        core.o3d.utility.Vector3iVector(f))
    project=core._make_open3d_projector(clipped,normals)
    rng=np.random.default_rng(int(seed)+1);repairs=[0]
    # Same constrained-projection mechanism as the original sample_nonbase.
    # Coordinates remain in memory instead of an eight-decimal NOFF round trip.
    def eligible_random(n):
        p,face,_=core._sample_surface_by_area(v,f,area,n,rng)
        for _ in range(20):
            bad=p[:,2]<=min_z
            if not bad.any():return p,face
            p[bad],face[bad],_=core._sample_surface_by_area(v,f,area,int(bad.sum()),rng)
        raise RuntimeError('could not place sites above the existing floor band')
    def constrained_project(query):
        p,face=project(query);bad=p[:,2]<=min_z
        if bad.any():
            repairs[0]+=int(bad.sum())
            p[bad],face[bad]=eligible_random(int(bad.sum()))
        return p,face
    p,n,report=core.sample_triangle_mesh_voronoi_relaxation_with_normals(v,f,
        target_count=int(count),max_count=int(count),cutter_radius=radius,
        relaxation_iters=relaxation_iters,candidate_multiplier=candidate_multiplier,
        seed=int(seed),coverage_audit=True,coverage_sample_count=coverage_count,
        refine_max_points=0,project_fn=constrained_project)
    bad=p[:,2]<=min_z
    if bad.any():p[bad],ids=eligible_random(int(bad.sum()));n[bad]=normals[ids]
    if len(p)!=count:raise RuntimeError('Voronoi sampler changed the fixed collision quota')
    _,face=project(p);original_faces=owners[face]
    audit,_,_=core._sample_surface_by_area(v,f,area,int(coverage_count),
                                         np.random.default_rng(int(seed)+2))
    distance,_=cKDTree(p).query(audit,k=1,workers=2)
    report.update(count=len(p),method='preserved Voronoi relaxation on current C256',
        no_history=True,refine_max_points=0,coverage_points_enter_collision=False,
        coverage_final_p99=float(np.quantile(distance,.99)),
        coverage_final_max=float(distance.max()),
        boundary_reseed_count=repairs[0],floor_exclusion_cut=float(min_z),
        floor_surface_clipped_without_cap=True,
        normal_source='current mesh face; D mapping supplies the subsequent construction normal',
        noff_quantization=False,seconds=time.perf_counter()-started)
    return p,original_faces,report
