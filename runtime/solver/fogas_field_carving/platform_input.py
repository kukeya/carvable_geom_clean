import numpy as np
import igl

def _project_vertices(vertices, faces, query, z_m):
    """Project toward C0 on the nearest-feature normal; preserve face orientation."""
    start=vertices
    v=start.copy()
    # Follow the consistently oriented proxy normals. Choosing independent
    # nearest D facets at an offset medial axis can pull two adjacent vertices
    # to opposite sides of a crease and then freeze them at the fold gate.
    normals=igl.per_vertex_normals(v,faces)
    if np.einsum('ij,ij->',v[faces[:,0]]-v.mean(0),
                 np.cross(v[faces[:,1]]-v[faces[:,0]],v[faces[:,2]]-v[faces[:,0]])) < 0:
        normals=-normals
    value=query.field(v)
    # Cap vertices inside the exact cap already have zero residual. At its
    # perimeter project along the plane, preserving z exactly.
    floor=v[:,2]<=z_m+1e-6
    normals[floor,2]=0.
    normals/=np.maximum(np.linalg.norm(normals,axis=1)[:,None],1e-30)
    for _ in range(8):
        ids=np.flatnonzero(np.abs(value)>2e-8)
        if not len(ids):break
        sd,foot=query.query(v[ids],closest=True)
        grad=np.sign(sd)[:,None]*(v[ids]-foot)
        grad/=np.maximum(np.linalg.norm(grad,axis=1)[:,None],1e-30)
        cap=z_m-v[ids,2]>sd+query.radius
        grad[cap]=[0.,0.,-1.]
        slope=np.einsum('ij,ij->i',grad,normals[ids])
        step=np.clip(-value[ids]/np.maximum(slope,.25),-.25,.25)
        trial=v[ids]+step[:,None]*normals[ids]
        trial[:,2]=np.maximum(trial[:,2],z_m)
        after=query.field(trial)
        improve=np.abs(after)<np.abs(value[ids])-1e-13
        if not improve.any():break
        v[ids[improve]]=trial[improve]
        value[ids[improve]]=after[improve]
    faces=faces[np.any(np.any(v!=start,axis=1)[faces],axis=1)]
    old=start[faces]
    normal=np.cross(old[:,1]-old[:,0],old[:,2]-old[:,0])
    # Local line search prevents a face from flattening when a proxy facet
    # straddles a medial feature. A final incidence walk reverts any holdouts.
    for _ in range(10):
        tri=v[faces]
        new=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        bad=(np.einsum('ij,ij->i',new,normal)<=0.)&np.any(v[faces]!=old,axis=(1,2))
        if not bad.any():return v
        verts=np.unique(faces[bad]);v[verts]=(start[verts]+v[verts])*.5
    for _ in range(8):
        tri=v[faces]
        new=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        bad=(np.einsum('ij,ij->i',new,normal)<=0.)&np.any(v[faces]!=old,axis=(1,2))
        if not bad.any():return v
        verts=np.unique(faces[bad]);v[verts]=start[verts]
    return start.copy()


def _proxy_residuals(v,f,query,gap=.004):
    marked=np.empty(len(f),dtype=bool)
    under=above=0.
    for start in range(0,len(f),32000):
        sl=slice(start,start+32000)
        tri=v[f[sl]]
        probes=np.concatenate([tri.mean(1)]+[(tri[:,i]+tri[:,(i+1)%3])*.5 for i in range(3)])
        val=query.field(probes).reshape(4,-1)
        marked[sl]=(np.abs(val).max(axis=0)>gap)
        under=max(under,float(-val.min()))
        above=max(above,float(val.max()))
    return marked,dict(sample_count=4*len(f),max_underestimate_mm=under,max_exterior_mm=above,
                       faces_above_target=int(marked.sum()))


def _refine_faces(v,f,marked):
    nv=len(v)
    edges=np.stack([np.minimum(f,np.roll(f,-1,axis=1)),np.maximum(f,np.roll(f,-1,axis=1))],axis=2)
    keys=edges[:,:,0]*nv+edges[:,:,1]
    split=np.unique(keys[marked])
    rows=np.searchsorted(split,keys).clip(max=len(split)-1)
    active=keys==split[rows]
    midpoint=(v[split//nv]+v[split%nv])*.5
    mid=rows+nv
    groups=[f[~active.any(axis=1)]]
    num=active.sum(axis=1)
    for i in range(3):
        j,k=(i+1)%3,(i+2)%3
        for pair in (False,True):
            which=active[:,i] & (num==(2 if pair else 1))
            if pair:which&=active[:,j]
            a,b,c=f[which,i],f[which,j],f[which,k]
            m,n=mid[which,i],mid[which,j]
            children=([a,m,c],[m,b,c]) if not pair else ([m,b,n],[a,m,c],[m,n,c])
            groups.extend(np.column_stack(parts) for parts in children)
    all_split=num==3
    a,b,c=f[all_split].T
    m,n,o=mid[all_split].T
    groups.extend(np.column_stack(ch) for ch in ([a,m,o],[m,b,n],[o,n,c],[m,n,o]))
    return np.concatenate([v,midpoint]),np.concatenate(groups)


def project_proxy(v,f,query,z_m):
    from time import perf_counter
    start=perf_counter()
    _,before=_proxy_residuals(v,f,query)
    original=v
    v=_project_vertices(v,f,query,z_m)
    motion=np.linalg.norm(v-original,axis=1)
    history=[]
    best_v,best_f=original,f
    best_error=before
    best_score=max(before['max_underestimate_mm'],before['max_exterior_mm'])
    for attempt in range(6):
        marked,err=_proxy_residuals(v,f,query)
        history.append(dict(mesh_faces=len(f),**err))
        score=max(err['max_underestimate_mm'],err['max_exterior_mm'])
        if score <= best_score:
            best_v,best_f,best_error,best_score=v,f,history[-1],score
        if (len(history)>1 and score>best_score and
                history[-1]['faces_above_target']>=history[-2]['faces_above_target']):
            break
        if (not marked.any() or attempt==5 or perf_counter()-start>15. or
                len(f)+9*marked.sum()>2500000):
            break
        v,f=_refine_faces(v,f,marked)
        v=_project_vertices(v,f,query,z_m)
    return best_v,best_f,dict(mesh_faces=len(best_f),mesh_vertices=len(best_v),
                    initial_vertices_moved=int(np.count_nonzero(motion)),
                    max_initial_motion_mm=float(motion.max(initial=0.)),
                    before=before,after=best_error,refinement=history,
                    proxy_prepare_seconds=perf_counter()-start,
                    certified_uniform_error_mm=None)


