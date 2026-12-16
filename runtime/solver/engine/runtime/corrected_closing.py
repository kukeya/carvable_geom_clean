"""Uniform256 source edge-root correction, with the original erosion contract.

This reduces source reconstruction bias. It does not claim zero drift.
The current continuous C plus the grid delta defines every edge-root query.
"""
from pathlib import Path
import sys,time,threading,importlib.util
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import numpy as np
import trimesh
from sdf_native.state_geometry import GridState
from extract_edges import extract_with_edges

_spec=importlib.util.spec_from_file_location('corrected256_internal_closing',HERE/'trial_closing.py')
_operator=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_operator)
_lock=threading.RLock()


def close_proposal(current_phi,raw_phi,current_oracle,folder,progress=None,*,overlap_sign_build=True):
    delta=GridState(np.asarray(raw_phi-current_phi,np.float32),[-1]*3,[1]*3)
    metrics={};steps=12
    def extract(values,*,spacing,level,minimum=-1.):
        started=time.perf_counter()
        mesh,low,high=extract_with_edges(values,spacing=spacing,level=level,minimum=minimum)
        def world(ids):return minimum+np.column_stack(np.unravel_index(ids,values.shape))*spacing
        a=world(low);b=world(high);left=np.zeros(len(a));right=np.ones(len(a));negative=np.empty(len(a),bool);chunk=65536
        def value(p):return current_oracle.phi(p)+delta.sample(p)-level
        unresolved=0
        for begin in range(0,len(a),chunk):
            ids=slice(begin,begin+chunk);va=value(a[ids]);vb=value(b[ids]);negative[ids]=va<0
            unresolved+=int((~(((va<=0)&(vb>=0))|((vb<=0)&(va>=0)))).sum())
        if unresolved:raise RuntimeError('unbracketed true-field source edges '+str(unresolved))
        for _ in range(steps):
            middle=(left+right)/2
            for begin in range(0,len(a),chunk):
                ids=slice(begin,begin+chunk);v=value(a[ids]+middle[ids,None]*(b[ids]-a[ids]));same=(v<0)==negative[ids]
                left[ids]=np.where(same,middle[ids],left[ids]);right[ids]=np.where(same,right[ids],middle[ids])
        vertex=a+((left+right)/2)[:,None]*(b-a)
        metrics.update(method='true continuous C plus Q1 delta; fixed original grid-edge roots',
            vertices=len(vertex),faces=len(mesh.faces),new_vertices=0,local_refinement=False,
            steps=steps,unresolved_brackets=unresolved,seconds=time.perf_counter()-started,
            max_edge_bracket_mm=float(np.linalg.norm(b-a,axis=1).max()*30/(2**steps)))
        return trimesh.Trimesh(vertex,mesh.faces,process=False)
    with _lock:
        previous=_operator.extract_tetrahedra;_operator.extract_tetrahedra=extract
        _operator.FINE_N=256;_operator.HF=2/255
        try:state,oracle,phi,report=_operator.close_proposal(current_phi,raw_phi,current_oracle,folder,progress=progress,overlap_sign_build=overlap_sign_build)
        finally:_operator.extract_tetrahedra=previous
    report['source_root_correction']=metrics
    report['claim']='reconstruction bias reduced; zero-update drift remains measured, not solved'
    _operator.dump(Path(folder)/'closing.json',report)
    return state,oracle,phi,report
