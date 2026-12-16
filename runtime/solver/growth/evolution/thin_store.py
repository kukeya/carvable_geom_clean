"""Per-round point/pose views; sparse restart arrays at start and terminal."""
import hashlib,json,time
from pathlib import Path
import numpy as np
from array_bundle import write_bundle,encode_censored,bitwise_equal,derive_phi
CONTEXT={};MESHES={}
def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,default=lambda x:x.item()if isinstance(x,np.generic)else x.tolist()if isinstance(x,np.ndarray)else str(x)));tmp.replace(path)
def install_observation_output(original,out,info):
    import complete_observe,cupy as cp
    from tool_geometry import ToolGeometry
    from experiments.manufacturing_defaults import load_defaults
    cfg=load_defaults();axes=ToolGeometry().directions.copy();CONTEXT.update(out=Path(out),info=info,axes=axes,defaults=cfg)
    dump(Path(out)/'tool.json',dict(radius_mm=cfg['radius_mm'],tool_length_mm=cfg['tool_length_mm'],holder_radius_mm=cfg['holder_outer_radius_mm'],scale=cfg['scale'],axes=axes.tolist(),direction_sha256=cfg['direction_binary_sha256']))
    def publish(mesh,obs,report,number):MESHES[number]=mesh
    complete_observe._publish=publish
    def order(points,centres,axes):
        delta=np.asarray(centres-points,np.float64)
        directions=getattr(complete_observe,'session_axes',None)
        if directions is None:directions=cp.asarray(axes)
        result=np.empty((len(delta),len(axes)),np.int32)
        for start in range(0,len(delta),2048):
            end=min(len(delta),start+2048)
            scores=-(cp.asarray(delta[start:end])@directions.T)
            result[start:end]=cp.asnumpy(cp.argsort(scores,axis=1).astype(cp.int32))
        return result
    complete_observe.candidate_order=order
    previous=original.initialize
    def initialize(*args,**kw):
        result=previous(*args,**kw);result['oracle'].cache.device_values=cp.asarray(result['oracle'].cache.values);return result
    original.initialize=initialize
class ThinStore:
    def __init__(self,root,policy=None):
        self.root=Path(root);self.out=CONTEXT['out'];self.work=Path(root).parents[1];self.done={};self.last_restart=None
        for name in ['views','frames','restart']: (self.out/name).mkdir(exist_ok=True)
    def commit(self,number,state,oracle,phi,memory,obs,metadata,reason=None):
        started=time.perf_counter();view=self.out/'views'/('round_%06d'%number)
        if number not in self.done:
            mesh=MESHES.pop(number);model='frames/C_%03d.ply'%number;mesh.export(self.out/model);bad=obs['unreachable_mask'];unknown=obs['uncertain_mask'];ids=np.flatnonzero(bad).astype(np.uint32);validaxis=np.full(len(bad),65535,np.uint16);validaxis[~bad]=obs['best_direction'][~bad].astype(np.uint16);failed=np.full(len(ids),65535,np.uint16);known=obs['confirmed_unreachable_mask'][ids]&(obs['tested_directions'][ids]==401);selected=ids[known]
            if len(selected):failed[known]=np.argmax((obs['witnesses'][selected]-obs['points'][selected])@CONTEXT['axes'].T,axis=1).astype(np.uint16)
            arrays=dict(points=obs['points'],centres=obs['witnesses'],status=np.where(unknown,2,np.where(bad,1,0)).astype(np.uint8),valid_axis=validaxis,tested=obs['tested_directions'].astype(np.uint16),bad_ids=ids,failed_axis=failed)
            base=obs['base_shadow_mask']
            arrays['base_shadow_mask']=base.astype('u1')
            write_bundle(view,arrays,dict(round=number,point_count=len(bad),bad=int(bad.sum()),unknown=int(unknown.sum()),model=model,tool='tool.json',failed_pose='Known blocked diagnostic candidate from confirmed all401 failure; not a valid machining pose',blocker_witness_available=False,extra_collision_checks=0,geometry_and_observation_round=number,model_count=int((~base).sum()),base_count=int(base.sum()),model_bad=int((bad&~base).sum()),base_bad=int((bad&base).sum())))
            self.done[number]=dict(round=number,view=str(view.with_suffix('.json').relative_to(self.out)),model=model,bad=int(bad.sum()),unknown=int(unknown.sum()),model_bad=int((bad&~base).sum()),base_bad=int((bad&base).sum()),model_count=int((~base).sum()),base_count=int(base.sum()),bytes=sum(view.with_suffix(x).stat().st_size for x in ['.bin','.json'])+(self.out/model).stat().st_size)
            dump(self.out/'frames.json',list(self.done.values()))
        storage=dict(round=number,view=self.done[number],sparse_restart=False,accepted_for_production=False)
        if number >= 0:
            target=self.out/'restart'/('iter_%06d'%number)
            if not target.with_suffix('.json').exists():
                ids=np.flatnonzero((memory.load!=0)|(memory.bad!=0)|(memory.known!=0)).astype(np.uint32);arrays=dict(memory_indices=ids,**{'memory_'+n:getattr(memory,n).ravel()[ids]for n in ['load','bad','known']});arrays.update({'observation_'+k:v for k,v in obs.items()});cache_info=getattr(oracle.cache,'certificate',None)
                spec=dict(schema='FVDB_FROM_ZERO_PRIVATE_RESTART_DATA_V1',accepted=False,metadata=metadata,reason=reason,source_seed=CONTEXT['info']['source_seed'],memory=dict(shape=list(phi.shape),h=memory.h,origin=memory.origin.tolist(),budget=memory.budget,gain=memory.gain,band=memory.band),cache=cache_info,production_resume_forbidden=True)
                if number:
                    arrays.update(D_vertices=state.V,D_faces=state.F);fields,field_spec=encode_censored(oracle.cache.values,oracle.cache.cap);arrays.update(fields);spec['cache_spec']=field_spec
                    # Preserve any non-derived control values sparsely.
                    reconstructed=derive_phi(oracle.cache.values,state.Rclose,oracle.floor_z,memory.h);changed=np.flatnonzero(phi.ravel().view(np.uint32)!=reconstructed.ravel().view(np.uint32)).astype(np.uint32);arrays.update(phi_correction_indices=changed,phi_correction_values=phi.ravel()[changed]);spec['phi_derivation']=dict(radius=state.Rclose,floor_z=oracle.floor_z,h=memory.h)
                else:spec['initial_state']='Immutable seed/state,seed/exact_nodal256,seed/sdf_grid; zero memory; fresh observation included'
                write_bundle(target,arrays,spec)
            self.last_restart=target.with_suffix('.json');storage.update(sparse_restart=True,path=str(self.last_restart))
        storage['seconds']=time.perf_counter()-started;return storage
    def latest_path(self,verify=True):
        if self.last_restart is None:raise FileNotFoundError('No restart data yet')
        return self.last_restart
    def load_latest(self,**kw):
        from restore import load
        return load(CONTEXT['info']['restart_source'])
