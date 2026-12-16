"""Direct fVDB proposal with bounded geometry reconstruction. No surface audit."""
import time
from pathlib import Path
import numpy as np,trimesh
def install(original,client):
    from construction_state import ContinuousClosingState
    from implicit_collision import ImplicitClosingOracle
    from exact_cleanup import clean
    from experiments.manufacturing_defaults import load_defaults
    from band_cache import BandCache
    cfg=load_defaults();R=cfg['radius_mm']*cfg['scale'];h=2/255;width=(int(np.ceil(2*R/h))+2)*h
    def close(current,raw,oracle,folder,progress=None,**kwargs):
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);start=time.perf_counter();timing={};report=dict(implementation='isolated_fvdb256_rband_corrected_bounded_D_cache_v1',accepted=False,surface_validation='NOT_EVALUATED',exact_boolean=False,field='fVDB RK3 redistance + fixed initialD0 node min + preserve discrete interface',geometry='True C=max(sd_D+R,floor-z); censored far-node intervals are not physical geometry')
        def stage(label):
            report.update(status=label,seconds=time.perf_counter()-start,timing=timing);original.dump(folder/'closing.json',report)
            if progress:progress(label,report)
        tick=time.perf_counter();delta=np.asarray(raw-current,np.float32);value=oracle.cache.values+R
        if oracle.floor_z is not None:value=np.maximum(value,oracle.floor_z-(-1+np.arange(256)*h)[None,None,:])
        value=np.clip(value+delta,-width,width).astype(np.float32);timing['proposal_prepare']=time.perf_counter()-tick;stage('FVDB')
        tick=time.perf_counter();v,f,info=client.request(value);timing['field_worker_roundtrip']=time.perf_counter()-tick;report['field_worker']=info;report['r_band_offset_correction']=info['r_band_offset_correction'];report['worker_initialization']=client.ready;stage('BOUNDED_GEOMETRY')
        tick=time.perf_counter();mesh,report['exact_duplicate_cleanup']=clean(trimesh.Trimesh(v,f,process=False));state=ContinuousClosingState((mesh.vertices,mesh.faces),R,scale=cfg['scale'],backend='gpu');new=ImplicitClosingOracle(state,floor_z=oracle.floor_z);timing['state_build']=time.perf_counter()-tick
        tick=time.perf_counter();new.cache=BandCache(new,4*h);new.cache.complete();phi=(new.cache.values+R).astype(np.float32)
        if oracle.floor_z is not None:phi=np.maximum(phi,np.asarray(oracle.floor_z-(-1+np.arange(256)*h),np.float32)[None,None,:])
        timing['bounded_cache']=time.perf_counter()-tick;report['cache']=new.cache.certificate;report['D']=dict(vertices=len(state.V),faces=len(state.F));stage('FVDB_COMPLETE');return state,new,phi,report
    original.close_proposal=close
