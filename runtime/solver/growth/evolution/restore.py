"""Restore the explicit experimental censored-cache schema, not exact cache."""
from pathlib import Path
import numpy as np,cupy as cp
from array_bundle import read_bundle,decode_censored,derive_phi
def load(stem):
    from construction_state import ContinuousClosingState
    from implicit_collision import ImplicitClosingOracle
    from region_control import EulerianMemory
    from band_cache import BandCache
    record,a=read_bundle(stem);s=record['metadata'];m=s['memory'];d=s['phi_derivation'];state=ContinuousClosingState((a['D_vertices'],a['D_faces']),d['radius'],scale=s['metadata']['config']['tool']['scale'],backend='gpu');oracle=ImplicitClosingOracle(state,floor_z=d['floor_z']);oracle.cache=BandCache(oracle,m['band']);oracle.cache.cap=s['cache_spec']['cap'];oracle.cache.values[:]=decode_censored(a,s['cache_spec']);oracle.cache.certificate=s['cache'];oracle.cache.device_values=cp.asarray(oracle.cache.values);phi=derive_phi(oracle.cache.values,d['radius'],d['floor_z'],d['h']);phi.ravel()[a['phi_correction_indices']]=a['phi_correction_values'];memory=EulerianMemory(m['shape'],m['h'],m['origin'],m['budget'],gain=m['gain'],band_cells=m['band']/m['h']);memory.band=m['band']
    for n in ['load','bad','known']:getattr(memory,n).ravel()[a['memory_indices']]=a['memory_'+n]
    memory.check();obs={n[len('observation_'):]:np.array(v,copy=True)for n,v in a.items()if n.startswith('observation_')};metadata=s['metadata'];number=metadata['rows'][-1]['round']
    return dict(round=number,state=state,oracle=oracle,phi=phi,memory=memory,observation=obs,metadata=metadata,checkpoint_path=str(Path(stem).with_suffix('.json')))
