"""One or more original solver steps with the already tested local-scale rule."""
import argparse,json,os,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--work',required=True);ap.add_argument('--report',required=True)
 ap.add_argument('--source-base',required=True);ap.add_argument('--limit',required=True,type=int);args=ap.parse_args()
 work=Path(args.work);out=Path(args.report);base=Path(args.source_base)
 os.environ.update(FOGAS_CASE_DIR=str(work),FOGAS_CASE_REPORT=str(out),FOGAS_FLOOR_Z=repr(json.loads((work/'seed/COMPLETE.json').read_text())['floor_z']))
 sys.path.insert(0,str(base/'runtime'));import env;env.setup(work/'cache');sys.path[:0]=[str(HERE),str(ROOT)]
 import numpy as np
 from dataclasses import replace
 import run as original
 from local_scale import scale_geometry
 from fast_envelope import install
 from experiments.manufacturing_defaults import load_defaults
 if original.configuration()['manufacturing_defaults']!=load_defaults():raise ValueError('Actual manufacturing defaults differ')
 parity=install();old_extend=original.extend_velocity
 def extend(*a,**kw):
  result=old_extend(*a,**kw);original.dump(out/('envelope_parity_%06d.json'%args.limit),parity);return result
 original.extend_velocity=extend
 initial_reachable=None
 if os.environ.get('FOGAS_RESUME_PRIVATE')=='1':
  from array_bundle import read_bundle
  _,a=read_bundle(out/'restart/iter_000000')
  initial_reachable=a['observation_points'][~a['observation_unreachable_mask']].copy()
 old_initialize=original.initialize
 def initialize(*a,**kw):
  nonlocal initial_reachable
  result=old_initialize(*a,**kw);o=result['observation'];initial_reachable=o['points'][~o['unreachable_mask']].copy();return result
 original.initialize=initialize
 old_refresh=original.EulerianMemory.refresh;old_compensate=original.compensate
 def refresh(self,state,graph,observation,*rest):
  graph.current_reachable=observation['points'][~observation['unreachable_mask']].copy()
  return old_refresh(self,state,graph,observation,*rest)
 original.EulerianMemory.refresh=refresh
 def compensate(kernels,graph,pressure,policy):
  tick=time.perf_counter();current,info=old_compensate(kernels,graph,pressure,policy)
  cfg=original.configuration();radius=cfg['tool']['scaled_radius'];scale=cfg['tool']['scale']
  m=scale_geometry(np.array([k.centre for k in current]),np.array([k.normal for k in current]),
     np.array([k.curvature for k in current]),graph.state,initial_reachable,policy.ell,radius,policy.theta_g,policy.g_max,cfg['kernel_policy']['d_task'])
  result=[];old=np.array([k.amplitude for k in current]);width=m['width']
  for i,k in enumerate(current):
   if width[i]<=policy.ell:result.append(k);continue
   radii=np.maximum(k.radii,m['radii'][i]);capacity=np.sqrt(np.e)*policy.g_max*min(radii)
   requested=k.requested*width[i]/policy.ell;amplitude=capacity*np.tanh(requested/capacity)
   chart=graph.source_patch(k.centre,k.normal,k.tangents,radii,k.chart['source_node_id'])
   result.append(replace(k,radii=radii,Q=k.tangents@np.diag(1/radii**2)@k.tangents.T,capacity=float(capacity),
      requested=float(requested),amplitude=float(amplitude),chart=chart))
  gain=np.array([k.amplitude for k in result])/old
  record=dict(round=args.limit,reference='initially_reachable',initial_reachable_count=len(initial_reachable),sources=len(current),changed=int((gain>1+1e-12).sum()),
     gain_quantiles=np.quantile(gain,[0,.1,.5,.9,1]).tolist(),width_mm_quantiles=np.quantile(width/scale,[0,.1,.5,.9,1]).tolist(),seconds=time.perf_counter()-tick)
  original.dump(out/('local_scale_%06d.json'%args.limit),record);info['local_scale_growth']=record;return result,info
 original.compensate=compensate
 original.dump(out/'growth_protocol.json',dict(method='local geometric scale -> original fairing/closing',base=str(base),
     reachability_reference='immutable initially reachable sample set',initial_observation='Fresh round0 observation, held in memory',local_scale_code='local_scale.py',fast_envelope_code='fast_envelope.py',manufacturing_defaults=load_defaults(),
     no_model_specific_numeric_parameters=True))
 original.install_fast_runtime(work,out)
 original.main((['--resume']if os.environ.get('FOGAS_RESUME_PRIVATE')=='1'else[])+['--limit',str(args.limit),'--checkpoint-every','10'])

if __name__=='__main__':main()
