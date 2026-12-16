"""Build the original Step-0 and registered platform inputs, without running a legacy finish."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from dataclasses import asdict
from common import ROOT,read,save,sha
from step0.proxy import generate_proxy
from fogas_finish.config import ToolConfig,CLEAR
from fogas_finish.io_bridge import load_case
from fogas_finish.baseline import prepare_machining_D,build_zero_surface,build_dual_shells,sampling_surface,sample_voronoi,projected_contacts,BASELINE_SEED,TwoStageDetector,_record_verdicts,_nominal_material_demand
def prepare(name,ck,out,original,archive=None):
 out.mkdir(parents=True,exist_ok=True)
 if (out/'manifest.json').exists():
  assert read(out/'manifest.json')['cases'][0]['files']['checkpoint']['sha256']==sha(ck);return
 import cg_native
 cfg=ToolConfig(**cg_native.step_config())
 if archive is not None:
  arc=Path(archive)
 else:
  arc=out/'archive';arc.mkdir(exist_ok=True)
  case=load_case(ck,base_path=ck.parents[1]/'base.json',original_path=Path(original),cfg=cfg)
  # A pseudo-normal sign on a thin facet can mark an interior vertex as removed.
  # Re-evaluate the same invariant on the same candidate by the upstream winding predicate.
  from fogas_finish import d_boolean
  check=d_boolean._audit_monotonicity
  sign_fallbacks=[]
  def checked(vertices,vv,ff,label,*,winding=False):
   try:return check(vertices,vv,ff,label,winding=winding)
   except ValueError as exc:
    if winding or not str(exc).startswith('Boolean removed '):raise
    result=check(vertices,vv,ff,label,winding=True)
    sign_fallbacks.append(dict(original=str(exc),label=label,winding_max_mm=result))
    return result
  d_boolean._audit_monotonicity=checked
  try:
   v,f,material,floor,prep,query=prepare_machining_D(case.V_D,case.F_D,case.V_A,case.F_A,case.z_m,cfg,diagnostic_dir=arc,query_device=cfg.device,return_query=True)
  finally:d_boolean._audit_monotonicity=check
  save(arc/'step0_sign_checks.json',dict(fallbacks=sign_fallbacks))
  np.savez(arc/'D0.npz',V_D=v,F_D=f,z_m_mm=case.z_m)
  preview=build_zero_surface(query,case.z_m,cfg.base_h_mm,cfg.R,xy_origin=-cfg.norm_to_mm)
  shells=build_dual_shells(query,case.z_m,cfg,preview=preview)
  tri,area=sampling_surface(shells.preview,case.z_m)
  seeds,_=sample_voronoi(tri,cfg.sample_count,BASELINE_SEED)
  baseline=projected_contacts(seeds,query,case.z_m,cfg,np.arange(len(seeds)))
  scene=TwoStageDetector(query,shells,case.axes,case.z_m,cfg)
  _record_verdicts(scene,baseline,np.ones(len(seeds),bool));baseline.save(arc/'baseline_registrations.npz')
  pending=np.flatnonzero((baseline.status!=CLEAR)&baseline.valid)
  ids=_nominal_material_demand(scene,baseline,pending)[0] if len(pending) else pending
  save(arc/'acceptance_report.json',dict(inputs=dict(checkpoint=str(ck),checkpoint_sha256=sha(ck),original=str(case.original_path),direction_sha256=case.direction_sha256),step_0=material,config=asdict(cfg),initial_residual_site_ids=baseline.site_id[ids].tolist(),sampling=dict(density_sites_per_mm2=len(seeds)/area)))
 row=dict(model=name,files={'checkpoint':{'path':str(ck),'sha256':sha(ck)}},archive=str(arc),platform_proxy=str(out/'C0.npz'),proxy_unit_mm=1.,derived_input_sha256={'D0.npz':sha(arc/'D0.npz')})
 generate_proxy(row)
 save(out/'manifest.json',dict(cases=[row]))
