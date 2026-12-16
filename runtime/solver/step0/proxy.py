from pathlib import Path
from experiments.manufacturing_defaults import load_defaults
from fogas_finish.dual_shell import build_zero_surface
from common import read, save, sha

def generate_proxy(row):
    import numpy as np
    from fogas_field_carving.platform_distance import PlatformDistance
    path = Path(row['platform_proxy'])
    if path.exists():
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    archive = Path(row['archive'])
    cfg = read(archive/'acceptance_report.json')['config']
    with np.load(archive/'D0.npz') as data:
        z_m = float(data['z_m_mm'])
        query = PlatformDistance(data['V_D'],data['F_D'],z_m)
    query.V = query.v
    query.signed_distance = query.query
    defaults = load_defaults()
    mesh = build_zero_surface(query,z_m,cfg['base_h_mm']/2,defaults['radius_mm'],xy_origin=-1/defaults['scale'])
    np.savez(path,v=mesh.vertices,f=mesh.faces)
    save(path.parent/'provenance.json',dict(mesh_sha256=sha(path),d0_sha256=row['derived_input_sha256']['D0.npz'],
                                           spacing_mm=cfg['base_h_mm']/2,vertices=len(mesh.vertices),faces=len(mesh.faces)))


