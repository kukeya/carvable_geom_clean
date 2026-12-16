"""Create per-workpiece machining plane and a private computational floor."""
import json
from pathlib import Path
import numpy as np
import trimesh

def prepare(work, source_seed, info, defaults):
    raw=trimesh.load_mesh(info['source_normalized_model'],process=False)
    scale=float(defaults['scale'])
    low,high=raw.bounds
    top=float(low[2])
    floor=top-2*scale
    if floor<=-1:
        raise ValueError('Machining plane leaves insufficient computational padding')
    metadata=dict(model=info['model'],original=info['source_normalized_model'],
                  top_z=top,compute_floor_z=floor,scale=scale,margin_mm=1,thickness_mm=2,
                  bounds=[[float(low[0]-scale),float(low[1]-scale),floor],
                          [float(high[0]+scale),float(high[1]+scale),top]],
                  shadow_resolution=512,shadow_protocol=True,
                  collision_policy='Model only; plate outside collision scene')
    seed=work/'seed'
    if seed.is_symlink():raise ValueError('Expected a private seed directory')
    seed.mkdir(exist_ok=True)
    for path in source_seed.iterdir():
        if path.name=='COMPLETE.json':continue
        dest=seed/path.name
        if not dest.exists():dest.symlink_to(path.resolve(),target_is_directory=path.is_dir())
    receipt=json.loads((source_seed/'COMPLETE.json').read_text())
    receipt.update(floor_z=floor,machining_plane_z=top,source_seed=str(source_seed))
    (seed/'COMPLETE.json').write_text(json.dumps(receipt,indent=2))
    base=work.parent/'base.json'
    base.write_text(json.dumps(metadata,indent=2))
    return base
