"""Load the immutable R=1 seed once and return its observation in memory."""
import argparse
import json
from pathlib import Path
from env import setup, HERE, PUB, SEED
setup(HERE/'outputs/cache')
import numpy as np
from construction_state import ContinuousClosingState
from implicit_collision import ImplicitClosingOracle
from complete_observe import observe
from physical_parameters import settings

FLOOR_Z = float(__import__('os').environ.get('FOGAS_FLOOR_Z','-.7525554406274509'))
INITIAL_SEED = 20261031


def initialize(config, folder, *, initial_phi=None, progress=None, persist=False,
               backend='gpu', device=0):
    """Return one loaded state/oracle/cache and its fresh current observation."""
    radius = float(config['tool']['scaled_radius'])
    scale = float(config['tool']['scale'])
    resolution = int(config['field_resolution'])
    if initial_phi is None:
        initial_phi = np.load(SEED/'sdf_grid.npy', allow_pickle=False)
        z = -1+np.arange(resolution)*(2/(resolution-1))
        initial_phi = np.maximum(initial_phi, np.asarray(FLOOR_Z-z, np.float32)[None,None,:])
    if initial_phi.shape != (resolution,)*3:
        raise ValueError('initial field and configured resolution differ')
    state = ContinuousClosingState.load(SEED/'state', backend=backend, device=device,
        expected_Rclose=radius, expected_scale=scale)
    oracle = ImplicitClosingOracle(state, floor_z=FLOOR_Z)
    oracle.cache.load(SEED/'exact_nodal256')
    obs, report = observe(state, oracle, folder, seed=INITIAL_SEED,
        count=int(config['sampling_count']), progress=progress, persist=persist)
    return dict(state=state, oracle=oracle, phi=initial_phi,
                observation=obs, report=report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--persist', action='store_true', help='export full diagnostic observation archives')
    args = parser.parse_args(argv)
    config = settings()
    PUB.mkdir(exist_ok=True)
    def progress(row):
        data = dict(status='INITIAL_STRICT_COLLISION', round=0, **row)
        (PUB/'status.json').write_text(json.dumps(data, indent=2)+'\n')
        print(json.dumps(data), flush=True)
    result = initialize(config, HERE/'outputs/iter_000/observation', progress=progress,
                        persist=args.persist)
    (PUB/'initial_observation.json').write_text(json.dumps(result['report'], indent=2)+'\n')
    return result


if __name__=='__main__':
    main()
