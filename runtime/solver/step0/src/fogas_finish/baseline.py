"""Frozen baseline registry and nominal-demand selection."""
import numpy as np
from .config import CLEAR, COLLIDE
from .dual_shell import build_dual_shells, build_zero_surface
from .exact_geometry import prepare_machining_D
from .verify_final import projected_contacts, sample_voronoi, sampling_surface
from .optix_two_stage import TwoStageDetector

BASELINE_SEED = 20261201

def _record_verdicts(scene, contacts, mask, *, mode="conservative", progress=None,
                     preferred=None, result_info=None):
    ids = np.flatnonzero(contacts.valid & mask)
    if not len(ids):
        return 0
    options = {} if preferred is None else {"preferred_directions": preferred[ids]}
    result = scene.search(contacts.q[ids], contacts.normal[ids],
                          warm_start=contacts.axis[ids], mode=mode,
                          contacts=contacts.p[ids], progress=progress, **options)
    contacts.axis[ids] = result["best_direction"]
    contacts.status[ids] = result["status"]
    contacts.witness[ids] = result["witness"]
    if result_info is not None:
        result_info.update(result.get("preferred_stats", {}))
        result_info["ordinary_axis_clear"] = int(np.count_nonzero(
            result["clear"] & (result["preferred_direction_rank"] < 0)))
    tested = result["tested_directions"]
    return int(np.sum(tested))


def _nominal_material_demand(scene, contacts, pending):
    """Seed all valid nominal failures, including conservative BnB failures."""
    result = scene.search(contacts.q[pending], contacts.normal[pending],
                          mode="nominal", contacts=contacts.p[pending])
    passed = result["status"] == CLEAR
    contacts.axis[pending[passed]] = result["best_direction"][passed]
    contacts.status[pending] = result["status"]
    contacts.witness[pending[passed]] = np.nan
    return pending[result["status"] == COLLIDE], result


