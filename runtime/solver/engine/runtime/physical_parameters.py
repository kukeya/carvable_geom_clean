"""One physical parameter authority for the isolated R=1 mm experiment.

Model length = physical millimetres * ``scale``.  All lengths tied to the
ball radius, and all squared-length controls, are derived here.  The holder
outer radius and its axial offset are independent manufacturing dimensions.
"""
from __future__ import annotations

import hashlib
import json
import math


PARAMETER_SCHEMA = "integrated_growth_physical_parameters_v1"
REFERENCE_RADIUS_MM = 2.0
REFERENCE_SCALE = 1.0 / 30.0
REFERENCE_ELL_MODEL = 0.015
REFERENCE_REQUEST_MODEL = 0.01
REFERENCE_MU_MM2 = 0.02025


def _positive(value, name):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def _derive_settings(radius_mm=1.0, scale=1.0 / 30.0, kernel_width_ratio=0.25,
                     tool_length_mm=13.0):
    """Return JSON-safe controls, preserving the previous settings key names.

    ``flat_budget / R`` and ``mu / R**2`` retain their reference values.  The
    unsaturated request ``d_task`` is inverted from the new Gaussian capacity,
    rather than copied from the R=2 experiment.
    """
    radius_mm = _positive(radius_mm, "radius_mm")
    scale = _positive(scale, "scale")
    rho = _positive(kernel_width_ratio, "kernel_width_ratio")
    tool_length_mm = _positive(tool_length_mm, "tool_length_mm")
    theta = math.radians(12.0)
    gmax = math.tan(theta)
    capacity_factor = math.sqrt(math.e) * gmax
    reference_capacity = capacity_factor * REFERENCE_ELL_MODEL
    reference_budget_mm = (
        reference_capacity * math.tanh(REFERENCE_REQUEST_MODEL / reference_capacity)
        / REFERENCE_SCALE
    )
    budget_ratio = reference_budget_mm / REFERENCE_RADIUS_MM
    mu_ratio = REFERENCE_MU_MM2 / REFERENCE_RADIUS_MM**2
    radius = radius_mm * scale
    ell_mm = rho * radius_mm
    ell = rho * radius
    capacity = capacity_factor * ell
    budget_mm = budget_ratio * radius_mm
    budget = budget_mm * scale
    if not budget < capacity:
        raise ValueError("flat budget must be strictly below Gaussian capacity")
    d_task = capacity * math.atanh(budget / capacity)
    mu_mm2 = mu_ratio * radius_mm**2
    mu = mu_mm2 * scale**2
    kappa_min_mm = -1.0 / radius_mm
    config = dict(
        schema_version=1,
        parameter_schema=PARAMETER_SCHEMA,
        method="integrated_constrained_sdf_growth_r1",
        tool=dict(
            radius_mm=radius_mm, scale=scale, scaled_radius=radius,
            shaft_radius_mm=radius_mm, shaft_radius=radius,
            holder_inner_radius_mm=radius_mm, holder_inner_radius=radius,
            holder_outer_radius_mm=21.0, holder_outer_radius=21.0 * scale,
            tool_length_mm=tool_length_mm, tool_length=tool_length_mm * scale,
            holder_offset_mm=tool_length_mm, holder_offset=tool_length_mm * scale,
            shaft_physical_tolerance_mm=0.0,
            holder_physical_tolerance_mm=0.0,
        ),
        kernel_width_ratio=rho,
        kernel_policy=dict(
            ell=ell, ell_mm=ell_mm, theta_g=theta, g_max=gmax,
            d_task=d_task, d_task_mm=d_task / scale,
            flat_capacity=capacity, flat_capacity_mm=capacity / scale,
        ),
        fairing=dict(
            ell_m=radius, ell_m_mm=radius_mm, mu=mu, mu_mm2=mu_mm2,
            weight=mu / radius**2,
            energy="unweighted surface area",
            mobility="1-exp(-(max(phi0-phi,0)/ell_m)**2)",
        ),
        curvature=dict(
            kappa_min=kappa_min_mm / scale,
            kappa_min_per_mm=kappa_min_mm,
            convention="negative principal curvature is concave; threshold=-1/R",
        ),
        flat_budget=budget, flat_budget_mm=budget_mm,
        flat_budget_radius_ratio=budget_ratio, mu_radius_squared_ratio=mu_ratio,
        macro_time=1.0, alpha=1.0, cfl=0.45, sampling_count=80000,
        physical_grazing_tolerance_um=0.0,
        shaft_physical_tolerance_um=0.0, holder_physical_tolerance_um=0.0,
        regional_queries=False, success_guard=False, history_bad_queries=False,
        mandatory_seeds=False, coverage_pool_collision=False,
        spatial_coverage_candidate_count=200000,
        original_material="phi_new <= phi_previous <= immutable phi0",
        generated_material_may_retreat=False, memory_variant="persistent",
        field_grid="uniform256 endpoint-inclusive [-1,1]^3",
        field_resolution=256,
        direction_profile="symmetric_boundary_400_plus_pole_20261031",
        direction_count=401, shaft_sample_count=145, holder_sample_count=158,
        stop_rule="explicit terminal audits or configured ROUND_LIMIT",
        hardware_profile=(
            "fixed D4-symmetric401/145disk/158annulus; "
            "R=radius_mm; shaft/holder physical tolerance=0"
        ),
    )
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)
    config["all_derived_fingerprint"] = hashlib.sha256(canonical.encode()).hexdigest()
    return config


def validate_fingerprint(config):
    """Reject stale or hand-edited derived controls before a run is started."""
    payload = dict(config)
    expected = payload.pop("all_derived_fingerprint", None)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    actual = hashlib.sha256(canonical.encode()).hexdigest()
    if expected != actual:
        raise ValueError("all-derived physical parameter fingerprint mismatch")
    return actual


def settings(radius_mm=None, scale=None, kernel_width_ratio=None, tool_length_mm=None):
    """Read shared manufacturing defaults before applying explicit overrides."""
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1]/'experiments/manufacturing_defaults.py'
    spec = importlib.util.spec_from_file_location('fogas_manufacturing_defaults', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    values = module.physical_settings_kwargs()
    for name, value in dict(radius_mm=radius_mm, scale=scale,
                            kernel_width_ratio=kernel_width_ratio,
                            tool_length_mm=tool_length_mm).items():
        if value is not None:
            values[name] = value
    result = _derive_settings(**values)
    defaults = module.load_defaults()
    if result['direction_profile'] != defaults['direction_profile']:
        raise ValueError('runtime direction profile differs from manufacturing defaults')
    return result
