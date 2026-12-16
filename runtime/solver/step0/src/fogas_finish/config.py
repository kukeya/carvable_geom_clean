"""Physical and numerical parameters for the isolated D-space finisher."""
import json
import math
from dataclasses import dataclass, field
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]
FROZEN_RUNTIME = PROJECT / "kernels/runtime"
import cg_native
CLEAR, COLLIDE = range(2)


def manufacturing_defaults():
    return cg_native.defaults()


@dataclass(frozen=True)
class ToolConfig:
    R: float = field(default_factory=lambda: manufacturing_defaults()["radius_mm"])
    L: float = field(default_factory=lambda: manufacturing_defaults()["tool_length_mm"])
    H: float = field(default_factory=lambda: manufacturing_defaults()["holder_outer_radius_mm"])
    norm_to_mm: float = field(default_factory=lambda: 1.0 / manufacturing_defaults()["scale"])
    base_h_mm: float = field(
        default_factory=lambda: 2.0 / manufacturing_defaults()["scale"]
        / (manufacturing_defaults()["field_resolution"] - 1)
    )
    shell_subdiv: int = 2
    dv_mm: float = 0.05
    hd_mm: float = 0.05
    obstacle_pad_mm: float = 0.045
    core_bias_cells: float = 0.80
    taper_width_mm: float = 0.40
    core_radius_mm: float = 1.0
    core_expansion_factor: float = 1.35
    delta_clear: float = 0.002
    far_shaft_start_mm: float = 0.5
    delta_material: float = 0.010
    epsilon_tol_mm: float = 0.005
    bnb_min_leaf_mm: float = 1e-5
    max_fp_iters: int = 10
    bnb_budget: int = 20000
    bnb_nominal_budget: int = 32000
    sample_count: int = field(default_factory=lambda: manufacturing_defaults()["primary_query_count"])
    export_margin: float = 0.0
    device: int = 0

    def __post_init__(self):
        if not (0 <= self.epsilon_tol_mm < min(self.R, self.H)):
            raise ValueError("Invalid nominal joint penetration tolerance")
        if (not math.isfinite(self.obstacle_pad_mm) or self.obstacle_pad_mm < 0.
                or not math.isfinite(self.core_bias_cells) or self.core_bias_cells < 0.
                or not math.isfinite(self.taper_width_mm) or self.taper_width_mm <= 0.):
            raise ValueError("invalid local construction padding, bias or taper")
        if (not math.isfinite(self.core_radius_mm) or self.core_radius_mm <= 0.
                or not math.isfinite(self.core_expansion_factor) or self.core_expansion_factor <= 1.):
            raise ValueError("invalid local construction core radius or expansion factor")

    @property
    def hp_mm(self):
        return self.base_h_mm / self.shell_subdiv

    @property
    def eps_shell(self):
        return 3.0 ** 0.5 * self.hp_mm

    @property
    def drop_padding_mm(self):
        return self.dv_mm / math.sqrt(2.) + self.obstacle_pad_mm

    @property
    def core_bias_mm(self):
        return self.core_bias_cells * self.hd_mm

    @property
    def raw_seam_tau_mm(self):
        return self.drop_padding_mm + self.core_bias_mm + self.hd_mm
