"""Physical contract. Release values are fingerprinted, never selected by environment."""
import hashlib
import json
import math
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import ClassVar

PACKAGE = Path(__file__).resolve().parent
ASSETS = PACKAGE/'assets'
SOLVER = PACKAGE/'runtime/solver'
REFERENCE_DIGEST = 'f7aa738d4a3fb4c4f5f195858fc091acfc68a016abc28974121340ff6100c823'
_DEFAULT = json.loads((ASSETS/'manufacturing_defaults.json').read_text())

def fingerprint(value):
    raw = json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':'))
    return hashlib.sha256(raw.encode()).hexdigest()

@dataclass(frozen=True)
class ToolSpec:
    R: float = _DEFAULT['radius_mm']
    L: float = _DEFAULT['tool_length_mm']
    H: float = _DEFAULT['holder_outer_radius_mm']

    def __post_init__(self):
        for key, value in asdict(self).items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(key)
            object.__setattr__(self, key, float(value))
        if self.H <= self.R:
            raise ValueError('holder must extend beyond shaft')

    @property
    def local_offset_radius_mm(self):
        return self.R

    def config_sha256(self):
        return fingerprint(asdict(self))

@dataclass(frozen=True)
class SolverConfig:
    tool: ToolSpec = field(default_factory=ToolSpec)
    resolution: int = _DEFAULT['field_resolution']
    samples: int = _DEFAULT['primary_query_count']
    axes: int = _DEFAULT['direction_count']
    scale: float = _DEFAULT['scale']
    kernel_ratio: float = _DEFAULT['kernel_width_ratio']
    direction_sha256: str = _DEFAULT['direction_binary_sha256']
    growth_limit: int = 200  # actual release launcher, not the generic experiment limit
    v6_pitch_mm: float = .05
    tolerance_mm: float = .01
    v6_limit: int = 10
    reference: ClassVar[Path] = SOLVER

    def __post_init__(self):
        if not isinstance(self.tool,ToolSpec):
            raise TypeError('ToolSpec required')
        # This adapter only covers the frozen lattice, templates and control policy.
        for key, attr in self.__dataclass_fields__.items():
            if key!='tool' and getattr(self,key)!=attr.default:
                raise ValueError('unsupported release control '+key)
        if self.tool.H != _DEFAULT['holder_outer_radius_mm']:
            raise ValueError('frozen holder template cannot vary')

    @property
    def pitch(self):
        return 2/(self.resolution-1)

    @property
    def pitch_mm(self):
        return self.pitch/self.scale

    @property
    def kernel_width_mm(self):
        return self.tool.R*self.kernel_ratio

    @property
    def radius(self):
        return self.tool.R*self.scale

    @property
    def closing_cap_mm(self):
        # Exact outer triangle query cutoff in correct_r_band.repair.
        return (self.radius + math.sqrt(3)*self.pitch + 32*2**-23)/self.scale

    @property
    def closing_band_cells(self):
        return math.ceil(2*self.radius/self.pitch)+2

    @property
    def closing_band_mm(self):
        return self.closing_band_cells*self.pitch_mm

    @property
    def local_offset_radius_mm(self):
        return self.tool.local_offset_radius_mm

    def defaults(self):
        return dict(_DEFAULT,radius_mm=self.tool.R,tool_length_mm=self.tool.L,
                    holder_outer_radius_mm=self.tool.H)

    def contract(self):
        return dict(asdict(self),kernel_width_mm=self.kernel_width_mm,
                    closing_cap_mm=self.closing_cap_mm,closing_band_mm=self.closing_band_mm,
                    local_offset_radius_mm=self.local_offset_radius_mm,
                    defaults=self.defaults(),release=REFERENCE_DIGEST)

    def config_sha256(self):
        return fingerprint(self.contract())
