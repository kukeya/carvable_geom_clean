"""Parameterized legacy tool templates, with explicit precision boundaries.

The field authority uses float64 centres and offsets.  ``dtype=np.float32`` is
an explicit opt-in for native/render comparisons.  Templates preserve the
legacy shaft/holder origins and sample order; the shaft is a 145-site disk,
not the old 145-site ball-contact hemisphere.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

try:
    from .physical_parameters import settings, validate_fingerprint
except ImportError:
    from physical_parameters import settings, validate_fingerprint

HERE = Path(__file__).resolve().parent
from cg_native import ASSETS
DEFAULT_DIRECTIONS = ASSETS / 'directions_401.json'
TOOL_GEOMETRY_SCHEMA = "parameterized_145disk_158annulus_v1"
SHAFT_COUNT = 145
HOLDER_COUNT = 158


def load_directions(path=None):
    data = json.loads(Path(path or DEFAULT_DIRECTIONS).read_text())
    directions = np.asarray(data["directions"], dtype=np.float32)
    if (directions.shape != (401, 3) or not np.isfinite(directions).all()
            or np.any(directions[:, 2] < 0)):
        raise ValueError("finite 401 closed positive-Z hemisphere directions required")
    if np.max(np.abs(np.linalg.norm(directions.astype(np.float64), axis=1) - 1)) > 1e-6:
        raise ValueError("unit direction tolerance violated")
    digest = hashlib.sha256(directions.tobytes()).hexdigest()
    if digest != data.get("binary_sha256"):
        raise ValueError("direction profile binary fingerprint mismatch")
    rows = set(map(tuple, directions))
    if len(rows) != 401:
        raise ValueError("duplicate directions")
    for x, y, z in rows:
        for row in ((-x, y, z), (x, -y, z), (y, x, z)):
            if row not in rows:
                raise ValueError("D4 direction symmetry violated")
    return directions


def shaft_disk(radius_mm=1.0, *, dtype=np.float64):
    """48 boundary sites then 97 triangular sites, ordered by (q,n,m)."""
    radius_mm = float(radius_mm)
    if not np.isfinite(radius_mm) or radius_mm <= 0:
        raise ValueError("positive finite shaft radius required")
    angle = 2 * np.pi * np.arange(48) / 48
    rim = np.column_stack((radius_mm * np.cos(angle), radius_mm * np.sin(angle), np.zeros(48)))
    sites = sorted((m*m + m*n + n*n, n, m)
                   for m in range(-6, 7) for n in range(-6, 7)
                   if m*m + m*n + n*n <= 27)
    h = radius_mm / (np.sqrt(27.0) + 0.5)
    interior = np.asarray([(h*(m + .5*n), h*np.sqrt(3.0)*.5*n, 0.0)
                           for _, n, m in sites])
    result = np.concatenate((rim, interior), axis=0)
    if result.shape != (SHAFT_COUNT, 3):
        raise RuntimeError("shaft topology count mismatch")
    return result.astype(dtype)


def holder_annulus(inner_radius_mm=1.0, outer_radius_mm=21.0, offset_mm=13.0,
                   *, dtype=np.float64):
    """158 equal-area golden sites at local z=-offset, in native index order.

    The native float32 azimuth table is part of the sampling design in both
    modes. Float64 computes the radii and positions at those same azimuths;
    float32 explicitly replays all legacy SamplingUtils arithmetic.
    """
    values = np.asarray((inner_radius_mm, outer_radius_mm, offset_mm), dtype=np.float64)
    if (not np.isfinite(values).all() or inner_radius_mm <= 0
            or outer_radius_mm < inner_radius_mm or offset_mm <= 0):
        raise ValueError("finite positive, ordered holder dimensions required")
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError("only explicit float32 or float64 geometry supported")
    scalar = dtype.type
    inner, outer = scalar(inner_radius_mm), scalar(outer_radius_mm)
    i = np.arange(HOLDER_COUNT, dtype=dtype)
    t = (i + scalar(.5)) / scalar(HOLDER_COUNT)
    radii = np.sqrt(inner*inner + t*(outer*outer-inner*inner))
    native_golden = np.float32(3.1415926) * (np.float32(3) - np.sqrt(np.float32(5)))
    angle = (native_golden*np.arange(HOLDER_COUNT, dtype=np.float32)).astype(dtype)
    return np.column_stack((np.cos(angle)*radii, np.sin(angle)*radii,
                            np.full(HOLDER_COUNT, scalar(-offset_mm), dtype=dtype)))


def rotate_legacy(points, directions, *, dtype=np.float64):
    """Use the original -Z to direction rotation and its pole convention."""
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError("only explicit float32 or float64 geometry supported")
    p = np.asarray(points, dtype=dtype)
    directions = np.asarray(directions, dtype=dtype)
    if directions.ndim != 2 or directions.shape[1] != 3 or not np.isfinite(directions).all():
        raise ValueError("finite (D,3) directions required")
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        raise ValueError("finite (K,3) template required")
    result = np.empty((len(directions), len(p), 3), dtype=dtype)
    up = np.asarray((0, 0, -1), dtype=dtype)
    for index, direction in enumerate(directions):
        axis = np.cross(up, direction)
        length = np.sqrt(np.sum(axis*axis, dtype=dtype))
        cosine = np.dot(up, direction)
        if length < 1e-6:
            result[index] = p if cosine > 0 else -p
            continue
        axis /= length
        angle = np.arccos(cosine)
        cos_angle, sin_angle = np.cos(angle), np.sin(angle)
        result[index] = (p*cos_angle + np.cross(axis, p)*sin_angle
                         + np.outer(p @ axis, axis)*(dtype.type(1)-cos_angle))
    return result


class ToolGeometry:
    """Stable tool/direction namespace shared by the field collision oracle."""
    def __init__(self, config=None, directions_path=None, *, radius_mm=None,
                 scale=None, tool_length_mm=None, dtype=np.float64):
        if config is None:
            overrides = {k: v for k, v in dict(radius_mm=radius_mm, scale=scale,
                                               tool_length_mm=tool_length_mm).items() if v is not None}
            config = settings(**overrides)
        elif radius_mm is not None or scale is not None or tool_length_mm is not None:
            raise ValueError("use either config or explicit radius/scale")
        validate_fingerprint(config)
        self.config = config
        self.dtype = np.dtype(dtype)
        if self.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError("only explicit float32 or float64 geometry supported")
        self.tool = dict(config["tool"])
        self.radius = self.tool["scaled_radius"]
        self.scale = self.tool["scale"]
        self.directions_f32 = load_directions(directions_path)
        self.directions = self.directions_f32.astype(self.dtype)
        shaft = shaft_disk(self.tool["shaft_radius_mm"], dtype=self.dtype)
        holder = holder_annulus(self.tool["holder_inner_radius_mm"],
                                self.tool["holder_outer_radius_mm"],
                                self.tool["holder_offset_mm"], dtype=self.dtype)
        self.local_offsets = np.concatenate((shaft, holder), axis=0) * self.dtype.type(self.scale)
        self.offsets = rotate_legacy(self.local_offsets, self.directions, dtype=self.dtype)
        for array in (self.directions_f32, self.directions, self.local_offsets, self.offsets):
            array.flags.writeable = False

    def centers(self, points, normals, *, dtype=None):
        dtype = self.dtype if dtype is None else np.dtype(dtype)
        if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError("only explicit float32 or float64 geometry supported")
        points = np.asarray(points, dtype=dtype)
        normals = np.asarray(normals, dtype=dtype)
        if (points.ndim != 2 or points.shape[1] != 3 or normals.shape != points.shape
                or not np.isfinite(points).all() or not np.isfinite(normals).all()):
            raise ValueError("matching finite (N,3) points/normals required")
        lengths = np.sqrt(np.sum(normals*normals, axis=1, dtype=dtype))
        if np.any(lengths <= 0):
            raise ValueError("zero contact normal")
        return points + (normals / lengths[:, None])*dtype.type(self.radius)

    def axes_offsets(self):
        """Return (directions[D,3], offsets[D,303,3]); shaft occupies [:145]."""
        return self.directions, self.offsets

    def metadata(self):
        return dict(
            schema=TOOL_GEOMETRY_SCHEMA, dtype=self.dtype.name,
            geometry_authority="field float64" if self.dtype == np.dtype(np.float64) else "explicit native/render float32",
            all_derived_fingerprint=self.config["all_derived_fingerprint"],
            radius_mm=self.tool["radius_mm"], radius_model=self.radius, scale=self.scale,
            shaft_radius_mm=self.tool["shaft_radius_mm"],
            shaft_radius_model=self.tool["shaft_radius"],
            holder_inner_radius_mm=self.tool["holder_inner_radius_mm"],
            holder_outer_radius_mm=self.tool["holder_outer_radius_mm"],
            holder_offset_mm=self.tool["holder_offset_mm"],
            holder_offset_model=self.tool["holder_offset"],
            tool_length_mm=self.tool["tool_length_mm"],
            tool_length_model=self.tool["tool_length"],
            tool_length_definition="ball centre to holder starting plane",
            direction_count=len(self.directions), shaft_sample_count=SHAFT_COUNT,
            holder_sample_count=HOLDER_COUNT,
            direction_profile=self.config.get("direction_profile"),
            sampled_direction_count=400,
            fixed_vertical_axis_count=int(np.count_nonzero(np.all(self.directions == (0, 0, 1), axis=1))),
            strictly_horizontal_axis_count=int(np.count_nonzero(self.directions[:, 2] == 0)),
            direction_domain="closed world +Z hemisphere, including horizontal boundary",
            direction_binary_sha256=hashlib.sha256(self.directions_f32.tobytes()).hexdigest(),
            offsets_binary_sha256=hashlib.sha256(self.offsets.tobytes()).hexdigest(),
            offset_order="shaft145 then holder158; native sample order",
            shaft_origin="local disk z=0 at ball center",
            holder_origin=f"local annulus z=-{self.tool['holder_offset_mm']:g}mm relative to ball center",
            rotation="legacy -Z to direction Rodrigues; antiparallel pole negates template",
            shaft_physical_tolerance_um=0.0, holder_physical_tolerance_um=0.0,
        )


_DEFAULT = None


def _default():
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = ToolGeometry()
    return _DEFAULT


def centers(points, normals, *, dtype=None):
    return _default().centers(points, normals, dtype=dtype)


def axes_offsets():
    return _default().axes_offsets()
