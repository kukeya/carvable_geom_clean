"""Read checked frozen artifacts and serialize double-precision D and witnesses."""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import igl
import numpy as np

from .config import PROJECT, ToolConfig, manufacturing_defaults


@dataclass(frozen=True)
class Case:
    V_D: np.ndarray
    F_D: np.ndarray
    V_A: np.ndarray
    F_A: np.ndarray
    axes: np.ndarray
    z_m: float
    z_f: float
    name: str
    checkpoint: Path
    base_path: Path
    original_path: Path
    direction_sha256: str
    checkpoint_sha256: str
    payload_path: Path


def load_axes(checkpoint_config=None):
    defaults = manufacturing_defaults()
    from cg_native import ASSETS
    profile = json.loads((ASSETS/'directions_401.json').read_text())
    native_axes = np.asarray(profile["directions"], dtype="<f4", order="C")
    digest = hashlib.sha256(native_axes.tobytes()).hexdigest()
    if digest != defaults["direction_binary_sha256"] or digest != profile["binary_sha256"]:
        raise ValueError("Direction table SHA-256 mismatch")
    if checkpoint_config is not None and checkpoint_config["direction_binary_sha256"] != digest:
        raise ValueError("Checkpoint and manufacturing direction tables differ")
    axes = native_axes.astype(np.float64)
    if (axes.shape != (defaults["direction_count"], 3) or (axes[:, 2] < 0).any()
            or np.count_nonzero(axes[:, 2] == 0) != defaults["strict_horizontal_axis_count"]
            or not np.array_equal(axes[0], [0., 0., 1.])):
        raise ValueError("Invalid direction table geometry")
    lengths = np.linalg.norm(axes, axis=1)
    if not np.allclose(lengths, 1.0, rtol=0.0, atol=1e-7):
        raise ValueError("Direction table has non-unit vectors")
    return axes / lengths[:, None], digest


def _read_checkpoint_array(payload, arrays, name, dtype):
    meta = arrays[name]
    shape = tuple(meta["shape"])
    byte_count = np.prod(shape) * np.dtype(dtype).itemsize
    if meta["dtype"] != dtype or shape[1:] != (3,) or byte_count != meta["bytes"]:
        raise ValueError(f"Unexpected checkpoint array contract for {name}")
    if meta["offset"] < 0 or meta["offset"] + byte_count > payload.stat().st_size:
        raise ValueError(f"Invalid payload interval for {name}")
    array = np.memmap(payload, mode="r", dtype=dtype, offset=meta["offset"], shape=shape)
    if hashlib.sha256(memoryview(array)).hexdigest() != meta["sha256"]:
        raise ValueError(f"Checkpoint SHA-256 mismatch for {name}")
    return np.array(array, copy=True)


def load_case(case_or_checkpoint, *, base_path=None, original_path=None, cfg=None):
    cfg = ToolConfig() if cfg is None else cfg
    checkpoint = Path(case_or_checkpoint).resolve()
    manifest_bytes = checkpoint.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest["schema"] != "FOGAS_ARRAY_BUNDLE_V1":
        raise ValueError("Unsupported restart format")
    payload = (checkpoint.parent / manifest["payload"]).resolve()
    if payload.parent != checkpoint.parent:
        raise ValueError("Restart payload must share the checkpoint directory")
    config = manifest["metadata"]["metadata"]["config"]
    axes, axis_digest = load_axes(config)
    tool = config["tool"]
    if any(not np.isclose(actual, expected, rtol=0.0, atol=1e-12)
           for actual, expected in (
               (tool["radius_mm"], cfg.R), (tool["shaft_radius_mm"], cfg.R),
               (tool["tool_length_mm"], cfg.L), (tool["holder_outer_radius_mm"], cfg.H),
               (tool["scale"], 1.0 / cfg.norm_to_mm))):
        raise ValueError("Tool parameters differ from the checkpoint")
    base_path = (Path(base_path) if base_path else checkpoint.parent.parent / "base.json").resolve()
    base = json.loads(base_path.read_text())
    if not np.isclose(base["scale"] * cfg.norm_to_mm, 1.0, rtol=0., atol=1e-12):
        raise ValueError("Base and normalized geometry units differ")
    original = Path(original_path if original_path else base["original"])
    if not original.is_absolute():
        original = base_path.parent / original
    original = original.resolve()
    V_A, F_A = igl.read_triangle_mesh(str(original))
    if not len(V_A) or not len(F_A):
        raise ValueError(f"Empty or unreadable input design mesh {original}")
    V_D = _read_checkpoint_array(payload, manifest["arrays"], "D_vertices", "<f8")
    F_D = _read_checkpoint_array(payload, manifest["arrays"], "D_faces", "<i8")
    z_m, z_f = (base[key] * cfg.norm_to_mm for key in ("top_z", "compute_floor_z"))
    if not np.isclose(z_m - z_f, 2.0, rtol=0., atol=1e-10):
        raise ValueError("Invalid manufacturing-plane to computational-floor separation")
    return Case(V_D * cfg.norm_to_mm, F_D, V_A * cfg.norm_to_mm, F_A, axes,
                z_m, z_f, base["model"], checkpoint, base_path, original, axis_digest,
                hashlib.sha256(manifest_bytes).hexdigest(), payload)


def _write_atomic(path, writer):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".partial")
    with temporary.open("wb") as stream:
        writer(stream)
    temporary.replace(target)


def write_json(path, data):
    data = json.dumps(data, indent=2, allow_nan=False).encode() + b"\n"
    _write_atomic(path, lambda stream: stream.write(data))


def write_npz(path, *, compressed=True, **arrays):
    save = np.savez_compressed if compressed else np.savez
    _write_atomic(path, lambda stream: save(stream, **arrays))


def write_ply(path, vertices, faces):
    vertices = np.asarray(vertices, dtype="<f8", order="C")
    faces = np.asarray(faces, dtype="<i4")
    records = np.empty(
        len(faces), dtype=[("count", "u1"), ("indices", "<i4", (3,))],
    )
    records["count"] = 3
    records["indices"] = faces
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(vertices)}\nproperty double x\nproperty double y\nproperty double z\n"
        f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n"
    )

    def write(stream):
        stream.write(header.encode())
        stream.write(memoryview(vertices))
        stream.write(memoryview(records))

    _write_atomic(path, write)
