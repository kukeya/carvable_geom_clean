"""Sparse, independent restart checkpoints without per-round field exports.

A checkpoint preserves the continuous D geometry and the signed-D cache in its
original dtype. The control phi is reconstructed with the original radius/floor
arithmetic and, only when necessary, an exact correction. Large snapshots are
written at round zero, every five rounds, and explicit terminal/pause/failure
nodes. Ordinary rounds contain only scalars and current bad-point coordinates.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import os
import shutil
import time
import uuid
import numpy as np

SCHEMA = "closing_memory_checkpoint_v1"


def _json_value(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, Path):
        return str(v)
    raise TypeError("not JSON serializable " + type(v).__name__)


def _json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False,
                       default=_json_value) + "\n").encode("utf8")


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def _array_sha(array):
    a = np.ascontiguousarray(array)
    h = hashlib.sha256(str(a.dtype).encode() + repr(a.shape).encode())
    h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def _atomic_json(path, value, *, durable=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with tmp.open("wb") as f:
            f.write(_json_bytes(value))
            f.flush()
            if durable:
                os.fsync(f.fileno())
        os.replace(str(tmp), str(path))
        if durable:
            _sync_dir(path.parent)
    finally:
        if tmp.exists():
            tmp.unlink()


def _sync_dir(path):
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _derived_phi(values, radius, floor_z, dtype, h):
    # Match closing_operator exactly, including the float32 floor conversion.
    phi = (np.asarray(values) + float(radius)).astype(np.dtype(dtype))
    if floor_z is not None:
        z = -1 + np.arange(phi.shape[2]) * float(h)
        floor = np.asarray(float(floor_z) - z, dtype=phi.dtype)[None, None, :]
        phi = np.maximum(phi, floor)
    return phi


@dataclass(frozen=True)
class StoragePolicy:
    keyframe_every: int = 5
    rolling_each_round: bool = False
    durable: bool = True

    def __post_init__(self):
        if self.keyframe_every < 1:
            raise ValueError("keyframe_every must be positive")

    def should_keep(self, round_number, reason=None):
        number = int(round_number)
        if number < 0:
            raise ValueError("round_number must be nonnegative")
        return number == 0 or number % self.keyframe_every == 0 or bool(reason)

    def as_dict(self):
        return dict(schema_version=1, keyframe_every=self.keyframe_every,
                    rolling_each_round=self.rolling_each_round, durable=self.durable,
                    ordinary_round="scalar record and current bad-point subset only",
                    heavy_keyframe="initial, every keyframe_every rounds, final, pause, failure",
                    signed_D_dtype="preserve original dtype without numerical rounding",
                    mesh_storage="one uncompressed D_mesh.npz per heavy checkpoint",
                    phi_storage="derived from signed_D plus radius and floor; exact correction only when needed",
                    memory_storage="joint nonzero voxel indices and exact load,bad,known values",
                    recovery="latest verified complete keyframe; at most four committed rounds lost with default interval",
                    independent_copy=True, outside_references=False)


class CheckpointStore:
    def __init__(self, root, policy=None):
        self.root = Path(root).resolve()
        self.policy = policy or StoragePolicy()
        self.root.mkdir(parents=True, exist_ok=True)
        _atomic_json(self.root / "storage_policy.json", self.policy.as_dict(),
                     durable=self.policy.durable)

    def _validate(self, folder):
        folder = Path(folder)
        manifest_path = folder / "manifest.json"
        complete = json.loads((folder / "COMPLETE.json").read_text())
        if complete.get("manifest_sha256") != _sha(manifest_path):
            raise ValueError("checkpoint manifest checksum mismatch")
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("schema") != SCHEMA:
            raise ValueError("checkpoint schema mismatch")
        for item in manifest["files"]:
            path = folder / item["path"]
            if path.is_symlink() or not path.is_file():
                raise ValueError("checkpoint file missing or linked " + item["path"])
            if os.path.commonpath([str(folder.resolve()), str(path.resolve())]) != str(folder.resolve()):
                raise ValueError("checkpoint reference escapes directory")
            if path.stat().st_size != item["bytes"] or _sha(path) != item["sha256"]:
                raise ValueError("checkpoint payload checksum mismatch " + item["path"])
        return manifest

    def _latest_entry(self):
        path = self.root / "LATEST.json"
        if path.exists():
            try:
                return json.loads(path.read_text())
            except (OSError, ValueError):
                pass
        return {}

    def latest_path(self, *, verify=True):
        pointer = self._latest_entry()
        candidates = []
        for name in [pointer.get("path"), pointer.get("previous")]:
            if name:
                candidates.append(self.root / name)
        for folder in sorted((self.root / "keyframes").glob("iter_*"), reverse=True):
            if folder not in candidates:
                candidates.append(folder)
        for folder in sorted((self.root / "rolling").glob("slot_*"), reverse=True):
            if folder not in candidates:
                candidates.append(folder)
        errors = []
        for folder in candidates:
            try:
                if folder.is_symlink() or os.path.commonpath([str(self.root), str(folder.resolve())]) != str(self.root):
                    raise ValueError("checkpoint path outside store")
                if verify:
                    self._validate(folder)
                elif not (folder / "COMPLETE.json").exists():
                    continue
                return folder
            except (OSError, ValueError, KeyError) as exc:
                errors.append(str(folder) + " " + str(exc))
        raise FileNotFoundError("no verified complete checkpoint " + " | ".join(errors))

    def _write_lightweight(self, round_number, observation, metadata, reason):
        record = dict(schema=SCHEMA, round=int(round_number), reason=reason,
                      metadata=metadata, heavy_requested=self.policy.should_keep(round_number, reason))
        observation = observation or {}
        bad = np.asarray(observation.get("unreachable_mask", []), dtype=bool)
        record["query_count"] = len(bad)
        record["unreachable"] = int(bad.sum())
        if bad.any():
            folder = self.root / "bad_points"
            folder.mkdir(exist_ok=True)
            dest = folder / ("iter_%06d.npz" % round_number)
            tmp = folder / ("." + dest.name + "." + uuid.uuid4().hex + ".tmp")
            subset = dict(indices=np.flatnonzero(bad).astype(np.uint32))
            for name in ["points", "normals", "witnesses", "best_direction",
                         "tested_directions", "confirmed_unreachable_mask", "uncertain_mask"]:
                if name in observation:
                    a = np.asarray(observation[name])
                    if len(a) == len(bad):
                        subset[name] = a[bad]
            try:
                with tmp.open("wb") as f:
                    np.savez(f, **subset)
                    f.flush()
                    if self.policy.durable:
                        os.fsync(f.fileno())
                os.replace(str(tmp), str(dest))
            finally:
                if tmp.exists():
                    tmp.unlink()
            record["bad_point_file"] = str(dest.relative_to(self.root))
        _atomic_json(self.root / "records" / ("iter_%06d.json" % round_number),
                     record, durable=self.policy.durable)
        return record

    def commit(self, round_number, state, oracle, phi, memory, observation,
               metadata, reason=None):
        """Commit one accepted round; explicit reason forces a heavy checkpoint.

        Ordinary rounds do not access/copy large fields. A failed heavy write
        cannot replace LATEST or damage a previously complete snapshot.
        """
        started = time.perf_counter()
        number = int(round_number)
        keep = self.policy.should_keep(number, reason)
        self._write_lightweight(number, observation, metadata, reason)
        if not keep and not self.policy.rolling_each_round:
            return dict(round=number, skipped_heavy=True, keyframe=False,
                        seconds=time.perf_counter() - started,
                        latest=self._latest_entry().get("path"))
        stage = self.root / (".pending_" + uuid.uuid4().hex)
        stage.mkdir()
        try:
            result = self._write_snapshot(stage, number, state, oracle, phi,
                                          memory, observation, metadata, reason)
            previous = self._latest_entry().get("path")
            if keep:
                parent = self.root / "keyframes"
                parent.mkdir(exist_ok=True)
                target = parent / ("iter_%06d" % number)
                if target.exists():
                    try:
                        old = self._validate(target)
                    except (OSError, ValueError, KeyError):
                        old = {}
                    if old.get("semantic_sha256") == result["semantic_sha256"]:
                        shutil.rmtree(stage)
                        _atomic_json(self.root / "LATEST.json", dict(path=str(target.relative_to(self.root)),
                                     previous=previous if previous != str(target.relative_to(self.root)) else self._latest_entry().get("previous"),
                                     round=number, reason=reason), durable=self.policy.durable)
                        return dict(round=number, skipped_heavy=False, keyframe=True,
                                    path=str(target), reused=True, payload_bytes=result["payload_bytes"],
                                    seconds=time.perf_counter() - started)
                    target = parent / ("iter_%06d_%s" % (number, uuid.uuid4().hex[:8]))
            else:
                parent = self.root / "rolling"
                parent.mkdir(exist_ok=True)
                previous_slot = Path(previous).name if previous else ""
                target = parent / ("slot_1" if previous_slot == "slot_0" else "slot_0")
                if target.exists():
                    shutil.rmtree(target)
            os.replace(str(stage), str(target))
            if self.policy.durable:
                _sync_dir(parent)
            _atomic_json(self.root / "LATEST.json", dict(path=str(target.relative_to(self.root)),
                         previous=previous, round=number, reason=reason), durable=self.policy.durable)
            return dict(round=number, skipped_heavy=False, keyframe=keep,
                        path=str(target), reused=False, payload_bytes=result["payload_bytes"],
                        seconds=time.perf_counter() - started)
        finally:
            if stage.exists():
                shutil.rmtree(stage)

    def _write_snapshot(self, stage, number, state, oracle, phi, memory,
                        observation, metadata, reason):
        values = np.asarray(oracle.cache.values)
        if not np.isfinite(values).all():
            raise ValueError("checkpoint requires a complete finite signed-D cache")
        phi = np.asarray(phi)
        if phi.shape != values.shape or not np.isfinite(phi).all():
            raise ValueError("checkpoint phi shape or finite-value mismatch")
        if hasattr(memory, "check"):
            memory.check()
        np.savez(stage / "D_mesh.npz", vertices=state.V, faces=state.F)
        np.save(stage / "signed_D.npy", values, allow_pickle=False)
        phi_info = dict(dtype=str(phi.dtype), shape=list(phi.shape), sha256=_array_sha(phi))
        expected = _derived_phi(values, state.Rclose, oracle.floor_z, phi.dtype, oracle.cache.h)
        different = np.flatnonzero((phi.ravel() != expected.ravel()) |
                                  (np.signbit(phi.ravel()) != np.signbit(expected.ravel())))
        phi_info["correction_count"] = len(different)
        if len(different):
            index_type = np.uint32 if phi.size <= np.iinfo(np.uint32).max else np.uint64
            if len(different) * (np.dtype(index_type).itemsize + phi.itemsize) < phi.nbytes:
                np.savez(stage / "phi_correction.npz", indices=different.astype(index_type),
                         values=phi.ravel()[different])
                phi_info["storage"] = "sparse_exact_correction"
            else:
                np.save(stage / "phi_exact.npy", phi, allow_pickle=False)
                phi_info["storage"] = "full_nonredundant_exact_field"
        else:
            phi_info["storage"] = "derived_no_extra_field"
        del expected
        arrays = [np.asarray(getattr(memory, name)) for name in ["load", "bad", "known"]]
        if any(a.shape != phi.shape for a in arrays):
            raise ValueError("memory shape mismatch")
        active_mask = np.zeros(phi.shape, dtype=bool)
        for a in arrays:
            active_mask |= (a != 0) | np.signbit(a)
        active = np.flatnonzero(active_mask)
        del active_mask
        index_type = np.uint32 if phi.size <= np.iinfo(np.uint32).max else np.uint64
        np.savez(stage / "memory_sparse.npz", indices=active.astype(index_type),
                 **{name: a.ravel()[active] for name, a in zip(["load", "bad", "known"], arrays)})
        memory_info = dict(shape=list(phi.shape), h=float(memory.h), origin=memory.origin,
                           budget=float(memory.budget), gain=float(memory.gain), band=float(memory.band),
                           dtypes={name: str(a.dtype) for name, a in zip(["load", "bad", "known"], arrays)},
                           events=memory.events, nonzero_union_voxels=len(active))
        obs = {str(k): np.asarray(v) for k, v in (observation or {}).items()}
        if any(v.dtype.hasobject for v in obs.values()):
            raise ValueError("observation cannot contain Python object arrays")
        np.savez(stage / "observation.npz", **obs)
        cache_info = dict(dtype=str(values.dtype), shape=list(values.shape),
                          h=float(oracle.cache.h), node_error_bound=float(oracle.cache.node_error_bound),
                          node_queries=int(oracle.cache.node_queries), seconds=float(oracle.cache.seconds),
                          certificate=getattr(oracle.cache, "certificate", None),
                          source_class=type(oracle.cache).__name__)
        state_info = dict(radius=float(state.Rclose), scale=float(state.scale),
                          mesh_sha256=state.mesh_sha256, floor_z=oracle.floor_z,
                          guard=float(oracle.guard), phi=phi_info, cache=cache_info,
                          memory=memory_info)
        _atomic_json(stage / "state.json", state_info, durable=False)
        _atomic_json(stage / "metadata.json", dict(round=number, reason=reason, metadata=metadata), durable=False)
        semantic = dict(state=state_info, D_vertices=_array_sha(state.V), D_faces=_array_sha(state.F),
                        signed_D=_array_sha(values), phi=phi_info["sha256"],
                        memory={k: _array_sha(getattr(memory, k)) for k in ["load", "bad", "known"]},
                        observation={k: _array_sha(v) for k, v in sorted(obs.items())})
        semantic_sha = hashlib.sha256(_json_bytes(semantic)).hexdigest()
        files = []
        for path in sorted(stage.iterdir()):
            if self.policy.durable:
                with path.open("rb") as f:
                    os.fsync(f.fileno())
            files.append(dict(path=path.name, bytes=path.stat().st_size, sha256=_sha(path)))
        manifest = dict(schema=SCHEMA, round=number, reason=reason, files=files,
                        semantic_sha256=semantic_sha, payload_bytes=sum(x["bytes"] for x in files),
                        signed_D_original_dtype=str(values.dtype), standalone=True)
        _atomic_json(stage / "manifest.json", manifest, durable=self.policy.durable)
        _atomic_json(stage / "COMPLETE.json", dict(schema=SCHEMA, manifest_sha256=_sha(stage / "manifest.json")),
                     durable=self.policy.durable)
        return manifest

    def load_latest(self, *, backend="auto", device=0, state_factory=None,
                    oracle_factory=None, memory_factory=None):
        """Restore exact arrays without node resampling, closing, or cache.save.

        Optional factories are for small CPU-only tests. Production callers use
        the normal continuous state, collision oracle, and Eulerian memory.
        """
        folder = self.latest_path(verify=True)
        spec = json.loads((folder / "state.json").read_text())
        if state_factory is None:
            from construction_state import ContinuousClosingState
            state_factory = ContinuousClosingState
        if oracle_factory is None:
            from implicit_collision import ImplicitClosingOracle
            oracle_factory = ImplicitClosingOracle
        if memory_factory is None:
            from region_control import EulerianMemory
            memory_factory = EulerianMemory
        with np.load(folder / "D_mesh.npz", allow_pickle=False) as z:
            state = state_factory((z["vertices"].copy(), z["faces"].copy()), spec["radius"],
                                  scale=spec["scale"], backend=backend, device=device,
                                  expected_mesh_sha256=spec["mesh_sha256"])
        oracle = oracle_factory(state, floor_z=spec["floor_z"], guard=spec["guard"])
        values = np.load(folder / "signed_D.npy", allow_pickle=False)
        oracle.cache.values = values.copy()
        oracle.cache.h = spec["cache"]["h"]
        oracle.cache.node_error_bound = spec["cache"]["node_error_bound"]
        oracle.cache.node_queries = spec["cache"]["node_queries"]
        oracle.cache.seconds = spec["cache"]["seconds"]
        oracle.cache.certificate = spec["cache"]["certificate"]
        if spec["phi"]["storage"] == "full_nonredundant_exact_field":
            phi = np.load(folder / "phi_exact.npy", allow_pickle=False)
        else:
            phi = _derived_phi(values, spec["radius"], spec["floor_z"], spec["phi"]["dtype"], spec["cache"]["h"])
            if spec["phi"]["storage"] == "sparse_exact_correction":
                with np.load(folder / "phi_correction.npz", allow_pickle=False) as z:
                    phi.ravel()[z["indices"]] = z["values"]
        if _array_sha(phi) != spec["phi"]["sha256"]:
            raise ValueError("restored phi is not bitwise identical")
        m = spec["memory"]
        memory = memory_factory(m["shape"], m["h"], m["origin"], m["budget"], gain=m["gain"],
                                band_cells=m["band"] / m["h"])
        with np.load(folder / "memory_sparse.npz", allow_pickle=False) as z:
            for name in ["load", "bad", "known"]:
                a = np.zeros(m["shape"], dtype=m["dtypes"][name])
                a.ravel()[z["indices"]] = z[name]
                setattr(memory, name, a)
        memory.band = m["band"]
        memory.events = m["events"]
        memory.check()
        with np.load(folder / "observation.npz", allow_pickle=False) as z:
            observation = {k: z[k].copy() for k in z.files}
        meta = json.loads((folder / "metadata.json").read_text())
        return dict(round=meta["round"], reason=meta["reason"], state=state, oracle=oracle,
                    phi=phi, memory=memory, observation=observation,
                    metadata=meta["metadata"], checkpoint_path=str(folder))
