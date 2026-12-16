"""Source-distance clipping that preserves the dilation MC zero geometry.

This module does not change the running experiment.  Only exact source values
needed by the D=0 mesh are retained.  This is NOT an exact full-domain SDF.
"""
import cg_native as _cg
import time
from pathlib import Path
import numpy as np

_REFERENCE_PROTECTION_CACHE = None


def reference_crossing_nodes(reference, radius):
    """Mark every corner of every reference R-crossing cell.

    These corners receive untruncated source queries.  Consequently the proof
    does not assume that the stored immutable reference itself is Lipschitz.
    """
    a = np.asarray(reference)
    if a.ndim != 3 or len(set(a.shape)) != 1:
        raise ValueError('cubic reference required')
    n = a.shape[0]
    lo = np.full((n - 1,) * 3, np.inf)
    hi = np.full((n - 1,) * 3, -np.inf)
    for x in range(2):
        for y in range(2):
            for z in range(2):
                v = a[x:x+n-1, y:y+n-1, z:z+n-1]
                np.minimum(lo, v, out=lo)
                np.maximum(hi, v, out=hi)
    cells = (lo <= radius) & (hi >= radius)
    result = np.zeros(a.shape, bool)
    for x in range(2):
        for y in range(2):
            for z in range(2):
                result[x:x+n-1, y:y+n-1, z:z+n-1] |= cells
    return result


def cap_radius(radius, spacing):
    # All corners of one MC cube lie within sqrt(3)*h.  Float32 source storage
    # follows the baseline; the margin covers the rounding at both endpoints.
    margin = 32 * np.finfo(np.float32).eps * max(1., float(radius))
    return float(radius) + np.sqrt(3.) * float(spacing) + margin


def cached_reference_crossing_nodes(reference, radius):
    """The immutable original-material reference is shared by all rounds."""
    global _REFERENCE_PROTECTION_CACHE
    if _REFERENCE_PROTECTION_CACHE is not None:
        old_reference, old_radius, mask = _REFERENCE_PROTECTION_CACHE
        if old_reference is reference and old_radius == float(radius):
            return mask
    mask = reference_crossing_nodes(reference, radius)
    _REFERENCE_PROTECTION_CACHE = (reference, float(radius), mask)
    return mask


def reference_level(signed, reference, radius):
    outside = np.minimum(np.maximum(np.asarray(signed, np.float32).astype(float), 0),
                         np.maximum(np.asarray(reference, float), 0))
    return (outside - radius).astype(np.float32)


def clipped_level_for_test(signed, reference, radius, spacing):
    """CPU algebraic prototype; signed is exact source distance at nodes."""
    protected = reference_crossing_nodes(reference, radius)
    values = np.maximum(np.asarray(signed, np.float32).astype(float), 0)
    values = np.where(protected, values, np.minimum(values, cap_radius(radius, spacing)))
    return reference_level(values, reference, radius), protected


class CappedSourceQuery:
    """Reuse immutable GPUScene and find nearest triangles only up to a cap."""
    def __init__(self, scene):
        import cupy as cp
        self.scene = scene
        # Use the very same triangle_cp and feature fallback functions.
        self.kernel = _cg.kernel('source_band', 'source_capped_grid')
        self.kernel.compile()

    def level(self, source_inside, reference, radius, spacing, *, minimum=-1.):
        import cupy as cp
        start = time.perf_counter()
        inside = np.asarray(source_inside, bool)
        original_reference = reference
        reference = np.asarray(reference)
        if inside.shape != reference.shape or len(set(inside.shape)) != 1:
            raise ValueError('matching cubic arrays required')
        n = inside.shape[0]
        protected = cached_reference_crossing_nodes(original_reference, radius)
        mask_seconds = time.perf_counter() - start
        with cp.cuda.Device(self.scene.device):
            gi = cp.asarray(inside.ravel(), cp.uint8)
            gr = cp.asarray(reference.ravel(), cp.float64)
            gp = cp.asarray(protected.ravel(), cp.uint8)
            out = cp.empty(n**3, cp.float32)
            status = cp.empty(n**3, cp.uint8)
            a, b = cp.cuda.Event(), cp.cuda.Event()
            a.record()
            self.kernel(((n**3 + 127)//128,), (128,),
                        (gi, gr, gp, np.int32(n), np.float64(spacing), np.float64(minimum),
                         np.float64(radius), np.float64(cap_radius(radius, spacing)),
                         np.float64(self.scene.roundoff), np.float64(self.scene.machine_guard),
                         *self.scene.arrays, out, status))
            b.record(); b.synchronize()
            kernel_seconds = cp.cuda.get_elapsed_time(a, b)/1000.
            value, flags = cp.asnumpy(out), cp.asnumpy(status)
        bad = np.flatnonzero(flags == 3)
        if len(bad):
            points = minimum + np.c_[bad//(n*n), (bad//n)%n, bad%n]*spacing
            signed = self.scene.query_signed_distance(points)
            expected_outside = ~inside.ravel()[bad]
            if np.any((signed < 0) & expected_outside):
                raise RuntimeError('source lattice sign and exact distance sign disagree')
            value[bad] = reference_level(signed, reference.ravel()[bad], radius)
        return value.reshape(inside.shape), dict(
            cap=cap_radius(radius, spacing), kernel_seconds=kernel_seconds,
            reference_mask_seconds=mask_seconds, total_seconds=time.perf_counter()-start,
            source_inside_count=int(inside.sum()), reference_protected_count=int(protected.sum()),
            skipped_count=int((flags==0).sum()), capped_no_hit_count=int((flags==1).sum()),
            exact_nearest_count=int((flags==2).sum()), fallback_count=len(bad),
            contract='same D zero-cells and roots; capped values away from D are not an SDF')
