"""Float64 GPU Jacobi Eikonal solve; original trilinear zero cells stay fixed."""
import cg_native as _cg
import time
import numpy as np
from field_quadrature import cut_cells, cell_nodes

# Preserve individual operations; do not request fast math or contracted FMA.
KERNEL = None


def _get_kernel():
    global KERNEL
    import cupy as cp
    if KERNEL is None:
        KERNEL = _cg.kernel('jacobi', 'jacobi')
    return KERNEL


def maintain_distance(phi, initial, h, max_iterations=4096, check_every=25):
    import cupy as cp
    kernel = _get_kernel()
    started = time.perf_counter()
    original = np.asarray(phi)
    if (original.ndim != 3 or original.shape != initial.shape or
            original.dtype not in (np.dtype('float32'), np.dtype('float64')) or
            not np.isfinite(original).all() or not np.isfinite(initial).all() or
            not np.isfinite(h) or h <= 0 or max_iterations < 1 or check_every < 1):
        raise ValueError('finite same-shape floating fields and positive settings required')
    cells = cut_cells(original)
    fixed = np.zeros(original.shape, bool)
    fixed.ravel()[cell_nodes(cells, original.shape).ravel()] = True
    if not fixed.any():
        raise RuntimeError('no zero-cell seeds')
    df = cp.asarray(fixed.ravel())
    original_gpu = cp.asarray(original.ravel())
    d = cp.full(original.size, cp.inf, dtype=cp.float64)
    d[df] = cp.abs(original_gpu[df]).astype(cp.float64)
    out = cp.empty_like(d)
    tol = np.finfo(original.dtype).eps * max(1., float(np.linalg.norm(np.array(original.shape)*h)))
    cp.cuda.get_current_stream().synchronize()
    prepared = time.perf_counter()
    history = []
    for iteration in range(1, max_iterations + 1):
        kernel(((d.size+255)//256,), (256,),
               (d, df, out, *map(np.int32, original.shape), np.float64(h)))
        d, out = out, d
        if iteration % check_every == 0 or iteration == max_iterations:
            # inf-inf is not a convergence certificate: every node must be reached.
            reached = bool(cp.isfinite(d).all())
            change = float(cp.max(cp.abs(d-out))) if reached else float('inf')
            history.append([iteration, change if np.isfinite(change) else None])
            if reached and np.isfinite(change) and change <= tol:
                break
    else:
        raise RuntimeError('GPU Jacobi did not converge')
    cp.cuda.get_current_stream().synchronize()
    solved = time.perf_counter()
    result_gpu = cp.where(original_gpu < 0, -d, d).astype(original.dtype)
    result_gpu[df] = original_gpu[df]
    cp.minimum(result_gpu, cp.asarray(np.asarray(initial, dtype=original.dtype).ravel()), out=result_gpu)
    result = cp.asnumpy(result_gpu).reshape(original.shape)
    if not np.array_equal(result[fixed], original[fixed]):
        raise RuntimeError('fixed zero-cell corners moved')
    if not np.array_equal(result < 0, original < 0):
        raise RuntimeError('material signs changed')
    if not np.array_equal(cut_cells(result), cells):
        raise RuntimeError('cut cells changed')
    return result, dict(backend='gpu-jacobi', performed=True,
        operator='first-order Eikonal Jacobi; all current zero-cell corners fixed',
        iterations=iteration, checks=history, stopping_tolerance=float(tol),
        fixed_zero_cell_nodes=int(fixed.sum()), zero_cell_corner_change=0.,
        material_signs_identical=True, original_material_inclusion=bool(np.all(result <= initial)),
        preparation_seconds=prepared-started, iteration_seconds=solved-prepared,
        seconds=time.perf_counter()-started,
        trilinear_zero_set_identical=True,
        scope='same discretization with changed iteration order; far-field rounding differences permitted by the fast profile')
