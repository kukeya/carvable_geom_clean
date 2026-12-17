"""Coalesce whole priority blocks without changing the logical search record."""
import time
import numpy as np


def search(scene, p, q, order, *, collect=True, block=8):
    if block < 1:
        raise ValueError("positive block width required")
    t = time.perf_counter()
    n, axes = order.shape
    best = np.full(n, -1, np.int32)
    unknown = np.zeros(n, bool)
    tested = np.zeros(n, np.int32)
    witnesses, history = [], []
    rejected_missed = rank = 0
    while rank < axes:
        ids = np.flatnonzero(best < 0)
        if not len(ids):
            break
        if rank < block:
            end = min(axes, 1 if rank == 0 else block)
        else:
            # Round down to whole legacy blocks. For sparse tails one launch
            # can evaluate multiple blocks, including the final partial one.
            groups = max(1, 65536 // (block * len(ids)))
            end = min(axes, rank + groups * block)
        width = end - rank
        choices = order[ids, rank:end].reshape(-1)
        result = scene.query(q[np.repeat(ids, width)], choices)
        hit = result['clear'].reshape(-1, width)
        uncertain = result['unknown'].reshape(-1, width)
        missed = ((result['status'] == 1) & result['sparse_clear']).reshape(-1, width)

        # Ignore speculative results past a site's first successful block,
        # including their unknown flags, test counts and diagnostic witnesses.
        for lo in range(0, width, block):
            rows = np.flatnonzero(best[ids] < 0)
            if not len(rows):
                break
            hi = min(width, lo + block)
            live = ids[rows]
            tested[live] += hi - lo
            good = hit[rows, lo:hi]
            has = good.any(1)
            best[live[has]] = order[live[has], rank + lo + good[has].argmax(1)]
            unknown[live] |= uncertain[rows, lo:hi].any(1)
            rejected = missed[rows, lo:hi]
            rejected_missed += int(rejected.sum())
            if collect and len(witnesses) < 48:
                for offset in np.flatnonzero(rejected)[:48-len(witnesses)]:
                    row, col = divmod(int(offset), hi-lo)
                    i = int(live[row])
                    j = rows[row]*width + lo + col
                    witnesses.append(dict(source_index=i, rank=rank+lo+col,
                        choice=int(choices[j]), point=p[i].tolist(), q=q[i].tolist(),
                        axis=scene.axes[choices[j]].tolist(), status=1, old_clear=True,
                        face=int(result['face'][j]), component=int(result['component'][j]),
                        witness=result['witness'][j].tolist(), depth_model=float(result['depth'][j])))
            if (rank+lo) % 48 == 0 or rank+hi == 401:
                history.append(dict(rank=rank+lo, remaining=int((best < 0).sum()),
                                    seconds=time.perf_counter()-t))
        rank = end
    return dict(best=best, unknown=(best < 0) & unknown, tested=tested,
                witnesses=witnesses, history=history, seconds=time.perf_counter()-t,
                missed=rejected_missed)
