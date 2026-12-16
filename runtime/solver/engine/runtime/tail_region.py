"""Read-only fixed-world tail-root observation; never a controller mask."""
import numpy as np

REGION=dict(name='尾根及与双腿交界',centre=[0.,.13,-.44],
    half_size=[.23,.24,.17],minimum=[-.23,-.11,-.61],maximum=[.23,.37,-.27],
    camera_offset=[.55,.70,-.07],
    role='observation only; never changes growth, smoothing, sampling or collision',
    counts='subset of the existing current80000; no additional collision queries',
    coordinates='fixed world coordinates, identical across all rounds')


def mask(points):
    p=np.asarray(points,float)
    return np.all((p>=REGION['minimum'])&(p<=REGION['maximum']),axis=1)


def statistics(points,bad):
    selected=mask(points);bad=np.asarray(bad,bool)
    count=int(selected.sum());remaining=int((selected&bad).sum())
    return dict(query_count=count,unreachable=remaining,
                unreachable_fraction=remaining/count if count else None,
                global_query_count=len(points),global_unreachable=int(bad.sum()),
                extra_collision_queries=0)
