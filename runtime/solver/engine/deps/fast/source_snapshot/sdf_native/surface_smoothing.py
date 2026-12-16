"""Upward double envelope on the sampled current zero-surface graph.

The only physical range is the existing kernel base length ``ell``. Shortest
paths use the lengths of graph links, so nearby disconnected sheets exchange
no speed. This is a discrete graph operator; no continuous C1 guarantee is
claimed for its samples or for a subsequent trilinear reconstruction.
"""
from __future__ import annotations

import heapq
import math
import time

import numpy as np
from numba import njit


@njit(cache=True)
def _double_envelope(indptr, neighbours, lengths, values, ell):
    """Two bounded shortest-path sweeps with O(nodes + local heap) storage."""
    count=len(values)
    distance=np.empty(count,dtype=np.float64)
    stamp=np.zeros(count,dtype=np.int64)
    token=0
    lifted=values.copy()
    sup_visits=0
    inf_visits=0

    # G(v)=sup_w[F(w)-(d(v,w)/ell)^2], with F normalized by A.
    # A seed contributes a positive value only within ell*sqrt(F(seed)).
    for seed in range(count):
        value=values[seed]
        if value<=0.:
            continue
        radius=ell*math.sqrt(value)
        token+=1
        stamp[seed]=token
        distance[seed]=0.
        pending=[(0.,seed)]
        while pending:
            length,node=heapq.heappop(pending)
            if stamp[node]!=token or length!=distance[node]:
                continue
            if length>radius:
                break
            sup_visits+=1
            fraction=length/ell
            candidate=value-fraction*fraction
            if candidate>lifted[node]:
                lifted[node]=candidate
            for slot in range(indptr[node],indptr[node+1]):
                other=neighbours[slot]
                proposed=length+lengths[slot]
                if proposed<=radius and (stamp[other]!=token or proposed<distance[other]):
                    stamp[other]=token
                    distance[other]=proposed
                    heapq.heappush(pending,(proposed,other))

    # S(v)=inf_w[G(w)+2*(d(v,w)/ell)^2]. The self candidate is G(v);
    # no point beyond ell*sqrt(G(v)/2) can improve it, since G>=0.
    result=lifted.copy()
    for seed in range(count):
        best=lifted[seed]
        if best<=0.:
            continue
        radius=ell*math.sqrt(best*.5)
        token+=1
        stamp[seed]=token
        distance[seed]=0.
        pending=[(0.,seed)]
        while pending:
            length,node=heapq.heappop(pending)
            if stamp[node]!=token or length!=distance[node]:
                continue
            if length>radius:
                break
            inf_visits+=1
            fraction=length/ell
            candidate=lifted[node]+2.*fraction*fraction
            if candidate<best:
                best=candidate
            for slot in range(indptr[node],indptr[node+1]):
                other=neighbours[slot]
                proposed=length+lengths[slot]
                if proposed<=radius and (stamp[other]!=token or proposed<distance[other]):
                    stamp[other]=token
                    distance[other]=proposed
                    heapq.heappush(pending,(proposed,other))
        result[seed]=best
    return lifted,result,sup_visits,inf_visits


def smooth_surface_values(graph, values, ell):
    """Return graph-aligned smoothed speeds and auditable operator diagnostics.

    ``graph.points`` are current raw-field roots and attached source centres;
    ``graph.adjacency`` contains only accepted surface links. No source count
    normalization, adjustable normal angle, iteration budget, or work cutoff
    is introduced here. Both passes exhaust all improving local graph paths.
    """
    started=time.monotonic()
    ell=float(ell)
    if not np.isfinite(ell) or ell<=0.:
        raise ValueError("physical smoothing range ell must be finite and positive")
    points=np.asarray(graph.points,dtype=np.float64)
    values=np.asarray(values,dtype=np.float64)
    if points.ndim!=2 or points.shape[1]!=3 or values.shape!=(len(points),):
        raise ValueError("surface values must align with all current graph nodes")
    if not np.isfinite(points).all() or not np.isfinite(values).all() or np.any(values<0):
        raise ValueError("surface graph and nonnegative speeds must be finite")
    if hasattr(graph,"check") and hasattr(graph,"state"):
        graph.check(graph.state)
    adjacency=graph.adjacency.tocsr(copy=False)
    if adjacency.shape!=(len(points),len(points)):
        raise ValueError("surface graph adjacency does not match its nodes")
    if (adjacency!=adjacency.T).nnz:
        raise ValueError("the surface distance graph must be undirected")
    indptr=np.asarray(adjacency.indptr,dtype=np.int64)
    neighbours=np.asarray(adjacency.indices,dtype=np.int64)
    rows=np.repeat(np.arange(len(points)),np.diff(indptr))
    lengths=np.linalg.norm(points[rows]-points[neighbours],axis=1)
    if not np.isfinite(lengths).all():
        raise ValueError("surface link lengths must be finite")
    amplitude=float(values.max()) if len(values) else 0.
    if amplitude==0.:
        result=np.zeros_like(values)
        sup_visits=inf_visits=0
        lifted=result
        normalized_violation=0.
        correction_count=0
    else:
        # Normalize the values to avoid physical-amplitude under/overflow in
        # the parabolic penalties; this does not normalize by source count.
        lifted,normalized,sup_visits,inf_visits=_double_envelope(indptr,neighbours,lengths,np.ascontiguousarray(values/amplitude),ell)
        normalized_violation=float(np.max(np.maximum(values/amplitude-normalized,0.)))
        if normalized_violation>128*np.finfo(float).eps:
            raise ArithmeticError("double envelope fell below its input beyond floating-point roundoff")
        result=normalized*amplitude
        correction_count=int(np.count_nonzero(result<values))
        # S>=F and S<=A hold mathematically. Restore only the tiny directed
        # rounding errors already checked above, preserving all old sources.
        result=np.maximum(result,values)
        lifted=lifted*amplitude
    raw_positive=values>0.;smooth_positive=result>0.
    diagnostic={"operator":"upward_Lasry_Lions_double_envelope_on_current_zero_graph",
                "formula_sup":"G(v)=sup_w[F(w)-A*(d(v,w)/ell)^2]",
                "formula_inf":"S(v)=inf_w[G(w)+2*A*(d(v,w)/ell)^2]",
                "range_source":"existing kernel base length ell","ell":ell,"amplitude":amplitude,
                "first_maximum_distance":ell,"second_maximum_distance":ell/math.sqrt(2.),
                "metric":"shortest paths with Euclidean graph-link lengths",
                "node_count":len(values),"raw_positive_nodes":int(raw_positive.sum()),
                "smooth_positive_nodes":int(smooth_positive.sum()),
                "new_positive_nodes":int(np.count_nonzero(smooth_positive&~raw_positive)),
                "changed_nodes":int(np.count_nonzero(result!=values)),
                "max_increase":float(np.max(result-values)) if len(values) else 0.,
                "minimum":float(result.min()) if len(result) else 0.,"maximum":float(result.max()) if len(result) else 0.,
                "sup_unique_node_visits":int(sup_visits),"inf_unique_node_visits":int(inf_visits),
                "normalized_roundoff_deficit":normalized_violation,"roundoff_restored_nodes":correction_count,
                "no_source_removal":bool(np.all(result>=values)),"peak_bound_preserved":bool(np.all(result<=amplitude)),
                "continuous_C1_claim":False,"elapsed_seconds":time.monotonic()-started}
    return result,diagnostic
