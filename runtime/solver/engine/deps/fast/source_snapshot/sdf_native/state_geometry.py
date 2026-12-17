"""Raw-grid state and derivative geometry following the V3.2 HTML contract.

Numerical tolerances in this module are error tests, never shape radii.  Fitted
scalar intercepts are diagnostic only and are never written to the raw field.
"""
from __future__ import annotations

import itertools
from typing import Dict, Optional, Tuple

import numpy as np

try:
    from numba import njit
except ImportError:
    njit = None


def _trilinear_values_ordered(phi, minimum, maximum, spacing, points):
    """Same eight-corner scalar expression order, with no unused gradients."""
    values = np.empty(len(points), dtype=np.float64)
    lower = np.empty(3, dtype=np.int64)
    fraction = np.empty(3, dtype=np.float64)
    for row in range(len(points)):
        valid = True
        for axis in range(3):
            point = points[row, axis]
            if not np.isfinite(point) or point < minimum[axis] or point > maximum[axis]:
                valid = False
                break
            scaled = (point-minimum[axis])/spacing[axis]
            scaled = min(max(scaled, 0.), float(phi.shape[axis]-1))
            lower[axis] = min(int(np.floor(scaled)), phi.shape[axis]-2)
            fraction[axis] = scaled-lower[axis]
        if not valid:
            values[row] = np.nan
            continue
        value = 0.
        # itertools.product((0,1), repeat=3): z varies first.  The product
        # and accumulation order match sample_with_gradient exactly.
        for c0 in range(2):
            for c1 in range(2):
                for c2 in range(2):
                    w0 = fraction[0] if c0 else 1.-fraction[0]
                    w1 = fraction[1] if c1 else 1.-fraction[1]
                    w2 = fraction[2] if c2 else 1.-fraction[2]
                    weight = ((1.*w0)*w1)*w2
                    raw = np.float64(phi[lower[0]+c0, lower[1]+c1, lower[2]+c2])
                    value += raw*weight
        values[row] = value
    return values


_VALUE_SAMPLER_COMPILED = (None if njit is None else
                         njit(cache=True, fastmath=False)(_trilinear_values_ordered))



def _sample_cells(phi, lower, fraction, spacing):
    """One fixed-order sweep over each stencil, with no reassociation or FMA."""
    values = np.zeros(len(lower), dtype=np.float64)
    grad = np.zeros((len(lower), 3), dtype=np.float64)
    for i in range(len(lower)):
        x, y, z = lower[i]
        u, v, w = fraction[i]
        for a in range(2):
            wx = u if a else 1.-u
            for b in range(2):
                wy = v if b else 1.-v
                for c in range(2):
                    wz = w if c else 1.-w
                    raw = np.float64(phi[x+a, y+b, z+c])
                    values[i] += raw * ((wx*wy)*wz)
                    grad[i, 0] += (raw if a else -raw) * (wy*wz) / spacing[0]
                    grad[i, 1] += (raw if b else -raw) * (wx*wz) / spacing[1]
                    grad[i, 2] += (raw if c else -raw) * (wx*wy) / spacing[2]
    return values, grad


_BATCH = None if njit is None else njit(cache=True, fastmath=False)(_sample_cells)


def _points_array(points):
    points = np.asarray(points, dtype=np.float64)
    if points.ndim == 1:
        points = points.reshape(0, 3) if points.size == 0 else points.reshape(1, 3)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    return points


class GridState:
    """Committed scalar grid with immutable reads and versioned raw blocks.

    The grid axes correspond to world x/y/z in ndarray axis order.  The bounds
    are the locations of the first and last grid nodes, not cell boundaries.
    """

    def __init__(self, phi, min_bound, max_bound, block_size=8):
        raw = np.asarray(phi)
        if raw.ndim != 3 or min(raw.shape) < 2:
            raise ValueError("phi must be a 3D node grid with at least 2 nodes per axis")
        if not np.issubdtype(raw.dtype, np.floating) or not np.all(np.isfinite(raw)):
            raise ValueError("phi must contain finite floating point values")
        self.min_bound = np.asarray(min_bound, dtype=np.float64).reshape(3).copy()
        self.max_bound = np.asarray(max_bound, dtype=np.float64).reshape(3).copy()
        if (not np.all(np.isfinite(self.min_bound))
                or not np.all(np.isfinite(self.max_bound))
                or np.any(self.max_bound <= self.min_bound)):
            raise ValueError("finite increasing grid bounds are required")
        self.shape = tuple(raw.shape)
        self.spacing = (self.max_bound - self.min_bound) / (np.asarray(self.shape) - 1)
        self.block_size = int(block_size)
        if self.block_size < 1:
            raise ValueError("block_size must be positive")
        self.block_shape = tuple((np.asarray(self.shape) + self.block_size - 1) // self.block_size)
        self.block_versions = np.zeros(self.block_shape, dtype=np.uint64)
        self.revision = 0
        self._phi = np.array(raw, copy=True, order="C")
        self._phi.setflags(write=False)
        self.absolute_value_bound = float(np.max(np.abs(raw)))
        self.min_bound.setflags(write=False)
        self.max_bound.setflags(write=False)
        self.spacing.setflags(write=False)

    @property
    def phi(self):
        """Read-only committed raw grid.  Use commit, never in-place edits."""
        return self._phi

    def inside(self, points, halo=0):
        points = _points_array(points)
        halo = float(halo)
        if halo < 0:
            raise ValueError("halo must be nonnegative")
        lower = self.min_bound + halo * self.spacing
        upper = self.max_bound - halo * self.spacing
        return np.all(np.isfinite(points) & (points >= lower) & (points <= upper), axis=1)

    def _cell_coordinates(self, points):
        points = _points_array(points)
        inside = self.inside(points)
        # Safe dummy coordinates for invalid points; values are replaced by NaN.
        scaled = (np.where(np.isfinite(points), points, self.min_bound)
                  - self.min_bound) / self.spacing
        scaled = np.clip(scaled, 0, np.asarray(self.shape) - 1)
        lower = np.floor(scaled).astype(np.int64)
        lower = np.minimum(lower, np.asarray(self.shape) - 2)
        fraction = scaled - lower
        return lower, fraction, inside

    def sample_with_gradient(self, points):
        """Value and exact derivative of the SAME trilinear interpolant.

        At a grid-cell interface the derivative is the one-sided derivative of
        the selected cell.  This is not a smoothed or np.gradient derivative.
        Values outside the node domain are NaN, never clamped extrapolation.
        """
        points = _points_array(points)
        lower, fraction, inside = self._cell_coordinates(points)
        if _BATCH is not None and self.phi.dtype in (np.float32, np.float64):
            values, gradients = _BATCH(self.phi, lower, fraction, self.spacing)
        else:
            values = np.zeros(len(points), dtype=np.float64)
            gradients = np.zeros((len(points), 3), dtype=np.float64)
            for corner in itertools.product((0, 1), repeat=3):
                offset = np.asarray(corner, dtype=np.int64)
                indices = lower + offset
                raw = self.phi[tuple(indices.T)].astype(np.float64)
                weights = np.where(offset, fraction, 1.0 - fraction)
                values += raw * np.prod(weights, axis=1)
                for axis in range(3):
                    other = [j for j in range(3) if j != axis]
                    sign = 1.0 if corner[axis] else -1.0
                    gradients[:, axis] += raw * sign * np.prod(weights[:, other], axis=1) / self.spacing[axis]
        values[~inside] = np.nan
        gradients[~inside] = np.nan
        return values, gradients

    def sample(self, points):
        points = _points_array(points)
        # Unsupported Numba raw dtypes and installations without Numba retain
        # the old value path.  Exact gradients remain in sample_with_gradient.
        if (_VALUE_SAMPLER_COMPILED is None
                or self.phi.dtype not in (np.dtype("float32"), np.dtype("float64"))):
            return self.sample_with_gradient(points)[0]
        return _VALUE_SAMPLER_COMPILED(self.phi, self.min_bound, self.max_bound,
                                     self.spacing, points)

    def gradient(self, points):
        return self.sample_with_gradient(points)[1]

    def blocks_for_stencil(self, center, radius=2):
        center = np.asarray(center, dtype=np.int64).reshape(3)
        low = center - int(radius)
        high = center + int(radius)
        if np.any(low < 0) or np.any(high >= np.asarray(self.shape)):
            raise ValueError("stencil lies outside the raw grid")
        blo = low // self.block_size
        bhi = high // self.block_size
        return tuple(itertools.product(*(range(int(a), int(b) + 1) for a, b in zip(blo, bhi))))

    def commit(self, phi_new):
        """Commit actual writes and version every touched raw block.

        Rejected trials must never call this method.  Nothing is versioned by
        inaccessible points, proposed motion or a last-round dirty mask.
        """
        new = np.asarray(phi_new)
        if new.shape != self.shape or not np.issubdtype(new.dtype, np.floating):
            raise ValueError("committed field must be floating point and keep grid shape")
        if not np.all(np.isfinite(new)):
            raise ValueError("cannot commit a nonfinite scalar field")
        changed_indices = np.argwhere(new != self.phi)
        if len(changed_indices):
            changed_blocks = np.unique(changed_indices // self.block_size, axis=0)
            self.absolute_value_bound = max(self.absolute_value_bound,
                float(np.max(np.abs(new[tuple(changed_indices.T)]))))
            self.block_versions[tuple(changed_blocks.T)] += 1
            self.revision += 1
            self._phi = np.array(new, copy=True, order="C")
            self._phi.setflags(write=False)
        else:
            changed_blocks = np.empty((0, 3), dtype=np.int64)
        return {"changed_indices": changed_indices,
                "changed_count": int(len(changed_indices)),
                "changed_blocks": changed_blocks,
                "revision": self.revision}


class LocalJetCache:
    """Fixed equal-weight polynomial jets with complete raw-block versions.

    The 5-cube fit is the primary derivative estimator.  Its scalar intercept
    is never written to phi.  Fit residuals are observations, not arbitrary
    source gates.  A source-normal ray reversal triggers a 3-cube comparison;
    it does not make the source unavailable. Opposed one-sided raw gradients
    at a grid interface diagnose a crease; they do not invalidate an already
    usable regularized polynomial jet. A fitted gradient indistinguishable
    from floating-point error remains an unresolved derivative calculation.
    """
    def __init__(self, state):
        self.state=state
        self._entries={}
        self._operators={}
        for radius in (1,2):
            offsets=np.asarray(list(itertools.product(range(-radius,radius+1),repeat=3)),dtype=np.int64)
            u,v,w=offsets.T.astype(np.float64)
            design=np.column_stack([np.ones(len(u)),u,v,w,u*u/2,v*v/2,w*w/2,u*v,u*w,v*w])
            self._operators[radius]=(offsets,design,np.linalg.pinv(design),float(np.linalg.cond(design)))
        self.offsets,self.design,self.fit_matrix,self.design_condition=self._operators[2]
        self.stats={"queries":0,"queried_points":0,"requested_nodes":0,"cache_hits":0,
                    "recomputations":0,"missing_recomputations":0,"stale_recomputations":0,
                    "local_scale_comparisons":0,"cell_derivative_comparisons":0}

    def clear(self):self._entries.clear()

    def _versions(self,dependencies):
        return tuple(int(self.state.block_versions[block]) for block in dependencies)

    def _fresh_entries(self,centers,radius=2):
        missing=[]
        for center in centers:
            key=(radius,)+tuple(map(int,center));entry=self._entries.get(key)
            if entry is None:
                self.stats['missing_recomputations']+=1;missing.append(np.asarray(center,dtype=int))
            elif entry['versions']!=self._versions(entry['dependencies']):
                self.stats['stale_recomputations']+=1;missing.append(np.asarray(center,dtype=int))
            else:self.stats['cache_hits']+=1
        self.stats['recomputations']+=len(missing)
        offsets,design,matrix,condition=self._operators[radius]
        h=self.state.spacing;eps=np.finfo(float).eps
        for begin in range(0,len(missing),1024):
            chunk=np.asarray(missing[begin:begin+1024],dtype=int)
            locations=chunk[:,None,:]+offsets[None,:,:]
            samples=self.state.phi[tuple(locations.transpose(2,0,1))].astype(float)
            coefficients=samples@matrix.T
            # Bound multiplication/accumulation error by the actual absolute
            # weighted terms.  It scales with phi, not a physical radius.
            gamma=(len(offsets)+10)*eps/(1-(len(offsets)+10)*eps)
            coefficient_error=gamma*(np.abs(samples)@np.abs(matrix.T))
            gradient=coefficients[:,1:4]/h
            gradient_error=coefficient_error[:,1:4]/h
            hessian=np.zeros((len(chunk),3,3));hessian_error=np.zeros_like(hessian)
            for k,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2)),start=4):
                hessian[:,a,b]=hessian[:,b,a]=coefficients[:,k]/(h[a]*h[b])
                hessian_error[:,a,b]=hessian_error[:,b,a]=coefficient_error[:,k]/(h[a]*h[b])
            residual=np.sqrt(np.mean((samples-coefficients@design.T)**2,axis=1))
            scale=np.maximum(np.ptp(samples,axis=1),np.linalg.norm(gradient,axis=1)*min(h))
            relative=residual/np.maximum(scale,np.finfo(float).tiny)
            for row,center in enumerate(chunk):
                deps=self.state.blocks_for_stencil(center,radius=radius)
                finite=bool(np.all(np.isfinite(gradient[row])) and np.all(np.isfinite(hessian[row]))
                            and np.isfinite(residual[row]) and np.isfinite(condition))
                self._entries[(radius,)+tuple(map(int,center))]={
                    'gradient':gradient[row].copy(),'hessian':hessian[row].copy(),
                    'gradient_error':gradient_error[row].copy(),'hessian_error':hessian_error[row].copy(),
                    'residual':float(residual[row]),'relative_residual':float(relative[row]),
                    'condition':condition,'valid':finite,'status':'OK' if finite else 'NEEDS_GEOMETRY:NONFINITE_FIT',
                    'dependencies':deps,'versions':self._versions(deps),'radius':radius}
        return [self._entries[(radius,)+tuple(map(int,c))] for c in centers]

    def _interpolated(self,points,radius):
        count=len(points)
        output={'gradient':np.full((count,3),np.nan),'hessian':np.full((count,3,3),np.nan),
                'gradient_error':np.full((count,3),np.inf),'hessian_error':np.full((count,3,3),np.inf),
                'valid':np.zeros(count,bool),'residual':np.full(count,np.inf),
                'relative_residual':np.full(count,np.inf),
                'status':np.full(count,'NEEDS_GEOMETRY:INCOMPLETE_STENCIL',object)}
        rows=np.flatnonzero(self.state.inside(points,halo=radius))
        if not len(rows):return output
        xyz=(points[rows]-self.state.min_bound)/self.state.spacing
        rounded=np.rint(xyz)
        xyz=np.where(np.abs(xyz-rounded)<=32*np.finfo(float).eps*np.maximum(1,np.abs(xyz)),rounded,xyz)
        lower=np.floor(xyz).astype(int);fraction=xyz-lower
        corners=np.asarray(list(itertools.product((0,1),repeat=3)))
        nodes=lower[:,None,:]+corners[None,:,:]
        weights=np.prod(np.where(corners[None,:,:],fraction[:,None,:],1-fraction[:,None,:]),axis=2)
        active=weights>0
        needed,inverse=np.unique(nodes[active],axis=0,return_inverse=True)
        self.stats['requested_nodes']+=len(needed)
        entries=self._fresh_entries(needed,radius)
        valid=np.ones((len(rows),8),bool)
        for key,shape in [('gradient',(3,)),('hessian',(3,3)),('gradient_error',(3,)),('hessian_error',(3,3))]:
            data=np.zeros((len(rows),8)+shape)
            data[active]=np.asarray([entries[j][key] for j in inverse])
            output[key][rows]=np.einsum('ij,ij...->i...',weights,data)
        residual=np.zeros((len(rows),8));relative=np.zeros_like(residual)
        residual[active]=np.asarray([entries[j]['residual'] for j in inverse])
        relative[active]=np.asarray([entries[j]['relative_residual'] for j in inverse])
        valid[active]=np.asarray([entries[j]['valid'] for j in inverse])
        output['valid'][rows]=valid.all(axis=1)
        output['residual'][rows]=residual.max(axis=1)
        output['relative_residual'][rows]=relative.max(axis=1)
        output['status'][rows]=np.where(valid.all(axis=1),'OK','NEEDS_GEOMETRY:NONFINITE_FIT')
        return output

    def geometry(self,points):
        points=_points_array(points);count=len(points)
        self.stats['queries']+=1;self.stats['queried_points']+=count
        estimate=self._interpolated(points,2)
        norm=np.linalg.norm(estimate['gradient'],axis=1)
        norm_error=np.linalg.norm(estimate['gradient_error'],axis=1)
        raw_value,raw_gradient=self.state.sample_with_gradient(points)
        raw_norm=np.linalg.norm(raw_gradient,axis=1)
        raw_error=64*np.finfo(float).eps*np.maximum(np.abs(raw_value),
                            self._local_raw_magnitude(points))/min(self.state.spacing)
        raw_good=np.isfinite(raw_norm)&(raw_norm>raw_error)
        normals=np.zeros((count,3));normals[raw_good]=raw_gradient[raw_good]/raw_norm[raw_good,None]
        # This short source-normal line is a SCALE COMPARISON diagnostic,
        # not a veto over a 125-node off-surface cube.  Any reversal leads to
        # an actual more-local estimate, never automatic source rejection.
        ray=points[:,None,:]+min(self.state.spacing)*np.arange(-2,3)[None,:,None]*normals[:,None,:]
        values=self.state.sample(ray.reshape(-1,3)).reshape(count,5)
        slopes=np.diff(values,axis=1)/min(self.state.spacing)
        ray_error=128*np.finfo(float).eps*np.max(np.abs(values),axis=1)/min(self.state.spacing)
        reversal=raw_good & np.all(np.isfinite(values),axis=1) & np.any(slopes < -ray_error[:,None],axis=1)
        fallback=(~estimate['valid'])|(~np.isfinite(norm))|(norm<=norm_error)|reversal
        scale=np.full(count,5,dtype=int)
        fallback_reason=np.full(count,'',object)
        fallback_reason[reversal]='source_normal_ray_reversal_scale_comparison'
        fallback_reason[(~estimate['valid'])]='incomplete_or_nonfinite_5cube'
        fallback_reason[(norm<=norm_error)|~np.isfinite(norm)]='5cube_source_gradient_unresolved'
        if fallback.any():
            rows=np.flatnonzero(fallback);local=self._interpolated(points[rows],1)
            self.stats['local_scale_comparisons']+=len(rows)
            local_norm=np.linalg.norm(local['gradient'],axis=1)
            local_error=np.linalg.norm(local['gradient_error'],axis=1)
            usable=local['valid']&np.isfinite(local_norm)&(local_norm>local_error)
            selected=rows[usable]
            for key in estimate:estimate[key][selected]=local[key][usable]
            scale[selected]=3
        norm=np.linalg.norm(estimate['gradient'],axis=1)
        norm_error=np.linalg.norm(estimate['gradient_error'],axis=1)
        valid=estimate['valid']&np.isfinite(norm)&(norm>norm_error)
        status=estimate['status'].copy()
        status[estimate['valid']&~valid]='NEEDS_GEOMETRY:SOURCE_GRADIENT_UNRESOLVED'
        # Opposed one-sided raw gradients AT a source diagnose a grid-face
        # crease. Curvature is defined here by the existing regularized jet,
        # not by demanding a unique classical gradient of piecewise-trilinear
        # phi at every interface. Preserve that finite jet and record the
        # crease; source branch membership belongs to the raw zero graph.
        ambiguous=np.zeros(count,bool)
        for row in np.flatnonzero(fallback & self._on_grid_interface(points)):
            gradients=_incident_raw_gradients(self.state,points[row])
            lengths=np.linalg.norm(gradients,axis=1)
            usable=lengths>raw_error[row]
            directions=gradients[usable]/lengths[usable,None]
            if len(directions)>1 and np.min(directions@directions.T)<-64*np.finfo(float).eps:
                ambiguous[row]=True
        status[valid]='OK'
        normal=np.full((count,3),np.nan);tangents=np.full((count,3,2),np.nan)
        curvature=np.full((count,2),np.nan);operator=np.full((count,3,3),np.nan)
        for row in np.flatnonzero(valid):
            n=estimate['gradient'][row]/norm[row];P=np.eye(3)-np.outer(n,n)
            S=-P@estimate['hessian'][row]@P/norm[row];S=(S+S.T)/2
            axis=np.eye(3)[np.argmin(np.abs(n))]
            t1=np.cross(n,axis);t1/=np.linalg.norm(t1)
            basis=np.column_stack((t1,np.cross(n,t1)))
            k,rotation=np.linalg.eigh(basis.T@S@basis)
            normal[row]=n;tangents[row]=basis@rotation;curvature[row]=k;operator[row]=S
        return {**estimate,'valid':valid,'status':status,'statuses':status,
                'normal':normal,'tangents':tangents,'curvature':curvature,
                'shape_operator':operator,'estimation_scale':scale,'fallback_reason':fallback_reason,
                'source_normal_ray_reversal':reversal,'source_medial_ambiguity':ambiguous,
                'raw_interface_crease':ambiguous,'raw_interface_crease_is_source_gate':False,
                'fit_residual_is_source_gate':False}

    query=geometry

    def _local_raw_magnitude(self,points):
        xyz=(points-self.state.min_bound)/self.state.spacing
        finite=np.all(np.isfinite(xyz),axis=1)
        lower=np.zeros((len(points),3),int)
        lower[finite]=np.clip(np.floor(xyz[finite]).astype(int),0,np.asarray(self.state.shape)-2)
        value=np.zeros(len(points))
        for corner in itertools.product((0,1),repeat=3):
            value=np.maximum(value,np.abs(self.state.phi[tuple((lower+corner).T)]))
        return value

    def _on_grid_interface(self,points):
        xyz=(points-self.state.min_bound)/self.state.spacing
        return np.any(np.abs(xyz-np.rint(xyz))<=64*np.finfo(float).eps*np.maximum(1,np.abs(xyz)),axis=1)


def _incident_raw_gradients(state,point):
    """Actual incident trilinear gradients; no fit, jitter or sign invention."""
    point=np.asarray(point,float);xyz=(point-state.min_bound)/state.spacing
    choices=[]
    for axis in range(3):
        rounded=int(np.rint(xyz[axis]))
        onface=abs(xyz[axis]-rounded)<=64*np.finfo(float).eps*max(1,abs(xyz[axis]))
        choices.append([j for j in (rounded-1,rounded) if 0<=j<state.shape[axis]-1] if onface else [int(np.floor(xyz[axis]))])
    gradients=[]
    for lower in itertools.product(*choices):
        lower=np.asarray(lower,int);fraction=xyz-lower;gradient=np.zeros(3)
        for corner in itertools.product((0,1),repeat=3):
            raw=float(state.phi[tuple(lower+corner)])
            for axis in range(3):
                weight=(1 if corner[axis] else -1)/state.spacing[axis]
                for other in range(3):
                    if other!=axis:weight*=fraction[other] if corner[other] else 1-fraction[other]
                gradient[axis]+=raw*weight
        gradients.append(gradient)
    return np.asarray(gradients).reshape(-1,3)


def _band_point_closed(mask,minimum,spacing,point):
    """Membership in the closed union of selected node control volumes."""
    xyz=(point-minimum)/spacing;choices=[];eps=np.finfo(float).eps
    for axis in range(3):
        coordinate=xyz[axis]
        if not np.isfinite(coordinate) or coordinate<0 or coordinate>mask.shape[axis]-1:return False
        shifted=coordinate+.5;rounded=np.rint(shifted)
        if abs(shifted-rounded)<=64*eps*max(1,abs(coordinate)):
            choices.append([j for j in (int(rounded)-1,int(rounded)) if 0<=j<mask.shape[axis]])
        else:choices.append([min(int(np.floor(shifted)),mask.shape[axis]-1)])
    for node in itertools.product(*choices):
        if mask[node]:return True
    return False


def _band_segments_impl(mask,minimum,spacing,starts,ends):
    """Partition every segment at all half-grid faces, without sparse probes."""
    result=np.ones(len(starts),dtype=np.bool_)
    for row in range(len(starts)):
        start=starts[row];end=ends[row]
        if not _band_point_closed(mask,minimum,spacing,start) or not _band_point_closed(mask,minimum,spacing,end):
            result[row]=False;continue
        parameters=[0.,1.]
        for axis in range(3):
            first=(start[axis]-minimum[axis])/spacing[axis]
            last=(end[axis]-minimum[axis])/spacing[axis]
            if first==last:continue
            low=min(first,last);high=max(first,last)
            for plane in range(int(np.floor(low-.5))+1,int(np.ceil(high-.5))):
                t=(plane+.5-first)/(last-first)
                if 0<t<1:parameters.append(t)
        parameters.sort()
        for first,last in zip(parameters[:-1],parameters[1:]):
            if first<last and not _band_point_closed(mask,minimum,spacing,start+((first+last)/2)*(end-start)):
                result[row]=False;break
    return result


# The Python checker above is a complete reference.  A typed implementation
# follows the same face traversal for large local batches, without fastmath.
def _band_point_typed(mask,minimum,spacing,point):
    choices=np.zeros((3,2),dtype=np.int64);counts=np.ones(3,dtype=np.int64)
    eps=np.finfo(np.float64).eps
    for axis in range(3):
        coordinate=(point[axis]-minimum[axis])/spacing[axis]
        if not np.isfinite(coordinate) or coordinate<0 or coordinate>mask.shape[axis]-1:return False
        shifted=coordinate+.5;boundary=np.rint(shifted)
        if abs(shifted-boundary)<=64*eps*max(1.,abs(coordinate)):
            first=int(boundary)-1;second=int(boundary)
            if first>=0:
                choices[axis,0]=first
                if second<mask.shape[axis]:choices[axis,1]=second;counts[axis]=2
            else:choices[axis,0]=second
        else:choices[axis,0]=min(int(np.floor(shifted)),mask.shape[axis]-1)
    for a in range(counts[0]):
        for b in range(counts[1]):
            for c in range(counts[2]):
                if mask[choices[0,a],choices[1,b],choices[2,c]]:return True
    return False


if njit is not None:_band_point_typed=njit(cache=True,fastmath=False)(_band_point_typed)


def _band_segments_typed(mask,minimum,spacing,starts,ends):
    result=np.ones(len(starts),dtype=np.bool_)
    for row in range(len(starts)):
        start=starts[row];end=ends[row]
        if not _band_point_typed(mask,minimum,spacing,start) or not _band_point_typed(mask,minimum,spacing,end):
            result[row]=False;continue
        parameters=[0.,1.]
        for axis in range(3):
            first=(start[axis]-minimum[axis])/spacing[axis];last=(end[axis]-minimum[axis])/spacing[axis]
            if first==last:continue
            low=min(first,last);high=max(first,last)
            for plane in range(int(np.floor(low-.5))+1,int(np.ceil(high-.5))):
                t=(plane+.5-first)/(last-first)
                if 0<t<1:parameters.append(t)
        parameters.sort()
        for j in range(len(parameters)-1):
            first=parameters[j];last=parameters[j+1]
            if first<last and not _band_point_typed(mask,minimum,spacing,start+((first+last)/2)*(end-start)):
                result[row]=False;break
    return result


_BAND_CHECK=(_band_segments_typed if njit is None else njit(cache=True,fastmath=False)(_band_segments_typed))


class _AdmissibleBand:
    def __init__(self,state,mask):
        mask=np.asarray(mask)
        if mask.shape!=state.shape or mask.dtype!=np.bool_:raise ValueError('admissible_band requires a boolean raw-grid mask')
        self.mask=np.ascontiguousarray(mask);self.minimum=state.min_bound;self.spacing=state.spacing
    def segments(self,starts,ends):
        starts=_points_array(starts);ends=_points_array(ends)
        if starts.shape!=ends.shape:raise ValueError('band segment arrays must have identical shape')
        return _BAND_CHECK(self.mask,self.minimum,self.spacing,starts,ends)
    def contains(self,points):return self.segments(points,points)


def _local_magnitude(state,points):
    xyz=(points-state.min_bound)/state.spacing
    lower=np.clip(np.floor(xyz).astype(int),0,np.asarray(state.shape)-2)
    magnitude=np.zeros(len(points))
    for corner in itertools.product((0,1),repeat=3):
        magnitude=np.maximum(magnitude,np.abs(state.phi[tuple((lower+corner).T)]))
    return magnitude


def _incident_cell_feasible_gradient_candidates(state, points, values):
    """Directional gradients at raw-cell interfaces, without moving the query.

    A trilinear field has multiple one-sided gradients at a face/edge/node.
    The gradient of an arbitrary incident cell may send Newton into a different
    cell, where that derivative has the wrong sign.  For each incident cell we
    keep only gradient components whose Newton direction enters its tangent
    cone, and choose the largest resulting descent derivative.  This is a
    feasible local direction, not a new fitted field or a spatial jitter.
    """
    points = _points_array(points)
    values = np.asarray(values, dtype=np.float64)
    result = [[] for _ in range(len(points))]
    coordinates = (points-state.min_bound)/state.spacing
    eps = np.finfo(np.float64).eps
    offsets = tuple(itertools.product((0, 1), repeat=3))
    for row, coordinate in enumerate(coordinates):
        rounded = np.rint(coordinate)
        interface = np.abs(coordinate-rounded) <= 64*eps*np.maximum(1., np.abs(coordinate))
        if not np.any(interface):
            continue
        choices = []
        for axis in range(3):
            if interface[axis]:
                node = int(rounded[axis])
                choices.append([j for j in (node-1, node) if 0 <= j < state.shape[axis]-1])
            else:
                choices.append([int(np.floor(coordinate[axis]))])
        candidates = []
        seen = set()
        # Keep the original incident order and exact limit at each interface.
        cells = np.asarray(list(itertools.product(*choices)), dtype=np.int64).reshape(-1, 3)
        fractions = np.where(interface, rounded-cells, coordinate-cells)
        if (_BATCH is not None and state.phi.dtype in (np.float32, np.float64)
                and np.all(cells >= 0) and np.all(cells+1 < state.shape)):
            _, gradients = _BATCH(state.phi, cells, fractions, state.spacing)
        else:
            gradients = np.zeros((len(cells), 3))
            for lower, fraction, gradient in zip(cells, fractions, gradients):
                for corner in offsets:
                    offset = np.asarray(corner)
                    raw = float(state.phi[tuple(lower+offset)])
                    weight = np.where(offset, fraction, 1-fraction)
                    for axis in range(3):
                        others = [j for j in range(3) if j != axis]
                        gradient[axis] += raw*(1 if corner[axis] else -1)*np.prod(weight[others])/state.spacing[axis]
        for lower, gradient in zip(cells, gradients):
            direction = -np.sign(values[row])*gradient
            for axis in np.flatnonzero(interface):
                if (lower[axis] == int(rounded[axis]) and direction[axis] < 0
                        or lower[axis]+1 == int(rounded[axis]) and direction[axis] > 0):
                    gradient[axis] = 0.
            norm2 = float(gradient@gradient)
            key = tuple(gradient.tolist())
            if np.all(np.isfinite(gradient)) and norm2 > 0 and key not in seen:
                seen.add(key)
                candidates.append((norm2, gradient))
        # Stable sorting keeps the original first-incident tie convention.
        # There are at most eight distinct cell directions at a 3D raw node.
        result[row] = [gradient for _, gradient in sorted(candidates, key=lambda item:item[0], reverse=True)]
    return result


def _incident_cell_feasible_gradients(state, points, values):
    candidates = _incident_cell_feasible_gradient_candidates(state, points, values)
    result = np.full(_points_array(points).shape, np.nan)
    for row, choices in enumerate(candidates):
        if choices:
            result[row] = choices[0]
    return result


def _first_cell_face_events(state, points, steps, feasible_at_interfaces=False):
    """Intersect a failed Newton segment with its first raw-grid cell face.

    Ordinary gradients use this only for strictly interior points.  A genuine
    incident-cell feasible direction may also start on a face or edge: zero
    components remain on that face, while nonzero components enter the chosen
    cell and intersect its NEXT face in the forward direction.  The point
    advances along exactly
    the original Newton direction; no proximity epsilon is enlarged and no
    arbitrary displacement/jitter is applied.  The caller must still check
    strict raw residual descent and its original physical travel constraints.
    """
    points = _points_array(points)
    steps = np.asarray(steps, dtype=np.float64)
    coordinates = (points-state.min_bound)/state.spacing
    velocity = steps/state.spacing
    rounded = np.rint(coordinates)
    eps = np.finfo(np.float64).eps
    interface = np.abs(coordinates-rounded) <= 64*eps*np.maximum(1., np.abs(coordinates))
    available = np.ones(len(points), dtype=bool) if feasible_at_interfaces else ~np.any(interface, axis=1)
    cell_coordinates = np.where(interface, rounded, coordinates)
    face = np.where(velocity > 0, np.floor(cell_coordinates)+1, np.ceil(cell_coordinates)-1)
    ratios = np.full_like(coordinates, np.inf)
    moving = velocity != 0
    np.divide(face-coordinates, velocity, out=ratios, where=moving)
    ratios[ratios <= 0] = np.inf
    fraction = np.min(ratios, axis=1)
    available &= np.isfinite(fraction) & (fraction > 0) & (fraction <= 1)
    # Dummy finite fractions make the rejected entries safe for vector reads.
    safe_fraction = np.where(available, fraction, 0.)
    trial = points+safe_fraction[:, None]*steps
    tied = available[:, None] & np.isfinite(ratios) & (np.abs(ratios-safe_fraction[:, None]) <= 64*eps*np.maximum(1., np.abs(safe_fraction[:, None])))
    # Set only the mathematically intersected coordinates to the EXACT face.
    trial = np.where(tied, state.min_bound+face*state.spacing, trial)
    return trial, available




def project_to_zero(state, points, max_distance=None, tolerance=None, max_iterations=64,
                    *, _distance_origin=None, _permit_seed_restart=True, admissible_band=None, branch_validator=None,
                    record_path=False):
    """Safeguarded local root retraction without editing or fitting raw phi.

    ``tolerance`` and ``max_distance`` use world-length units.  Convergence is
    tested by abs(phi)/|grad(phi)| so multiplying an implicit field by a scalar
    does not incorrectly turn a nonzero point into a converged source.  Returned
    ``residual`` is abs(raw phi); ``distance_residual`` reports that length test.

    This finds a local zero root; it does not certify a surface branch or claim
    globally closest points.  Kernel chart certification supplies the branch
    condition independently.

    Only if the ordinary Newton line search has no strict residual descent at
    a cell interface, incident-cell feasible gradients supply another local
    direction.  It obeys the same field, step, distance and residual checks.
    For an interior point stalled just before an interface, its original
    Newton segment is first clipped exactly to that face and checked against
    the same strict residual test.  The default 64 updates are a computational
    budget, not a physical length or a relaxed convergence test.

    A failed query whose ORIGINAL seed has multiple genuine one-sided
    gradients may retry from that same seed in deterministic descending-norm
    order, using each distinct feasible incident direction at most once (at
    most eight).  Failed attempts are discarded, and every retry step must
    strictly decrease its OWN attempt's residual.  The same 64-update default
    budget bounds each attempt, INCLUDING its first incident step; iterations
    counts total work over all attempts.  All keep the original physical
    max-distance origin.  Existing successful queries are
    untouched.  This still does not assert global closest points or select a
    kernel branch; the caller must retain its SDF-chart branch certification.
    """
    starting = _points_array(points).copy()
    original = starting.copy() if _distance_origin is None else _points_array(_distance_origin).copy()
    if len(original) != len(starting):
        raise ValueError("root distance origins must match the query array")
    result = starting.copy()
    npoints = len(starting)
    paths=[[point.copy()] for point in starting] if record_path else None
    identity_zero=np.zeros(npoints,dtype=bool)
    def record_accepted(rows):
        if paths is not None:
            for row in rows:paths[row].append(result[row].copy())
    tolerance = float(1e-7 * np.min(state.spacing) if tolerance is None else tolerance)
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be a finite positive world length")
    if max_distance is not None:
        max_distance = float(max_distance)
        if not np.isfinite(max_distance) or max_distance <= 0:
            raise ValueError("max_distance must be a finite positive world length")
    max_iterations = int(max_iterations)
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")
    band_guard = _AdmissibleBand(state,admissible_band) if admissible_band is not None else None
    band_rejection_count = np.zeros(npoints,dtype=np.int64)
    def allowed_segments(base,trial,rows):
        allowed = np.ones(len(base),bool) if band_guard is None else band_guard.segments(base,trial)
        band_rejection_count[rows[~allowed]] += 1
        return allowed
    status = np.full(npoints, "NEEDS_GEOMETRY:OUTSIDE_GRID", dtype=object)
    valid = np.zeros(npoints, dtype=bool)
    iterations = np.zeros(npoints, dtype=np.int64)
    fallback_count = np.zeros(npoints, dtype=np.int64)
    fallback_attempts = np.zeros(npoints, dtype=np.int64)
    face_event_count = np.zeros(npoints, dtype=np.int64)
    restart_count = np.zeros(npoints, dtype=np.int64)
    restart_failure_status = np.full(npoints, "", dtype=object)
    original_failure_status = np.full(npoints, "", dtype=object)
    residual = np.full(npoints, np.inf)
    distance_residual = np.full(npoints, np.inf)
    active = state.inside(starting) & state.inside(original)
    if max_distance is not None:
        active &= np.linalg.norm(starting-original, axis=1) <= max_distance
    if band_guard is not None:
        allowed_start=band_guard.contains(starting)&band_guard.contains(original)
        status[active & ~allowed_start]="NEEDS_GEOMETRY:LEFT_BAND"
        active &= allowed_start
    status[active] = "NEEDS_GEOMETRY:ITERATION_LIMIT"
    # The safeguarded Newton move crosses at most one cell diagonal per step.
    step_limit = float(np.linalg.norm(state.spacing))
    eps = np.finfo(np.float64).eps
    for iteration in range(max_iterations + 1):
        rows = np.flatnonzero(active)
        if not len(rows):
            break
        values, gradients = state.sample_with_gradient(result[rows])
        norm = np.linalg.norm(gradients, axis=1)
        arithmetic_floor=64*np.finfo(float).eps*_local_magnitude(state,result[rows])/min(state.spacing)
        good = np.isfinite(values) & np.all(np.isfinite(gradients), axis=1) & (norm > arithmetic_floor)
        # Pi(x)=x on a known exact zero: there is no divided-gradient move.
        known_zero=(values==0)&(iteration==0)&(_distance_origin is None)
        identity_zero[rows[known_zero]]=True
        residual[rows] = np.abs(values)
        distance_residual[rows[good]] = np.abs(values[good]) / norm[good]
        distance_residual[rows[known_zero]]=0.
        failed = rows[~good & ~known_zero]
        status[failed] = "NEEDS_GEOMETRY:DEGENERATE_GRADIENT"
        active[failed] = False
        converged = known_zero | (good & (distance_residual[rows] <= tolerance))
        converged_rows=rows[converged]
        branch_ok=(np.ones(len(converged_rows),dtype=bool) if branch_validator is None else
                   np.asarray(branch_validator(result[converged_rows],converged_rows),dtype=bool))
        if branch_ok.shape!=(len(converged_rows),):raise ValueError('branch_validator requires one boolean per root')
        branch_ok[identity_zero[converged_rows]]=True
        valid[converged_rows[branch_ok]]=True
        status[converged_rows[branch_ok]]="OK"
        status[converged_rows[~branch_ok]]="NEEDS_GEOMETRY:BRANCH_MISMATCH"
        active[converged_rows]=False
        if iteration == max_iterations:
            break
        moving = good & ~converged
        workrows = rows[moving]
        if not len(workrows):
            continue
        base = result[workrows].copy()
        baseline = np.abs(values[moving])
        workgradient = gradients[moving]
        worknorm = norm[moving]
        step = -values[moving, None] * workgradient / (worknorm[:, None]**2)
        step_length = np.linalg.norm(step, axis=1)
        step *= np.minimum(1.0, step_limit / np.maximum(step_length, np.finfo(float).tiny))[:, None]
        beta = np.ones(len(workrows))
        pending = np.ones(len(workrows), dtype=bool)
        saw_domain = np.zeros(len(workrows), dtype=bool)
        saw_distance = np.zeros(len(workrows), dtype=bool)
        for _ in range(24):
            local = np.flatnonzero(pending)
            if not len(local):
                break
            trial = base[local] + beta[local, None] * step[local]
            in_domain = state.inside(trial)&allowed_segments(base[local],trial,workrows[local])
            in_distance = (np.ones(len(local), dtype=bool) if max_distance is None else
                           np.linalg.norm(trial-original[workrows[local]], axis=1) <= max_distance)
            saw_domain[local] |= in_domain
            saw_distance[local] |= in_distance
            trial_value = state.sample(trial)
            # Strict residual descent is the safeguard; a relative slack is
            # used solely at floating-point convergence, not as shape gating.
            decrease = np.abs(trial_value) < baseline[local] * (1.0 - 32*eps)
            accept = in_domain & in_distance & np.isfinite(trial_value) & decrease
            accepted = local[accept]
            result[workrows[accepted]] = trial[accept]
            record_accepted(workrows[accepted])
            iterations[workrows[accepted]] += 1
            pending[accepted] = False
            beta[local[~accept]] *= 0.5
        failures = np.flatnonzero(pending)
        if len(failures):
            face_trial, available = _first_cell_face_events(state, base[failures], step[failures])
            in_domain = state.inside(face_trial)&allowed_segments(base[failures],face_trial,workrows[failures])
            in_distance = (np.ones(len(failures), dtype=bool) if max_distance is None else
                           np.linalg.norm(face_trial-original[workrows[failures]], axis=1) <= max_distance)
            trial_value = state.sample(face_trial)
            decrease = np.abs(trial_value) < baseline[failures]*(1.-32*eps)
            accept = available & in_domain & in_distance & np.isfinite(trial_value) & decrease
            accepted_work = failures[accept]
            result[workrows[accepted_work]] = face_trial[accept]
            record_accepted(workrows[accepted_work])
            iterations[workrows[accepted_work]] += 1
            face_event_count[workrows[accepted_work]] += 1
            pending[accepted_work] = False
            saw_domain[failures] |= available & in_domain
            saw_distance[failures] |= available & in_distance
        failures = np.flatnonzero(pending)
        if len(failures):
            fallback_gradients = _incident_cell_feasible_gradients(
                state, base[failures], values[moving][failures])
            fallback_norm = np.linalg.norm(fallback_gradients, axis=1)
            available = np.all(np.isfinite(fallback_gradients), axis=1) & (fallback_norm > np.finfo(float).tiny)
            eligible = failures[available]
            if len(eligible):
                gradient = fallback_gradients[available]
                fallback_step = -values[moving][eligible, None]*gradient/(fallback_norm[available, None]**2)
                length = np.linalg.norm(fallback_step, axis=1)
                fallback_step *= np.minimum(1., step_limit/np.maximum(length, np.finfo(float).tiny))[:, None]
                beta_fallback = np.ones(len(eligible))
                pending_fallback = np.ones(len(eligible), dtype=bool)
                fallback_attempts[workrows[eligible]] += 1
                for _ in range(24):
                    local = np.flatnonzero(pending_fallback)
                    if not len(local):
                        break
                    trial = base[eligible[local]]+beta_fallback[local, None]*fallback_step[local]
                    in_domain = state.inside(trial)&allowed_segments(base[eligible[local]],trial,workrows[eligible[local]])
                    in_distance = (np.ones(len(local), dtype=bool) if max_distance is None else
                                   np.linalg.norm(trial-original[workrows[eligible[local]]], axis=1) <= max_distance)
                    saw_domain[eligible[local]] |= in_domain
                    saw_distance[eligible[local]] |= in_distance
                    trial_value = state.sample(trial)
                    decrease = np.abs(trial_value) < baseline[eligible[local]]*(1.-32*eps)
                    accept = in_domain & in_distance & np.isfinite(trial_value) & decrease
                    accepted_local = local[accept]
                    accepted_work = eligible[accepted_local]
                    result[workrows[accepted_work]] = trial[accept]
                    record_accepted(workrows[accepted_work])
                    iterations[workrows[accepted_work]] += 1
                    fallback_count[workrows[accepted_work]] += 1
                    pending[accepted_work] = False
                    pending_fallback[accepted_local] = False
                    beta_fallback[local[~accept]] *= .5
                # A query can be on one face while approaching ANOTHER face.
                # Its feasible gradient remains on the first face; clip this
                # same direction exactly to the first new forward boundary.
                unresolved = np.flatnonzero(pending_fallback)
                if len(unresolved):
                    work = eligible[unresolved]
                    face_trial, face_available = _first_cell_face_events(
                        state, base[work], fallback_step[unresolved], feasible_at_interfaces=True)
                    in_domain = state.inside(face_trial)&allowed_segments(base[work],face_trial,workrows[work])
                    in_distance = (np.ones(len(work), dtype=bool) if max_distance is None else
                                   np.linalg.norm(face_trial-original[workrows[work]], axis=1) <= max_distance)
                    trial_value = state.sample(face_trial)
                    decrease = np.abs(trial_value) < baseline[work]*(1.-32*eps)
                    accept = face_available & in_domain & in_distance & np.isfinite(trial_value) & decrease
                    accepted_work = work[accept]
                    result[workrows[accepted_work]] = face_trial[accept]
                    record_accepted(workrows[accepted_work])
                    iterations[workrows[accepted_work]] += 1
                    face_event_count[workrows[accepted_work]] += 1
                    pending[accepted_work] = False
                    saw_domain[work] |= face_available & in_domain
                    saw_distance[work] |= face_available & in_distance
        failures = np.flatnonzero(pending)
        for j in failures:
            row = workrows[j]
            active[row] = False
            if not saw_domain[j]:
                status[row] = ("NEEDS_GEOMETRY:LEFT_BAND" if band_guard is not None and band_rejection_count[row]>0
                               else "NEEDS_GEOMETRY:LEFT_GRID")
            elif max_distance is not None and not saw_distance[j]:
                status[row] = "NEEDS_GEOMETRY:DISTANCE_LIMIT"
            elif max_distance is not None and np.linalg.norm(base[j]-original[row]) >= max_distance*(1-1e-8):
                status[row] = "NEEDS_GEOMETRY:DISTANCE_LIMIT"
            else:
                status[row] = "NEEDS_GEOMETRY:NO_RESIDUAL_DESCENT"
    # The original attempt above is unchanged.  Only independent failed
    # retries are scheduled together, by each query's candidate ordinal.
    # Each query retains its stable candidate order, original distance origin,
    # scalar initial dot/norm arithmetic, 24 beta tests and bounded attempts.
    output = {"points": result, "valid": valid, "residual": residual,
            "distance_residual": distance_residual, "iterations": iterations,
            "status": status, "tolerance": tolerance,
            "fallback_count": fallback_count, "fallback_attempts": fallback_attempts,
            "face_event_count": face_event_count, "numerical_iteration_budget": max_iterations,
            "restart_count": restart_count, "restart_failure_status": restart_failure_status,
            "original_failure_status": original_failure_status,
            "numerical_budget_scope": "per attempt; one original plus at most eight distinct incident retries"}
    output['band_rejection_count']=band_rejection_count
    output['admissible_band_enforced']=band_guard is not None
    output['same_branch_validator_enforced']=branch_validator is not None
    output['identity_zero']=identity_zero
    def finish():
        if paths is not None:output['paths']=[np.asarray(path,dtype=float) for path in paths]
        return output
    if not _permit_seed_restart:return finish()
    max_iterations=int(max_iterations)
    can_retry=(~output['valid'] & state.inside(starting) & (max_iterations>=2)
               & np.isin(output['status'],['NEEDS_GEOMETRY:NO_RESIDUAL_DESCENT',
                         'NEEDS_GEOMETRY:DEGENERATE_GRADIENT','NEEDS_GEOMETRY:ITERATION_LIMIT',
                         'NEEDS_GEOMETRY:LEFT_BAND']))
    if band_guard is not None:can_retry &= band_guard.contains(starting)&band_guard.contains(original)
    retry_rows=np.flatnonzero(can_retry)
    if not len(retry_rows):return finish()
    seed_values=state.sample(starting[retry_rows])
    candidates=_incident_cell_feasible_gradient_candidates(state,starting[retry_rows],seed_values)
    for local,choices in enumerate(candidates):
        if choices:
            row=retry_rows[local]
            output['original_failure_status'][row]=output['status'][row]
    step_limit=float(np.linalg.norm(state.spacing))
    epsilon=np.finfo(np.float64).eps
    for ordinal in range(max((len(row) for row in candidates),default=0)):
        local_rows=np.array([i for i,row in enumerate(candidates)
                            if len(row)>ordinal and not output['valid'][retry_rows[i]]],dtype=np.int64)
        if not len(local_rows):continue
        rows=retry_rows[local_rows]
        directions=np.empty((len(rows),3),dtype=np.float64)
        # Preserve the original scalar BLAS dot/norm rounding.  Only the costly
        # residual searches and subsequent root solves are evaluated in batch.
        for j,local in enumerate(local_rows):
            gradient=candidates[local][ordinal]
            norm2=float(gradient@gradient)
            direction=-seed_values[local]*gradient/norm2
            direction*=min(1.,step_limit/max(float(np.linalg.norm(direction)),np.finfo(float).tiny))
            directions[j]=direction
        beta=np.ones(len(rows))
        pending=np.ones(len(rows),dtype=bool)
        accepted_seeds=np.empty((len(rows),3),dtype=np.float64)
        accepted=np.zeros(len(rows),dtype=bool)
        for _ in range(24):
            work=np.flatnonzero(pending)
            if not len(work):break
            trial=starting[rows[work]]+beta[work,None]*directions[work]
            in_distance=(np.ones(len(work),dtype=bool) if max_distance is None else
                         np.array([np.linalg.norm(trial[j]-original[rows[work[j]]])<=max_distance
                                   for j in range(len(work))],dtype=bool))
            trial_values=state.sample(trial)
            valid=(state.inside(trial)&allowed_segments(starting[rows[work]],trial,rows[work])&in_distance&np.isfinite(trial_values)
                   &(np.abs(trial_values)<np.abs(seed_values[local_rows[work]])*(1.-32*epsilon)))
            successful=work[valid]
            accepted_seeds[successful]=trial[valid]
            accepted[successful]=True
            pending[successful]=False
            beta[work[~valid]]*=.5
        successes=np.flatnonzero(accepted)
        if not len(successes):continue
        selected=rows[successes]
        output['restart_count'][selected]+=1
        retry=project_to_zero(state,accepted_seeds[successes],max_distance=max_distance,
                  tolerance=output['tolerance'],max_iterations=max_iterations-1,
                  _distance_origin=original[selected],_permit_seed_restart=False,
                  admissible_band=admissible_band,
                  branch_validator=(None if branch_validator is None else
                    lambda p,local_rows,global_rows=selected:branch_validator(p,global_rows[local_rows])),
                  record_path=record_path)
        output['iterations'][selected]+=1+retry['iterations']
        for key in ('fallback_count','fallback_attempts','face_event_count','band_rejection_count'):
            output[key][selected]+=retry[key]
        valid=retry['valid']
        if valid.any():
            success_rows=selected[valid]
            for key in ('points','valid','residual','distance_residual','status'):
                output[key][success_rows]=retry[key][valid]
            if paths is not None:
                for row,local_row in zip(success_rows,np.flatnonzero(valid)):
                    paths[row]=[starting[row].copy()]+[p.copy() for p in retry['paths'][local_row]]
        failed=~valid
        if failed.any():
            output['restart_failure_status'][selected[failed]]=retry['status'][failed]
    return finish()
