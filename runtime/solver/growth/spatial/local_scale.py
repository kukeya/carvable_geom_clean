"""Local support and amplitude grow together; narrow geometry stays conservative."""
import numpy as np
from scipy.spatial import cKDTree


def interior_span(field,points,normals,radius):
    """First sampled inward exit, up to 2R; a scale estimate, not a certificate."""
    p=np.asarray(points,float);n=np.asarray(normals,float)
    h=float(np.min(field.spacing));step=min(h/4,radius/16)
    distances=np.linspace(step,2*radius,max(2,int(np.ceil(2*radius/step))))
    span=np.full(len(p),2*radius);active=np.arange(len(p));previous=np.zeros(len(p))
    for t in distances:
        if not len(active):break
        value=field.sample(p[active]-t*n[active])
        escaped=(value>=0)|~np.isfinite(value)
        # Use last known interior location: do not overestimate through a crossing.
        span[active[escaped]]=previous[active[escaped]]
        previous[active[~escaped]]=t
        active=active[~escaped]
    return span


def scale_geometry(points,normals,curvature,field,reachable_points,ell,radius,theta,gmax,request):
    p=np.asarray(points,float);curvature=np.asarray(curvature,float)
    if len(reachable_points):distance=cKDTree(reachable_points).query(p,workers=1)[0]
    else:distance=np.full(len(p),np.inf)
    # The taper has support 3 radii; reserve one grid-cell diagonal for sampling.
    collar=np.maximum(distance-np.linalg.norm(field.spacing),0)/3
    span=interior_span(field,p,normals,radius)
    width=np.maximum(ell,np.minimum(np.minimum(radius,collar),span/2))
    radii=width[:,None]/np.hypot(1.,width[:,None]*curvature/theta)
    old_radii=ell/np.hypot(1.,ell*curvature/theta)
    capacity=np.sqrt(np.e)*gmax*np.min(radii,axis=1)
    old_capacity=np.sqrt(np.e)*gmax*np.min(old_radii,axis=1)
    requests=request*width/ell
    amplitude=capacity*np.tanh(requests/capacity)
    old_amplitude=old_capacity*np.tanh(request/old_capacity)
    return dict(width=width,radii=radii,capacity=capacity,requested=requests,amplitude=amplitude,
                old_radii=old_radii,old_amplitude=old_amplitude,gain=amplitude/old_amplitude,
                reachable_distance=distance,inward_span=span)
