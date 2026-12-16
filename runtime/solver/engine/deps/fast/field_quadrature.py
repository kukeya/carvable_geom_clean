"""Triangle-free trilinear zero-surface quadrature with moving-domain derivatives.

Three axis projections are combined with n_k^2 partition of unity. Thus the
height weight is |phi_k|/|grad phi|, bounded by one, rather than a singular
inverse normal component. For each projection, bilinear endpoint zero curves
partition the transverse square into height-valid intervals. Regular endpoints are differentiated in the current corner values.
Coincident endpoints use the explicit cell-face transport in field_face_flux,
avoiding loss of a first variation when a projected interval has zero width.
"""
from __future__ import annotations
import itertools
import numpy as np
import torch

CORNERS=np.array(list(itertools.product((0,1),repeat=3)),dtype=np.int64)
LOOKUP={tuple(c):i for i,c in enumerate(CORNERS)}

def cut_cells(phi):
    p=np.asarray(phi)
    low=np.full(np.array(p.shape)-1,np.inf)
    high=np.full_like(low,-np.inf)
    for c in CORNERS:
        view=p[tuple(slice(int(a),int(a)+int(n)-1) for a,n in zip(c,p.shape))]
        np.minimum(low,view,out=low);np.maximum(high,view,out=high)
    return np.argwhere((low<=0)&(high>=0)&(high>low))

def cell_nodes(cells,shape):
    return np.ravel_multi_index((cells[:,None,:]+CORNERS).reshape(-1,3).T,shape).reshape(-1,8)

def q1(frac,spacing):
    c=torch.as_tensor(CORNERS,device=frac.device)
    w=torch.where(c[None,:,:]>0,frac[:,None,:],1-frac[:,None,:])
    shape=w.prod(dim=2)
    derivatives=[]
    for k in range(3):
        other=[j for j in range(3) if j!=k]
        derivatives.append((2*c[:,k]-1)[None,:]*w[:,:,other[0]]*w[:,:,other[1]]/spacing[k])
    return shape,torch.stack(derivatives,dim=2)

def _safe_linear_root(numerator,denominator,scale=None):
    # Value 1 represents an inactive breakpoint, merged with the upper endpoint.
    result=torch.ones_like(numerator)
    tolerance=0. if scale is None else 64*np.finfo(float).eps*scale
    good=torch.abs(denominator)>tolerance
    ids=torch.nonzero(good,as_tuple=True)[0]
    if len(ids):
        value=-numerator[ids]/denominator[ids]
        keep=(value>0)&(value<1)&torch.isfinite(value)
        result=result.index_put((ids[keep],),value[keep])
    return result

def _quadratic_roots(p0,p1,p2,tolerance):
    roots=torch.ones((len(p0),2),device=p0.device,dtype=p0.dtype)
    linear=(torch.abs(p2)<=tolerance)&(torch.abs(p1)>tolerance)
    ids=torch.nonzero(linear,as_tuple=True)[0]
    if len(ids):
        value=-p0[ids]/p1[ids];keep=(value>0)&(value<1)&torch.isfinite(value)
        roots=roots.index_put((ids[keep],torch.zeros_like(ids[keep])),value[keep])
    disc=p1*p1-4*p2*p0
    disc_error=64*np.finfo(float).eps*(p1*p1+4*torch.abs(p2*p0))
    ids=torch.nonzero((torch.abs(p2)>tolerance)&(disc>disc_error),as_tuple=True)[0]
    if len(ids):
        b=p1[ids];d=torch.sqrt(disc[ids])
        q=-.5*(b+torch.where(b>=0,d,-d))
        v1=q/p2[ids]
        validq=q!=0
        v2=torch.ones_like(q)
        sub=torch.nonzero(validq,as_tuple=True)[0]
        if len(sub):v2=v2.index_put((sub,),p0[ids[sub]]/q[sub])
        for k,value in enumerate((v1,v2)):
            keep=(value>0)&(value<1)&torch.isfinite(value)
            roots=roots.index_put((ids[keep],torch.full_like(ids[keep],k)),value[keep])
    return roots

def _bilinear_coefficients(values,axis,side):
    u,v=[k for k in range(3) if k!=axis]
    ids=[]
    for a,b in [(0,0),(1,0),(0,1),(1,1)]:
        c=[0,0,0];c[axis]=side;c[u]=a;c[v]=b;ids.append(LOOKUP[tuple(c)])
    f00,f10,f01,f11=[values[:,j] for j in ids]
    return torch.stack([f00,f10-f00,f01-f00,f11-f10-f01+f00],dim=1)

def surface_quadrature(phi_flat,cells,shape,minimum,spacing,order=3):
    """Return points, positive physical area weights and current Q1 coordinates.

    No Marching Cubes table, mesh vertices or triangle areas are used.
    """
    device=phi_flat.device;dtype=phi_flat.dtype
    ids=cell_nodes(cells,shape)
    node_ids=torch.as_tensor(ids,device=device)
    vals=phi_flat[node_ids]
    h=torch.as_tensor(spacing,device=device,dtype=dtype)
    origin=torch.as_tensor(minimum+cells*np.asarray(spacing),device=device,dtype=dtype)
    gx,gw=np.polynomial.legendre.leggauss(order)
    gx=torch.tensor((gx+1)/2,device=device,dtype=dtype)
    gw=torch.tensor(gw/2,device=device,dtype=dtype)
    outputs=[]
    flux_masks=[]
    roundoff=64*np.finfo(float).eps
    for axis in range(3):
        a=_bilinear_coefficients(vals,axis,0)
        b=_bilinear_coefficients(vals,axis,1)
        delta=b-a
        axis_signal=torch.stack([delta[:,0],delta[:,0]+delta[:,1],
                                 delta[:,0]+delta[:,2],delta.sum(dim=1)],dim=1).abs().amax(dim=1)
        axis_resolved=axis_signal>roundoff*vals.abs().amax(dim=1)
        cuts=[torch.zeros(len(cells),device=device,dtype=dtype),
              torch.ones(len(cells),device=device,dtype=dtype)]
        value_scale=vals.abs().amax(dim=1)
        for co in (a,b):
            cuts.extend([_safe_linear_root(co[:,0],co[:,1],value_scale),
                         _safe_linear_root(co[:,0]+co[:,2],co[:,1]+co[:,3],value_scale)])
        p0=a[:,0]*b[:,2]-b[:,0]*a[:,2]
        p1=a[:,0]*b[:,3]+a[:,1]*b[:,2]-b[:,0]*a[:,3]-b[:,1]*a[:,2]
        p2=a[:,1]*b[:,3]-b[:,1]*a[:,3]
        qr=_quadratic_roots(p0,p1,p2,roundoff*a.abs().sum(dim=1)*b.abs().sum(dim=1))
        cuts.extend([qr[:,0],qr[:,1]])
        cu=torch.sort(torch.stack(cuts,dim=1),dim=1).values
        lo,hi=cu[:,:-1],cu[:,1:]
        degenerate=((hi-lo<=roundoff)&(lo>roundoff)&(hi<1-roundoff)).any(dim=1).detach()
        flux_masks.append(degenerate)
        ci,interval=torch.nonzero((hi-lo>roundoff)&axis_resolved[:,None],as_tuple=True)
        if not len(ci):continue
        raw_widths=hi[ci,interval]-lo[ci,interval]
        widths=torch.where(degenerate[ci],raw_widths.detach(),raw_widths)
        raw_start=lo[ci,interval]
        start=torch.where(degenerate[ci],raw_start.detach(),raw_start)
        us=(start[:,None]+widths[:,None]*gx).reshape(-1)
        wu=(widths[:,None]*gw).reshape(-1)
        ci=ci.repeat_interleave(order)
        aa=a[ci];bb=b[ci]
        av0=aa[:,0]+aa[:,1]*us;av1=aa[:,2]+aa[:,3]*us
        bv0=bb[:,0]+bb[:,1]*us;bv1=bb[:,2]+bb[:,3]*us
        cv=torch.sort(torch.stack([torch.zeros_like(us),torch.ones_like(us),
                                  _safe_linear_root(av0,av1,value_scale[ci]),
                                  _safe_linear_root(bv0,bv1,value_scale[ci])],dim=1),dim=1).values
        vl,vh=cv[:,:-1],cv[:,1:];mid=(vl+vh)/2
        va=av0[:,None]+av1[:,None]*mid
        vb=bv0[:,None]+bv1[:,None]*mid
        diff=vb-va
        valid=diff!=0
        # A half-open height cell owns roots at zero, not at one.
        root_mid=torch.zeros_like(diff)
        rr,ss=torch.nonzero(valid,as_tuple=True)
        root_mid=root_mid.index_put((rr,ss),-va[rr,ss]/diff[rr,ss])
        valid &= (root_mid>=0)&(root_mid<1)&(vh-vl>roundoff)
        rr,ss=torch.nonzero(valid,as_tuple=True)
        if not len(rr):continue
        raw_width=vh[rr,ss]-vl[rr,ss]
        deg=degenerate[ci[rr]]
        width=torch.where(deg,raw_width.detach(),raw_width)
        raw_start=vl[rr,ss];start=torch.where(deg,raw_start.detach(),raw_start)
        vs=(start[:,None]+width[:,None]*gx).reshape(-1)
        wv=(width[:,None]*gw).reshape(-1)
        uu=us[rr].repeat_interleave(order)
        weight_uv=wu[rr].repeat_interleave(order)*wv
        cell=ci[rr].repeat_interleave(order)
        aa=a[cell];bb=b[cell]
        endpoint_a=aa[:,0]+aa[:,1]*uu+(aa[:,2]+aa[:,3]*uu)*vs
        endpoint_b=bb[:,0]+bb[:,1]*uu+(bb[:,2]+bb[:,3]*uu)*vs
        denom=endpoint_b-endpoint_a
        if bool(torch.any(denom==0)):
            raise RuntimeError('IMPLICIT_QUADRATURE: nonunique height root inside a valid interval')
        height=-endpoint_a/denom
        transverse=[k for k in range(3) if k!=axis]
        fractions=[None,None,None]
        fractions[axis]=height;fractions[transverse[0]]=uu;fractions[transverse[1]]=vs
        frac=torch.stack(fractions,dim=1)
        if bool(torch.any((frac < -1e-10)|(frac>1+1e-10))):
            raise RuntimeError('IMPLICIT_QUADRATURE: root escaped its partition')
        N,dN=q1(frac,h)
        raw_gradient=torch.einsum('qi,qik->qk',vals[cell],dN)
        norm=torch.linalg.norm(raw_gradient,dim=1)
        if bool(torch.any(norm==0)):
            raise RuntimeError('IMPLICIT_QUADRATURE: singular zero surface')
        partition_jacobian=torch.abs(raw_gradient[:,axis])/norm
        weights=weight_uv*h[transverse[0]]*h[transverse[1]]*partition_jacobian
        points=origin[cell]+frac*h
        outputs.append((points,weights,cell,N,dN,raw_gradient,frac))
    if not outputs:
        raise RuntimeError('IMPLICIT_QUADRATURE: no surface nodes; zero set unresolved')
    return {'points':torch.cat([o[0] for o in outputs]),
            'weights':torch.cat([o[1] for o in outputs]),
            'cell':torch.cat([o[2] for o in outputs]),
            'N':torch.cat([o[3] for o in outputs]),
            'dN':torch.cat([o[4] for o in outputs]),
            'raw_gradient':torch.cat([o[5] for o in outputs]),
            'fractions':torch.cat([o[6] for o in outputs]),
            'cell_node_ids':node_ids,'cells':cells,'axis_flux_masks':torch.stack(flux_masks,dim=1),
            'diagnostics':{'kind':'three-axis height graphs with normal-squared partition of unity',
                           'gauss_order':order,'cut_cells':len(cells),
                           'quadrature_points':sum(len(o[0]) for o in outputs),
                           'triangles_used':0,'moving_integration_bounds_differentiated':'AD on regular charts; Reynolds flux at coincident cuts',
                           'reynolds_transport_charts':int(torch.stack(flux_masks,dim=1).sum().detach().cpu())}}
