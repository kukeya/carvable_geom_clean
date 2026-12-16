"""A geometry-preserving RETURN projection around an SDF redistance call.

All corners of every cut cell keep their input scalar values; signs elsewhere
are retained. Thus MC/tetra zero crossings are unchanged by redistancing.
This is not claimed to be a subcell-corrected eikonal solver or an exact SDF.
Independent continuous-D/material audits still decide acceptance.
"""
import torch
def cut_cell_corners(dense):
    n=dense.shape[0];shape=(n-1,)*3;negative=torch.ones(shape,device=dense.device,dtype=torch.bool);positive=negative.clone()
    for x in range(2):
      for y in range(2):
       for z in range(2):
        v=dense[x:x+n-1,y:y+n-1,z:z+n-1];negative&=v<0;positive&=v>0
    cut=~(negative|positive);del negative,positive
    pinned=torch.zeros_like(dense,dtype=torch.bool)
    for x in range(2):
      for y in range(2):
       for z in range(2):pinned[x:x+n-1,y:y+n-1,z:z+n-1]|=cut
    return pinned
def redistance(grid,values,coords,resolution,band,preserve):
    pinned=None
    if preserve:
        dense=torch.full((resolution,)*3,float(band),device=values.device,dtype=values.dtype);dense[coords[:,0],coords[:,1],coords[:,2]]=values
        mask=cut_cell_corners(dense);pinned=mask[coords[:,0],coords[:,1],coords[:,2]];del dense,mask
    result=grid.reinitialize_sdf(values,band=band,smooth=0,order=3)
    if preserve:
        changed=((result<0)!=(values<0))|((result==0)&(values!=0))|(values==0)
        result=torch.where(pinned|changed,values,result)
    return result
