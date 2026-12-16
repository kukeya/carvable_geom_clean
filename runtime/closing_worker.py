"""Session-local fVDB invocation. The exact release operations share the primary CUDA context."""
import os
import sys
import math
from .meshing import ClosingGrid, deterministic_marching_cubes

class ClosingWorker:
    def __init__(self,runtime,cfg,gpu,cache):
        import torch, fvdb, cupy
        sys.path.insert(0,str(runtime/'growth/evolution'))
        from interface import redistance
        from correct_r_band import repair_from_fvdb
        self.redistance=redistance
        self.repair=repair_from_fvdb
        self.extract=deterministic_marching_cubes
        self.cfg=cfg
        self.requests=0
        self.residency=[]
        self.raw=torch.empty((cfg.resolution,)*3,dtype=torch.float32,device='cuda')
        warm=fvdb.Grid.from_dense([8]*3,device='cuda')
        self.extract(warm,warm.ijk,warm.reinitialize_sdf(warm.ijk[:,0].float()-3.5,band=3,smooth=0,order=3))
        torch.cuda.synchronize()
        self.ready=dict(pid=os.getpid(),python=sys.version,torch=torch.__version__,
                        cuda=torch.version.cuda,cupy=cupy.__version__,fvdb=fvdb.__version__,
                        mode='in-process',radius=cfg.radius,band=cfg.closing_band_cells,
                        meshing='unique-edge-fp64-v1')
        self.d0=None

    def bind(self,seed):
        import torch,numpy as np
        edge=self.cfg.closing_band_cells*self.cfg.pitch
        self.d0=torch.from_numpy(np.clip(seed,-edge,edge)).cuda()
        torch.cuda.synchronize()

    def request(self,value):
        import numpy as np,torch,fvdb,trimesh
        # No host IPC. The upstream reference produces a CPU array. CUDA still needs its H2D copy.
        self.residency.append(dict(live=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved()))
        n,h,r,band=self.cfg.resolution,self.cfg.pitch,self.cfg.radius,self.cfg.closing_band_cells
        raw=self.raw
        raw.copy_(torch.from_numpy(value))
        mask=(raw<band*h)|(self.d0<band*h)
        grid=fvdb.Grid.from_dense([n]*3,mask=mask,voxel_size=1.,origin=0.,device='cuda')
        c=grid.ijk
        values=raw[c[:,0],c[:,1],c[:,2]]/h
        initial=self.d0[c[:,0],c[:,1],c[:,2]]/h
        source=self.redistance(grid,values,c,n,band,True)
        surface=ClosingGrid(grid,c,self.extract)
        offset,correction=self.repair(surface,values,source,c,r,h)
        signed=self.redistance(grid,torch.minimum(offset,initial),c,n,band,True)
        dv,df,_=surface.marching_cubes(signed)
        v=dv.cpu().numpy().astype(float)*h-1
        f=df.cpu().numpy().astype(np.int64)
        torch.cuda.synchronize()
        if trimesh.Trimesh(v,f,process=False).volume<0:
            f=f[:,::-1].copy()
        self.requests+=1
        self.cap_mm=correction['cap_mm']
        if not math.isclose(self.cap_mm,self.cfg.closing_cap_mm,rel_tol=0.,abs_tol=1.e-10):
            raise ValueError('outer distance cutoff disagrees with tool')
        return v,f,dict(D_vertices=len(v),D_faces=len(f),r_band_offset_correction=correction,
                        active_nodes=grid.num_voxels)

    def close(self):
        self.d0=self.raw=None
