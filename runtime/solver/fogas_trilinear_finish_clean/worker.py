"""Local binary memfd transport. Requests carry shape/dtype metadata only."""
import array
import ctypes
import json
import mmap
import os
import socket

import numpy as np


def send(sock, metadata, arrays):
    items = {}
    total = 0
    buffers = []
    for key,value in arrays.items():
        a = np.ascontiguousarray(value)
        if a.dtype.hasobject:
            raise ValueError("object arrays cannot cross binary IPC")
        offset = (total+63)//64*64
        items[key] = [a.shape, a.dtype.str, offset]
        total = offset+a.nbytes
        buffers.append((offset,a))
    if hasattr(os,'memfd_create'):
        fd=os.memfd_create("fogas-fvdb",1)
    else:
        # Both legacy conda Pythons were built on headers predating the
        # Python wrapper. The Linux host exports memfd_create through libc.
        c=ctypes.CDLL(None,use_errno=True)
        c.memfd_create.argtypes=[ctypes.c_char_p,ctypes.c_uint]
        fd=c.memfd_create(b"fogas-fvdb",1)
        if fd<0:
            raise OSError(ctypes.get_errno(),'memfd_create')
    try:
        os.ftruncate(fd,max(1,total))
        with mmap.mmap(fd,max(1,total)) as mapping:
            for offset,a in buffers:
                if a.size:
                    np.ndarray(a.shape,a.dtype,buffer=mapping,offset=offset)[...] = a
        msg=json.dumps(dict(meta=metadata, arrays=items, size=max(1,total)),allow_nan=False).encode()
        if len(msg)>65535:
            raise ValueError("IPC control metadata too large")
        sock.sendmsg([msg],[(socket.SOL_SOCKET,socket.SCM_RIGHTS,array.array('i',[fd]))])
    finally:
        os.close(fd)


def receive(sock):
    fd_size=array.array('i').itemsize
    data,control,flags,_=sock.recvmsg(65536,socket.CMSG_SPACE(fd_size),getattr(socket,'MSG_CMSG_CLOEXEC',0x40000000))
    if not data:
        raise EOFError("fVDB peer closed")
    if flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC):
        raise ValueError("truncated fVDB IPC")
    fds=array.array('i')
    for level,kind,payload in control:
        if level==socket.SOL_SOCKET and kind==socket.SCM_RIGHTS:
            fds.frombytes(payload[:len(payload)//fd_size*fd_size])
    if len(fds)!=1:
        for fd in fds: os.close(fd)
        raise ValueError("expected exactly one fVDB memfd")
    try:
        body=json.loads(data)
        with mmap.mmap(fds[0],body['size'],access=mmap.ACCESS_READ) as mapping:
            arrays={key:np.ndarray(tuple(shape),np.dtype(dtype),buffer=mapping,offset=offset).copy()
                    for key,(shape,dtype,offset) in body['arrays'].items()}
        return body['meta'],arrays
    finally:
        os.close(fds[0])

"""Projected red/black SOR on a one-grid fVDB GridBatch in the persistent worker."""
from time import perf_counter



def psor(arrays, params):
    """Coordinates are global integer node indices, active rows in payload order."""
    steps = int(params['steps'])
    if not 20 <= steps <= 40:
        raise ValueError('expected 20–40 SOR sweeps')
    start = perf_counter()
    ijk = torch.as_tensor(arrays['ijk'],device='cuda',dtype=torch.int32)
    upper = torch.as_tensor(arrays['upper'],device='cuda',dtype=torch.float64)
    edges = torch.as_tensor(arrays['neighbor_obstacles'],device='cuda',dtype=torch.float64)
    scale = torch.as_tensor(arrays['scale'],device='cuda',dtype=torch.float64)
    if ijk.shape != (len(upper),3) or edges.shape != (len(upper),6) or scale.shape != upper.shape:
        raise ValueError('inconsistent sparse PSOR input shapes')
    grid = fvdb.GridBatch.from_ijk(fvdb.JaggedTensor([ijk]),voxel_sizes=params['h'],origins=0.)
    def lookup(coords):
        return grid.ijk_to_index(fvdb.JaggedTensor([coords.contiguous()])).jdata.long()
    indices = lookup(ijk)
    if grid.total_voxels != len(upper):
        raise ValueError('duplicate active PSOR node')
    xyz = torch.eye(3,device='cuda',dtype=torch.int32)
    offsets = torch.cat((-xyz,xyz))
    neighbours = lookup((ijk[:,None,:] + offsets[None,:,:]).reshape(-1,3)).reshape(-1,6)
    state = torch.empty_like(upper)
    state[indices] = upper
    lower = upper - float(params['cap_mm']) * scale
    coupling = 6. * scale * torch.where(edges[:,5] <= edges[:,2],1.5,1.)
    parity = ijk.sum(dim=1) & 1
    colors = []
    for side in (0,1):
        rows = torch.where(parity == side)[0]
        near = neighbours[rows]
        colors.append((indices[rows],near.clamp_min(0),near>=0,edges[rows],lower[rows],
                       upper[rows],coupling[rows]))
    torch.cuda.synchronize()
    topology_seconds = perf_counter()-start
    for _ in range(steps):
        for ids, near, valid, outside, lo, hi, weight in colors:
            mean = torch.where(valid,state[near],outside).mean(1)
            proposed = (hi + weight*mean) / (1.+weight)
            state[ids] = torch.clamp(state[ids] + 1.4*(proposed-state[ids]), min=lo,max=hi)
    result = state[indices].cpu().numpy()
    return {'values':result}, dict(fvdb_operator='GridBatch.from_ijk + ijk_to_index',
                                  topology_nodes=len(indices), topology_s=topology_seconds,
                                  solve_s=perf_counter()-start-topology_seconds)

"""Py3.11 / fVDB resident sparse topology server."""
import importlib.metadata
import os
import platform
import socket
import sys
from time import perf_counter
import traceback

import numpy as np




def _grid(ijk):
    return fvdb.GridBatch.from_ijk(fvdb.JaggedTensor([ijk]), voxel_sizes=[.05]*3, origins=[0.]*3)


def topology(arrays, params):
    start=perf_counter()
    device=torch.device('cuda')
    raw=torch.from_numpy(arrays['seed_bricks']).to(device)
    old=torch.from_numpy(arrays['seed_baseline']).to(device)
    keys=torch.from_numpy(arrays['seed_keys']).to(device)
    offsets=torch.cartesian_prod(*(torch.arange(17,device=device,dtype=torch.int32),)*3)
    nodes=(keys[:,None,:]*16+offsets).reshape(-1,3)
    grid=_grid(nodes)
    mapped=grid.ijk_to_index(fvdb.JaggedTensor([nodes])).jdata
    canonical=grid.ijk.jdata
    values=torch.empty(len(canonical),device=device)
    old_values=torch.empty_like(values)
    values[mapped]=raw.reshape(-1)
    old_values[mapped]=old.reshape(-1)
    # Inspect each owned voxel once. Reading fVDB's topology map in brick
    # order reuses the 8 shared indices for every adjacent interpolation cell.
    maps=mapped.reshape(-1,17,17,17)
    corners=list(np.ndindex(2,2,2))
    lower=torch.full((len(keys),16,16,16),float('inf'),device=device)
    upper=-lower
    low0=lower.clone()
    high0=upper.clone()
    edited=torch.zeros_like(lower,dtype=torch.bool)
    for a,b,c in corners:
        idx=maps[:,a:a+16,b:b+16,c:c+16]
        u=values[idx]; b0=old_values[idx]
        lower=torch.minimum(lower,u); upper=torch.maximum(upper,u)
        low0=torch.minimum(low0,b0); high0=torch.maximum(high0,b0)
        edited |= (b0-u)>1.e-6
    zeros=(lower<=0)&(upper>=0)
    changed=edited & (zeros|((low0<=0)&(high0>=0)))
    if params.get('exact_baseline',False):
        zeros &= edited
    bid,x,y,z=torch.where(zeros)
    ijk=keys[bid]*16+torch.stack((x,y,z),1).int()
    coeff=torch.stack([values[maps[bid,x+a,y+b,z+c]] for a,b,c in corners],1)
    bid2,a,b,c=torch.where(changed)
    changes=keys[bid2]*16+torch.stack((a,b,c),1).int()
    if not len(ijk):
        vertices=torch.empty((0,3),dtype=torch.float64,device=device)
        faces=torch.empty((0,3),dtype=torch.int32,device=device)
    else:
        mc_grid=grid;mc_values=values;mc_nodes=canonical
        if params.get('exact_baseline',False):
            owned=ijk[:,None,:]+torch.tensor(corners,device=device,dtype=torch.int32)[None]
            mc_grid=_grid(owned.reshape(-1,3))
            mc_nodes=mc_grid.ijk.jdata
            mc_values=values[grid.ijk_to_index(fvdb.JaggedTensor([mc_nodes])).jdata]
        native_vertices,faces,edges=mc_grid.marching_cubes(mc_grid.jagged_like(mc_values[:,None]),level=0.0)
        # Reconstruct each edge root in double precision. Independent CUDA
        # threads can otherwise select slightly different fp32 face copies.
        a,b=edges.jdata[:,1],edges.jdata[:,2]
        fa,fb=mc_values[a].double(),mc_values[b].double()
        frac=torch.where(fa!=fb,fa/(fa-fb),torch.full_like(fa,.5))
        vertices=(mc_nodes[a].double()+frac[:,None]*(mc_nodes[b]-mc_nodes[a]).double())*.05
        faces=faces.jdata.int()
        if params.get('exact_baseline',False) and len(faces):
            # Shared nodes can activate an additional interpolated cell at a hole.
            centroid=torch.floor(vertices[faces.long()].mean(1)/.05).int()
            owned_grid=_grid(ijk)
            mask=owned_grid.ijk_to_index(fvdb.JaggedTensor([centroid])).jdata>=0
            faces=faces[mask]
    
    # The evaluation grid is distinct from the 2.2mm topology of zero seeds.
    eval_in=torch.from_numpy(arrays['eval_ijk']).to(device)
    eg=_grid(eval_in)
    es=eg.ijk.jdata
    ei=eg.ijk_to_index(fvdb.JaggedTensor([eval_in])).jdata
    out=dict(seed_vertices=vertices.cpu().numpy(),seed_faces=faces.cpu().numpy(),
             zero_ijk=ijk.cpu().numpy(),corners=coeff.cpu().numpy(),changed_ijk=changes.cpu().numpy(),
             eval_ijk=es.cpu().numpy(),eval_inverse=ei.int().cpu().numpy())
    return out,dict(seed_topology_nodes=len(canonical),eval_topology_nodes=len(es),
                    gpu_topology_with_transfers_s=perf_counter()-start,operator='GridBatch.from_ijk + ijk_to_index + marching_cubes')


def main():
    global fvdb, torch
    import fvdb, torch
    sock=socket.socket(fileno=int(sys.argv[1]))
    start=perf_counter()
    _grid(torch.tensor([[0,0,0]],device='cuda',dtype=torch.int32))
    torch.cuda.synchronize()
    info=dict(python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,
              device=torch.cuda.get_device_name(),fvdb=importlib.metadata.version('fvdb-core'),
              executable=sys.executable,package=fvdb.__file__,initial_op_s=perf_counter()-start,pid=os.getpid())
    send(sock,info,{})
    while True:
        try:
            msg,inputs=receive(sock)
        except EOFError:
            break
        if msg['op']=='close':
            break
        try:
            with torch.inference_mode():
                if msg['op']=='psor':

                    result,details=psor(inputs,msg['params'])
                elif msg['op']=='topology':
                    result,details=topology(inputs,msg['params'])
                else:
                    raise ValueError('unknown fVDB worker operation')
            send(sock,dict(ok=True,details=details),result)
        except Exception:
            send(sock,dict(ok=False,error=traceback.format_exc()),{})
    sock.close()


if __name__=='__main__':
    main()
