"""Observers own user-visible artifacts. Debug serialization runs with solver timers paused."""
import hashlib
import json
import shutil

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for buf in iter(lambda:f.read(4194304),b''):h.update(buf)
    return h.hexdigest()

def save(p,obj):
    p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

class NullObserver:
    debug=False
    def __init__(self,context,dest=None,reference=None):
        self.context=context
        self.dest=dest
        self.reference=reference
    def seed(self,initial):pass
    def frame(self,number,mesh,record):pass
    def prefix(self,history):pass
    def final(self,result):pass

class ReleaseObserver(NullObserver):
    def prefix(self,history):
        save(self.dest/'history.json',history)

    def seed(self,initial):
        import numpy as np
        import trimesh
        files=['sdf_grid.npy','dilated_mesh.ply','exact_input_sdf256.npy','exact_nodal256/signed_D256.npy']
        self.context.audit['seed_sha256']={k:sha(initial/k) for k in files}
        if not self.reference:return
        ref=self.reference/'input/seed'
        checks={}
        for k in files:
            same=sha(ref/k)==sha(initial/k)
            delta=0.
            if not same and k.endswith('.ply'):
                a,b=[trimesh.load_mesh(p/k,process=False) for p in (ref,initial)]
                if a.vertices.shape!=b.vertices.shape or not np.array_equal(a.faces,b.faces):
                    raise ValueError('seed topology differs')
                delta=float(np.linalg.norm(a.vertices-b.vertices,axis=1).max())/self.context.config.scale
            elif not same:
                a,b=[np.load(p/k,mmap_mode='r') for p in (ref,initial)]
                if a.shape!=b.shape:raise ValueError('seed lattice shape differs')
                delta=max(float(np.abs(x.astype(float)-y).max()) for x,y in zip(a,b))/self.context.config.scale
            checks[k]=dict(exact=same,max_mm=delta,passed=delta<1e-6)
        self.context.audit['seed_checks']=checks
        print('Seed checks',checks,flush=True)

    def final(self,result):
        ctx=self.context
        folder,case,field,v,export=ctx.product
        result.update(export(folder,case,field,v))
        target=self.dest/'terminal'
        target.mkdir()
        for k in ('final_visual_mesh.ply','final_field.npz','final_setB_samples.npz'):
            shutil.copyfile(folder/k,target/k)
        shutil.copyfile(ctx.platform/'archive/D0.npz',target/'D0.npz')
        save(target/'result.json',result)
        save(self.dest/'history.json',ctx.history)
        ctx.audit['terminal_sha256']={f.name:sha(f) for f in target.iterdir()}

class DebugObserver(ReleaseObserver):
    debug=True
    def __init__(self,*args,**kw):
        from concurrent.futures import ThreadPoolExecutor
        super().__init__(*args,**kw)
        self.writer=ThreadPoolExecutor(max_workers=1)
        self.context.stack.callback(self.writer.shutdown)

    def frame(self,number,mesh,record):
        folder=self.dest/'frames'
        folder.mkdir(exist_ok=True)
        # Propagate failures before entering the next timed region.
        file=folder/('%06d.ply'%number)
        self.writer.submit(file.write_bytes,mesh.export(file_type='ply')).result()
        save(folder/('%06d.json'%number),record)
