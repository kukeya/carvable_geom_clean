"""Build a private source-work from an oriented closed mesh in the FOGAS normalized frame."""
import argparse,json,os,sys,shutil,tempfile
from pathlib import Path
import hashlib
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--settings',type=Path)
    ap.add_argument('--mesh',type=Path,required=True)
    ap.add_argument('--model',required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--gpu',type=int,choices=[0,1],required=True);args=ap.parse_args()
    project=Path(__file__).resolve().parents[1];dest=args.output.resolve();src=args.mesh.resolve(strict=True)
    if dest.exists() or project==dest or project in dest.parents:raise ValueError('Use a new external input-work directory')
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage=Path(tmp)/'input';stage.mkdir()
        os.environ.update(FOGAS_CASE_DIR=str(stage),CUDA_VISIBLE_DEVICES=str(args.gpu),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',
                          PYTHONDONTWRITEBYTECODE='1',NUMBA_NUM_THREADS='4')
        sys.path[:0]=[str(project/'engine/runtime'),str(project)]
        import env;env.setup(stage/'cache')
        import numpy as np,trimesh
        from prepare_seed import prepare
        from regional_repair_20261024.fast_tolerance.cached_signed import CachedSignedDistance
        meshfile=stage/('normalized'+src.suffix);shutil.copyfile(src,meshfile)
        obj=trimesh.load_mesh(meshfile,process=False,force='mesh')
        if not obj.is_watertight or not np.isfinite(obj.vertices).all() or np.max(np.abs(obj.vertices))>=1:
            raise ValueError('Expected a finite closed mesh inside normalized [-1,1]^3')
        if obj.is_winding_consistent and obj.volume<0:obj.invert()
        os.environ['FOGAS_FLOOR_Z']=str(obj.bounds[0,2])
        seed=stage/'seed';seed.mkdir();ref=CachedSignedDistance(obj.vertices,obj.faces)
        sdf=np.empty(256**3,np.float32)
        for start in range(0,len(sdf),262144):
            i=np.arange(start,min(start+262144,len(sdf)));xyz=-1+np.c_[i//65536,(i//256)%256,i%256]*(2/255)
            sdf[start:start+len(i)]=ref(xyz)
        np.save(seed/'exact_input_sdf256.npy',sdf.reshape((256,)*3));del sdf,ref
        import cg_native
        cfg=json.loads(args.settings.read_text()) if args.settings else cg_native.defaults()
        report=prepare(seed,meshfile,{'tool':{'scaled_radius':cfg['radius_mm']*cfg['scale'],'scale':cfg['scale']}},lambda s:print(s,flush=True))
        final_mesh=str(dest/meshfile.name);report['source']=final_mesh
        (seed/'COMPLETE.json').write_text(json.dumps(report,indent=2))
        (stage/'input.json').write_text(json.dumps(dict(model=args.model,name=args.model,source_normalized_model=final_mesh,
                   source_seed=str(dest/'seed'),original_mesh_sha256=digest(meshfile)),indent=2))
        stage.rename(dest)
if __name__=='__main__':main()
