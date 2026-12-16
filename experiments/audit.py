"""Fail closed on any protected-file, golden-file or source-boundary regression."""
import ast
import json
import os
import shutil
import sys
from pathlib import Path
from .regression import check_archive
from .observers import sha,save
from .runner import ROOT,OUT

def static():
    folder=Path(__file__).resolve().parents[1]
    problems=[]
    counts={}
    layers={'experiments':'core','core':'runtime','runtime':'config'}
    for level,target in layers.items():
        scripts=sorted((folder/level).glob('*.py'))
        counts[level]=len(scripts)
        for p in scripts:
            tree=ast.parse(p.read_text())
            for node in ast.walk(tree):
                def issue(reason):
                    problems.append((str(p.relative_to(folder)),node.lineno,reason))
                if isinstance(node,ast.ImportFrom):
                    name=(node.module or '').split('.')[0]
                    if node.level>1 and name!=target:issue('unexpected import '+name)
                    if node.level==0 and name=='carvable_geom_clean':issue('absolute internal import')
                if level!='core':continue
                if isinstance(node,(ast.ImportFrom,ast.Import)):
                    for name in [getattr(node,'module','')]+[alias.name for alias in node.names]:
                        if (name or '').split('.')[0] in ('subprocess','pathlib','io','os','shutil','sys','tempfile'):
                            issue(name)
                if isinstance(node,ast.Call):
                    op=getattr(node.func,'id',getattr(node.func,'attr',''))
                    if op in ('open','save','savez','write','write_text','write_bytes','dump','export','tofile','imwrite'):
                        issue(op)
                if isinstance(node,ast.Constant) and isinstance(node.value,str):
                    if any(word in node.value for word in ('/','.ply','.json','.png','subprocess')):
                        issue(node.value)
    return dict(counts=counts,violations=problems)

def audit():
    snap=ROOT/'refactor_workspace/legacy_sha256.json'
    legacy=json.loads(snap.read_text())
    errors=[]
    for i,(key,digest)in enumerate(legacy['source_sha256'].items()):
        if not i%1000 and shutil.disk_usage(ROOT).free<30*2**30:raise SystemExit('storage guard')
        if not (ROOT/key).is_file() or sha(ROOT/key)!=digest:errors.append(key)
    changed=[k for k,v in legacy['symlinks'].items()if not (ROOT/k).is_symlink() or os.readlink(ROOT/k)!=v]
    missing=[r['path']for r in legacy['protected_assets']if not Path(r['path']).is_file() or
             sha(Path(r['path']))!=r['sha256'] or r['sha256']!=r['expected']]
    report=dict(static=static(),baseline_sha256=sha(snap),source_files=legacy['source_count'],
                changed_sources=errors,changed_links=changed,protected=len(legacy['protected_assets']),
                changed_protected=missing,golden_files=check_archive())
    OUT.mkdir(parents=True,exist_ok=True)
    save(OUT/'legacy_check.json',report)
    print(json.dumps(report)[:800])
    return 1 if (errors or changed or missing or report['static']['violations'] or report['protected']!=93)else 0
if __name__=='__main__':
    sys.exit(audit())
