import sys
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from carvable_geom_clean.runtime.profiler import SyncProfiler,TimingReport,PARTS
from carvable_geom_clean.experiments.observers import NullObserver
from carvable_geom_clean.core import solve

def test_closed_and_warn():
    row=dict.fromkeys(PARTS,1.)
    row['round_total']=4.
    report=TimingReport.build(5,{'T_init':1,'T_step0':0,'T_finishing':0,'T_internal_verify':0},[row])
    assert report.top_status==report.growth_status=='PASS'
    row['round_total']=5
    bad=TimingReport.build(7,report.totals,[row])
    assert bad.top_status==bad.growth_status=='WARN'
    assert bad.top_residual==1 and bad.growth_ratio==.2

def test_model_is_in_memory(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock=SyncProfiler(sync=lambda:None)
    ctx=SimpleNamespace(profile=clock,initialize_geometry=lambda m:m,
                        evolve=lambda a,obs:a,finish=lambda a,verify,obs:a)
    with patch('builtins.open',side_effect=AssertionError),patch('io.open',side_effect=AssertionError):
        assert solve(ctx,42,NullObserver(ctx))==42
    assert list(tmp_path.iterdir())==[]

def test_nested_and_sync():
    n=[]
    p=SyncProfiler(sync=lambda:n.append(1))
    with patch('time.perf_counter',side_effect=[0,1,2,4,6,7]):
        with p.wall(model=True):
            with p.stage('T_init'):
                with p.stage('io_and_eval_s'):
                    pass
    assert p.times['T_init']==3 and p.model_wall==5 and len(n)==12


def test_real_round_totals_and_exclusive_meshing():
    p = SyncProfiler(sync=lambda:None)
    with patch('time.perf_counter',side_effect=[0,1,2,4,6,7,9,10,14,15,17,18]):
        with p.wall(model=True):
            with p.wall():
                with p.stage('T_closing'):
                    with p.stage('T_meshing'):
                        pass
            with p.wall():
                with p.stage('T_growth_kernel'):
                    pass
    r = p.report()
    assert r['rounds_s'] == [8,7]
    assert r['T_growth_total'] == 15
    assert r['T_meshing'] == 2 and r['T_closing'] == 3
    assert r['T_growth_kernel'] == 1
    assert r['T_growth_unaccounted'] == 9
    assert r['timing']['top_residual'] == 3


def test_strict_limits_and_nvtx():
    from unittest.mock import Mock
    row = dict.fromkeys(PARTS,0.)
    row.update(round_total=100,T_collision_optix=97)
    r = TimingReport.build(200,dict(T_init=98,T_step0=0,T_finishing=0,T_internal_verify=0),[row])
    assert r.top_status == r.growth_status == 'WARN'
    p = SyncProfiler(sync=lambda:None)
    p.nvtx = Mock()
    try:
        with p.stage('T_init'):
            raise ValueError
    except ValueError:
        pass
    p.nvtx.range_push.assert_called_once_with('T_init')
    p.nvtx.range_pop.assert_called_once()
    assert p.active is None
