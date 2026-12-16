from contextlib import contextmanager
import numpy as np
import prototype
from compact import fill
class Chart(dict):
    def __init__(self,args):
        super().__init__(source_node_id=int(args[-1]))
        self.args=args
    def __missing__(self,k):raise RuntimeError('accessed unmaterialized chart field: '+k)
@contextmanager
def enqueue(graph):
    orig=graph.source_patch
    graph.source_patch=lambda *a:Chart(a)
    try:yield
    finally:graph.source_patch=orig
def finish(graph,sources):
    jobs=[(k.chart.args,k.chart) for k in sources]
    seeds=np.asarray([int(a[-1]) for a,_ in jobs])
    centre=np.asarray([a[0] for a,_ in jobs])
    radii=np.asarray([a[3] for a,_ in jobs])
    limit=3*radii.max(axis=1)+float(np.linalg.norm(graph.state.spacing))
    walks=prototype.batched_walk(graph,seeds,limit)
    fill(graph,jobs,graph.locate_patches(centre),walks)
