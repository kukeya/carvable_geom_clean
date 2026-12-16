"""Install the measured GPU operators for the life of a single growth process."""
import deferred
import prototype
from warm_inverted import Inverted

def install_operators(solver):
    prototype.BatchEnvelope=Inverted
    build,compensate=solver.build_kernels,solver.compensate
    def build_sources(field,*args,**kwargs):
        with deferred.enqueue(solver.get_surface_graph(field)):
            return build(field,*args,**kwargs)
    def apply_pressure(kernels,graph,pressure,policy):
        with deferred.enqueue(graph):
            final,info=compensate(kernels,graph,pressure,policy)
        if final:
            deferred.finish(graph,final)
        return final,info
    def extend(field,kernels,*args,**kwargs):
        with prototype.gpu_extension(field,solver.get_surface_graph(field),kernels) as op:
            return op(field,kernels,*args,**kwargs)
    solver.build_kernels=build_sources
    solver.compensate=apply_pressure
    solver.extend_velocity=extend
