"""Bind physical parameters to legacy call sites with no change of formula or sampling."""
from contextlib import contextmanager

def instantiate(field_type, config, *args, **kwargs):
    kwargs.setdefault('radius', config.local_offset_radius_mm)
    kwargs.setdefault('h', config.v6_pitch_mm)
    if (kwargs['radius'],kwargs['h']) != (config.tool.R,config.v6_pitch_mm):
        raise ValueError('inconsistent sparse field')
    return field_type(*args,**kwargs)

@contextmanager
def physical_fields(config):
    from fogas_trilinear_finish_clean import field as fields
    original=fields.SparseTrilinearD
    def make_field(*args,**kw):
        return instantiate(original,config,*args,**kw)
    try:
        fields.SparseTrilinearD=make_field
        yield
    finally:
        fields.SparseTrilinearD=original
