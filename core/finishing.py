from functools import partial
from .acceptance import acceptance

def finish(context, state, observer):
    with context.profile.segment('step0_and_v6_s'):
        return context.finish(state, partial(acceptance, context), observer)
