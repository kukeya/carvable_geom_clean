from functools import partial
from .acceptance import acceptance

def finish(context, state, observer):
    with context.profile.stage('T_finishing'):
        return context.finish(state, partial(acceptance, context), observer)
