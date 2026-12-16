from .seed import seed
from .growth import growth
from .finishing import finish

def solve(context, mesh, observer, *, check_rounds=None):
    if check_rounds is not None and not 1 <= check_rounds <= context.config.growth_limit:
        raise ValueError('invalid prefix')
    context.check_rounds = check_rounds
    initial = seed(context, mesh)
    with context.profile.segment('io_and_debug_s'):
        observer.seed(initial)
    terminal = growth(context, initial, observer)
    if check_rounds is not None:
        with context.profile.segment('io_and_debug_s'):
            observer.prefix(context.history)
        return dict(status='prefix_only', set_b=None, rounds=None)
    result = finish(context, terminal, observer)
    with context.profile.segment('io_and_debug_s'):
        observer.final(result)
    return result
