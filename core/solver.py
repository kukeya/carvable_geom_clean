from .seed import seed
from .growth import growth
from .finishing import finish

def solve(context, mesh, observer, *, check_rounds=None):
    if check_rounds is not None and not 1 <= check_rounds <= context.config.growth_limit:
        raise ValueError('invalid prefix')
    context.check_rounds = check_rounds
    with context.profile.wall(model=True):
        initial = seed(context, mesh)
        with context.profile.stage('io_and_eval_s'):
            observer.seed(initial)
        terminal = growth(context, initial, observer)
        if check_rounds is not None:
            with context.profile.stage('io_and_eval_s'):
                observer.prefix(context.history)
            return dict(status='prefix_only', set_b=None, rounds=None)
        result = finish(context, terminal, observer)
    with context.profile.stage('io_and_eval_s'):
        observer.final(result)
    return result
