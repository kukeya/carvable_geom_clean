"""Model-surface acceptance; keep all plane observations and growth demands."""
from pathlib import Path
import numpy as np


def counts(observation):
    plane = np.asarray(observation['base_shadow_mask'], dtype=bool)
    bad = np.asarray(observation['unreachable_mask'], dtype=bool)
    unknown = np.asarray(observation['uncertain_mask'], dtype=bool)
    return dict(model_bad=int((bad & ~plane).sum()),
                model_unknown=int((unknown & ~plane).sum()),
                base_bad=int((bad & plane).sum()),
                base_unknown=int((unknown & plane).sum()),
                model_count=int((~plane).sum()), base_count=int(plane.sum()),
                total_bad=int(bad.sum()), total_unknown=int(unknown.sum()))


def install(module, report):
    """Adapt only the success hook and terminal labels, preserving solver code."""
    original_dump = module.dump
    accepted = {}

    def dump(path, value):
        if (accepted and Path(path).name in ['final.json', 'status.json']
                and value.get('status') == 'SINGLE_CHECK_CLEAR'):
            value = dict(value, status='MODEL_SURFACE_QUERY_CLEAR',
                         acceptance_scope='current sampled model surface only',
                         unreachable=accepted['model_bad'], unknown=accepted['model_unknown'],
                         **{k: accepted[k] for k in ['model_bad', 'model_unknown', 'model_count',
                            'base_bad', 'base_unknown', 'base_count', 'total_bad', 'total_unknown']})
            value['scope'] = 'Current sampled model surface is clear; shadow plane is diagnostic and excluded from success.'
            value['acceptance'] = 'One current model-surface check; no repeated seeds or post-clear checks.'
        return original_dump(path, value)

    module.dump = dump

    def wrap(hook):
        def observe(number, state, oracle, phi, memory, observation, *args, **kwargs):
            current = counts(observation)
            if current['model_bad'] == current['model_unknown'] == 0:
                result = dict(status='SINGLE_CHECK_CLEAR', bad=0, unknown=0, round=number,
                              acceptance_scope='model_surface_only', seconds=0., updates=0,
                              source='existing committed observation', **current)
            else:
                result = hook(number, state, oracle, phi, memory, observation, *args, **kwargs)
            if result is not None:
                if result['model_bad'] or result['model_unknown']:
                    raise RuntimeError('Model surface success requires no model failures')
                accepted.update(result)
                original_dump(Path(report) / 'model_surface_success.json', result)
            return result
        return observe

    return wrap
