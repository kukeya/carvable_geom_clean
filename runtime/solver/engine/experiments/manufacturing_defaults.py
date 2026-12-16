"""Shared physical defaults for new manufacturing experiments.

Archived/frozen experiment modules retain their original settings. New
experiments pass ``physical_settings_kwargs()`` to their parameter authority.
Importing this module never imports or starts an experiment runtime.
"""
import json
import math
from pathlib import Path

import cg_native
DEFAULTS_PATH = cg_native.DEFAULTS


def load_defaults(path=None):
    path = Path(path) if path is not None else DEFAULTS_PATH
    data = cg_native.defaults() if path == DEFAULTS_PATH else json.loads(path.read_text())
    for key in ('radius_mm', 'tool_length_mm', 'scale', 'kernel_width_ratio'):
        value = data[key]
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'positive finite {key} required')
    return data


def physical_settings_kwargs(path=None):
    data = load_defaults(path)
    return {key: data[key] for key in
            ('radius_mm', 'scale', 'kernel_width_ratio', 'tool_length_mm')}


if __name__ == '__main__':
    print(json.dumps(load_defaults(), ensure_ascii=False, indent=2))
