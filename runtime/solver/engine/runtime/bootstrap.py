"""Frozen collision imports use only this isolated runtime."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
BASE=HERE
from env import PUB,setup
for path in [HERE,HERE/'optix']:
    if str(path) not in sys.path:sys.path.insert(0,str(path))
setup(HERE/'outputs/cache')
