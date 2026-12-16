"""Run frozen fixed-401 growth with the independent finishing-entry policy."""
import argparse
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT
STAGE = RELEASE / 'growth/session'


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--rejected-finish-receipt', type=Path)
    options, args = parser.parse_known_args()
    if options.rejected_finish_receipt is not None:
        if '--resume' not in args:
            parser.error('Resuming a committed growth state is required after a rejected finish.')
        os.environ['FOGAS_LOCALIZED_FINISH_RECEIPT'] = str(options.rejected_finish_receipt.resolve())
    if '--replay-finish' in args:
        parser.error('This entry uses fixed-401 localized finish instead of legacy pose refinement.')

    additions = [STAGE, RELEASE/'growth/spatial',
                 RELEASE/'growth/evolution']
    sys.path[:0] = [str(path) for path in additions]
    import growth_session
    from localized_session import LocalizedSession
    growth_session.Session = LocalizedSession
    sys.argv = [str(STAGE/'run.py'), *args]
    runpy.run_path(sys.argv[0], run_name='__main__')


if __name__ == '__main__':
    main()
