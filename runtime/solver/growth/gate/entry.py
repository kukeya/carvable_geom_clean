"""G116 entry criterion shared by live growth and committed-history replay."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
LOCAL = ROOT/'growth/gate'
sys.path.insert(0, str(LOCAL))
import readiness

def both_windows(decision):
    if decision['short_window']['candidate'] and decision['long_window']['candidate']:
        return 'both'
    return None

def evaluate(decision, measure, pitch_mm, radius_mm):
    if both_windows(decision) is None:
        return dict(eligible=False, candidate_window=None, reasons=['no_stable_window'])
    result = readiness.qualify(decision, measure, pitch_mm, radius_mm)
    result['candidate_window'] = 'both'
    return result

if __name__ == '__main__':
    from growth_entry import main
    readiness.temporal_candidate = both_windows
    main()
