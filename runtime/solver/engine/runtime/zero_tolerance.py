"""Physical penetration allowance is exactly zero in this manufacturing runtime.

Floating point enclosure guards remain separate and positive.  They can leave
a query unresolved, which is counted as bad; they never grant physical overlap.
"""
import math
import numbers


def require_zero_physical_tolerance(epsilon_um=0.0):
    """Reject explicit nonzero allowances instead of silently widening clearance."""
    if (isinstance(epsilon_um, bool) or not isinstance(epsilon_um, numbers.Real)
            or not math.isfinite(float(epsilon_um)) or float(epsilon_um) != 0.0):
        raise ValueError('physical penetration tolerance must be exactly 0 micrometres')
    return 0.0
