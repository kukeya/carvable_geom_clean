"""Basal extension operator from the Flea field experiment."""

def extend_basal_field(values, levels, top_index, bottom):
    """Finite downward extension of a negative-inside nodal field."""
    import numpy as np
    result = values.copy()
    band = values[:, :, :top_index + 1]
    downward = np.minimum.accumulate(band[:, :, ::-1], axis=2)[:, :, ::-1]
    result[:, :, :top_index + 1] = np.minimum(
        band, np.maximum(downward, bottom - levels[None, None, :top_index + 1]))
    return result


