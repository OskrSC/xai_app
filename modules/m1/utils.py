
"""Utilidades para M1."""
import numpy as np

def safe_to_float(value) -> float:
    if value is None:
        return 0.0
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return float(value.item())
        elif value.ndim == 1:
            return float(np.mean(value))
        else:
            return float(value.item())
    if isinstance(value, (list, tuple)):
        return float(np.mean(value))
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0
