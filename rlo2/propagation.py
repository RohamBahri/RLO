"""Sound (up to conservative floating-point tolerances) activity-based propagation.

No claim of completeness: consistent domains can still have no feasible completion.
A pass limit merely weakens deductions; it is not an infeasibility certificate.
"""
from dataclasses import dataclass
import numpy as np
from .model import VariableType


@dataclass
class Propagation:
    lower: np.ndarray
    upper: np.ndarray
    row_min: np.ndarray
    row_max: np.ndarray
    infeasible: bool
    passes: int
    converged: bool


def activity_bounds(model, lower, upper):
    """Compute interval activities without multiplying implicit zeros by infinity."""
    a, j = model.A.data, model.A.indices
    mn = a * np.where(a > 0, lower[j], upper[j])
    mx = a * np.where(a > 0, upper[j], lower[j])
    return _sum(model, mn), _sum(model, mx)


def _sum(model, terms):
    return np.bincount(model.edge_rows, weights=terms, minlength=model.m)


def _others(model, terms):
    """NaN means an unbounded residual, ignored by fmin/fmax below."""
    r = model.edge_rows
    missing = ~np.isfinite(terms)
    clean = np.where(missing, 0., terms)
    result = _sum(model, clean)[r] - clean
    if missing.any():
        result[_sum(model, missing)[r] > missing.astype(int)] = np.nan
    return result


def propagate(model, lower=None, upper=None, *, max_passes=32, tol=1e-9):
    if max_passes < 0:
        raise ValueError("max_passes must be nonnegative")
    lo = model.lower.copy() if lower is None else np.maximum(model.lower, lower)
    hi = model.upper.copy() if upper is None else np.minimum(model.upper, upper)
    integer = model.kinds != VariableType.CONTINUOUS
    lo[integer] = np.ceil(lo[integer])
    hi[integer] = np.floor(hi[integer])
    scale = model.row_scale
    passes = 0
    converged = False
    for _ in range(max_passes):
        if np.any(lo > hi):
            break
        passes += 1
        r, j, a = model.edge_rows, model.A.indices, model.A.data
        mn = a * np.where(a > 0, lo[j], hi[j])
        mx = a * np.where(a > 0, hi[j], lo[j])
        magnitude = np.where(np.isfinite(mn), abs(mn), 0) + np.where(np.isfinite(mx), abs(mx), 0)
        eps = tol * (scale + _sum(model, magnitude)) + 1e-12
        # Each edge yields a necessary bound. Combine all rows simultaneously.
        left = (model.row_lower[r] - _others(model, mx) - eps[r]) / a
        right = (model.row_upper[r] - _others(model, mn) + eps[r]) / a
        new_lo, new_hi = lo.copy(), hi.copy()
        np.fmax.at(new_lo, j, np.where(a > 0, left, right))
        np.fmin.at(new_hi, j, np.where(a > 0, right, left))
        new_lo[integer] = np.ceil(new_lo[integer])
        new_hi[integer] = np.floor(new_hi[integer])
        if np.array_equal(new_lo, lo) and np.array_equal(new_hi, hi):
            converged = True
            break
        lo, hi = new_lo, new_hi
    crossed = np.any(lo > hi)
    # Crossed domains have no activity interval; use the original bounds for diagnostics.
    mn, mx = activity_bounds(model, model.lower if crossed else lo, model.upper if crossed else hi)
    eps = tol * (scale + np.where(np.isfinite(mn), abs(mn), 0)
                 + np.where(np.isfinite(mx), abs(mx), 0)) + 1e-12
    infeasible = bool(crossed or np.any(mn > model.row_upper + eps)
                      or np.any(mx < model.row_lower - eps))
    return Propagation(lo, hi, mn, mx, infeasible, passes, converged and not infeasible)
