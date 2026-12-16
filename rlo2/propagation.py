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
    mins = np.zeros(model.m)
    maxs = np.zeros(model.m)
    for r in range(model.m):
        start, end = model.A.indptr[r:r + 2]
        j, a = model.A.indices[start:end], model.A.data[start:end]
        mins[r] = np.sum(a * np.where(a > 0, lower[j], upper[j]))
        maxs[r] = np.sum(a * np.where(a > 0, upper[j], lower[j]))
    return mins, maxs


def _excluding(terms, k, total):
    # Infinite activities cannot safely be subtracted from themselves.
    if np.isfinite(total):
        return total - terms[k]
    return np.sum(np.delete(terms, k))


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
        changed = False
        for r in range(model.m):
            s, e = model.A.indptr[r:r + 2]
            idx, a = model.A.indices[s:e], model.A.data[s:e]
            mn = a * np.where(a > 0, lo[idx], hi[idx])
            mx = a * np.where(a > 0, hi[idx], lo[idx])
            finite = np.concatenate((mn[np.isfinite(mn)], mx[np.isfinite(mx)]))
            eps = tol * (scale[r] + np.sum(np.abs(finite))) + 1e-12
            total_min, total_max = np.sum(mn), np.sum(mx)
            for k, j in enumerate(idx):
                v = a[k]
                other_min = _excluding(mn, k, total_min)
                other_max = _excluding(mx, k, total_max)
                new_lo, new_hi = lo[j], hi[j]
                if np.isfinite(model.row_upper[r]) and np.isfinite(other_min):
                    bound = (model.row_upper[r] - other_min + eps) / v
                    if v > 0:
                        new_hi = min(new_hi, bound)
                    else:
                        new_lo = max(new_lo, bound)
                if np.isfinite(model.row_lower[r]) and np.isfinite(other_max):
                    bound = (model.row_lower[r] - other_max - eps) / v
                    if v > 0:
                        new_lo = max(new_lo, bound)
                    else:
                        new_hi = min(new_hi, bound)
                if integer[j]:
                    new_lo, new_hi = np.ceil(new_lo), np.floor(new_hi)
                if new_lo > lo[j] or new_hi < hi[j]:
                    changed = True
                    lo[j], hi[j] = new_lo, new_hi
            if np.any(lo > hi):
                break
        if not changed:
            converged = True
            break
    crossed = np.any(lo > hi)
    # Crossed domains have no activity interval; use the original bounds for diagnostics.
    mn, mx = activity_bounds(model, model.lower if crossed else lo, model.upper if crossed else hi)
    eps = tol * (scale + np.where(np.isfinite(mn), abs(mn), 0)
                 + np.where(np.isfinite(mx), abs(mx), 0)) + 1e-12
    infeasible = bool(crossed or np.any(mn > model.row_upper + eps)
                      or np.any(mx < model.row_lower - eps))
    return Propagation(lo, hi, mn, mx, infeasible, passes, converged and not infeasible)
