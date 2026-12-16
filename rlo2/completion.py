"""Verify a continuous witness for an already chosen discrete solution."""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import vstack
from .model import VariableType


def complete(model, state, allow_lp):
    x = state.candidate.copy()
    missing = np.isnan(x)
    if not missing.any():
        return x, "provided"
    if np.any(model.kinds[missing] != VariableType.CONTINUOUS) or np.any(model.c[missing]):
        return x, "missing_decisions"

    # A lower-bound witness often suffices for cumulative load variables.
    trial = x.copy()
    trial[missing] = state.lower[missing]
    if model.check(trial):
        return trial, "lower_bounds"
    if not allow_lp:
        return x, "lp_disabled"

    # Eliminate supplied values. No reference, route choice or objective search.
    known = model.A[:, ~missing] @ x[~missing]
    A = model.A[:, missing]
    rhs = np.r_[model.row_upper - known, known - model.row_lower]
    finite = np.isfinite(rhs)
    result = linprog(np.zeros(missing.sum()), A_ub=vstack([A, -A], format="csr")[finite],
                     b_ub=rhs[finite], bounds=np.column_stack(
                         (state.lower[missing], state.upper[missing])), method="highs")
    if result.success:
        trial[missing] = result.x
        if model.check(trial):
            return trial, "feasibility_lp"
    return x, "lp_infeasible" if result.status == 2 else "lp_unresolved"
