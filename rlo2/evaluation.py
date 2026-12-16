"""Offline references only, never imported by the environment or training sampler."""
from dataclasses import dataclass, asdict
from pathlib import Path
import json
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from .model import VariableType
from .problems import check
from .data import load_instance


@dataclass
class Reference:
    status: str
    objective: float | None     # internal minimization sense
    lower_bound: float | None   # valid minimization dual bound if supplied by solver
    proven_optimal: bool
    solution: list | None


def knapsack_dp(instance):
    """Exact DP for one integer resource, suitable for the initial small instances."""
    data = instance.data
    w, p = np.asarray(data["weights"][0]), np.asarray(data["profits"])
    C, n = int(data["capacities"][0]), len(p)
    dp = np.zeros((n + 1, C + 1), dtype=np.int64)
    for i, (wi, pi) in enumerate(zip(w, p), start=1):
        dp[i] = dp[i - 1]
        if wi <= C:
            dp[i, wi:] = np.maximum(dp[i, wi:], dp[i - 1, :C + 1 - wi] + pi)
    x = np.zeros(n)
    cap = C
    for i in range(n, 0, -1):
        if dp[i, cap] > dp[i - 1, cap]:
            x[i - 1] = 1
            cap -= w[i - 1]
    z = instance.model.objective(x)
    return Reference("optimal_dp", z, z, True, x.tolist())


def reference(instance, time_limit=60):
    m = instance.model
    if instance.family == "knapsack" and len(instance.data["weights"]) == 1:
        r = knapsack_dp(instance)
        if not m.check(r.solution) or not check(instance, r.solution).feasible:
            raise RuntimeError("DP failed validation")
        return r
    res = milp(m.c, integrality=(m.kinds != VariableType.CONTINUOUS).astype(int),
               bounds=Bounds(m.lower, m.upper),
               constraints=LinearConstraint(m.A, m.row_lower, m.row_upper),
               options={"time_limit": time_limit, "mip_rel_gap": 0.0})
    dual = getattr(res, "mip_dual_bound", None)
    bound = float(dual + m.offset) if dual is not None and np.isfinite(dual) else None
    x = res.x
    if x is None or not m.check(x) or not check(instance, x).feasible:
        return Reference(f"no_verified_incumbent_status_{res.status}", None, bound, False, None)
    z = m.objective(x)
    native = check(instance, x)
    if not np.isclose(z * m.objective_sign, native.cost, rtol=1e-6, atol=1e-6):
        raise RuntimeError("Native and formulation objectives disagree")
    optimal = res.status == 0
    return Reference("optimal" if optimal else f"incumbent_status_{res.status}", z,
                     z if optimal else bound, optimal, x.tolist())


def metrics(instance, x, ref=None):
    native = check(instance, x)
    feasible = native.feasible and instance.model.check(x)
    result = {"feasible": feasible, "native_objective": native.cost if feasible else None}
    if not feasible:
        return result
    z = instance.model.objective(x)
    result["objective"] = z
    if ref is not None and ref.objective is not None:
        result["difference_to_reference"] = z - ref.objective
        result["relative_difference_to_reference"] = (
            (z - ref.objective) / abs(ref.objective) if abs(ref.objective) > 1e-12 else None)
        result["reference_is_proven_optimal"] = ref.proven_optimal
    if ref is not None and ref.lower_bound is not None:
        result["absolute_gap_to_certified_bound"] = max(0., z - ref.lower_bound)
        result["relative_gap_to_certified_bound"] = (
            max(0., z - ref.lower_bound) / abs(ref.lower_bound)
            if abs(ref.lower_bound) > 1e-12 else None)
    return result


def compute_reference(root, entry, time_limit=60):
    path = Path(root) / entry["path"]
    target = path / "reference.json"
    if target.exists():
        raise FileExistsError(target)
    inst = load_instance(path)
    ref = reference(inst, time_limit)
    # Atomic file creation; a killed task leaves no falsely complete reference.
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(asdict(ref), indent=2, allow_nan=False) + "\n")
    tmp.replace(target)
    return ref
