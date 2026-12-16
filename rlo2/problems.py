"""Instance generators, formulation emitters and independent native checkers.

Native metadata stays outside Model and is never passed to the encoder.
Generated feasibility witnesses are used only to choose feasible capacities; they
are discarded and are not training labels.
"""
from dataclasses import dataclass
import numpy as np
from .model import Builder, Model, VariableType


@dataclass
class Instance:
    family: str
    data: dict
    model: Model
    seed: int
    formulation: str = "default"


@dataclass(frozen=True)
class Check:
    feasible: bool
    cost: float | None
    violations: tuple[str, ...] = ()


def knapsack(n, seed, *, ratio=0.4, correlation="uncorrelated", extra=False):
    rng = np.random.default_rng(seed)
    w = rng.integers(1, 101, n)
    if correlation == "uncorrelated":
        p = rng.integers(1, 101, n)
    elif correlation == "weak":
        p = np.maximum(1, w + rng.integers(-10, 11, n))
    elif correlation == "strong":
        p = w + 10
    else:
        raise ValueError(correlation)
    data = dict(weights=[w.tolist()], capacities=[int(ratio * w.sum())], profits=p.tolist())
    if extra:
        w2 = rng.integers(1, 101, n)
        data["weights"].append(w2.tolist())
        data["capacities"].append(int(ratio * w2.sum()))
    return Instance("knapsack", data, to_model("knapsack", data), seed)


def gap(n, seed, *, resources=2, slack=0.15, correlation="uncorrelated",
        extra=False, formulation="default"):
    rng = np.random.default_rng(seed)
    a = rng.integers(5, 26, (n, resources))
    if correlation == "inverse":
        c = 60 - a + rng.integers(-5, 6, a.shape)
    elif correlation == "uncorrelated":
        c = rng.integers(10, 51, a.shape)
    else:
        raise ValueError(correlation)
    # A randomized balanced partition is used solely to guarantee capacities.
    witness = np.empty(n, dtype=int)
    witness[rng.permutation(n)] = np.arange(n) % resources
    loads = np.bincount(witness, weights=a[np.arange(n), witness], minlength=resources)
    capacity = np.ceil((1 + slack) * loads).astype(int)
    conflicts = []
    if extra:
        pairs = [(i, k) for i in range(n) for k in range(i + 1, n) if witness[i] != witness[k]]
        rng.shuffle(pairs)
        conflicts = [list(p) for p in pairs[:max(1, n // 3)]]
    data = dict(weights=a.tolist(), costs=c.tolist(), capacities=capacity.tolist(),
                conflicts=conflicts)
    return Instance("gap", data, to_model("gap", data, formulation), seed, formulation)


def cvrp(n, seed, *, vehicles=2, slack=0.15, clustered=False, extra=False,
         formulation="default"):
    rng = np.random.default_rng(seed)
    coords = rng.random((n + 1, 2))
    if clustered:
        centers = rng.random((min(3, n), 2))
        coords[1:] = np.clip(centers[rng.integers(len(centers), size=n)]
                             + rng.normal(0, .08, (n, 2)), 0, 1)
    demands = np.r_[0, rng.integers(1, 10, n)]
    witness = [group.tolist() for group in np.array_split(rng.permutation(np.arange(1, n + 1)), vehicles)]
    capacity = int(np.ceil((1 + slack) * max(sum(demands[j] for j in r) for r in witness)))
    data = dict(coords=coords.tolist(), demands=demands.tolist(), capacity=capacity, vehicles=vehicles)
    if extra:
        lengths = []
        for r in witness:
            route = coords[[0, *r, 0]]
            lengths.append(float(np.linalg.norm(np.diff(route, axis=0), axis=1).sum()))
        data["max_route_length"] = 1.1 * max(lengths)
    return Instance("cvrp", data, to_model("cvrp", data, formulation), seed, formulation)


def arc_indices(n):
    return [(i, j) for i in range(n + 1) for j in range(n + 1) if i != j]


def to_model(family, data, formulation="default"):
    if family == "knapsack":
        b = Builder(maximize=True)
        x = [b.var(cost=p) for p in data["profits"]]
        for weights, capacity in zip(data["weights"], data["capacities"]):
            b.row(dict(zip(x, weights)), upper=capacity)
        return b.build()
    if family == "gap":
        b = Builder()
        costs = np.asarray(data["costs"])
        n, m = costs.shape
        x = np.array([[b.var(cost=costs[i, j]) for j in range(m)] for i in range(n)])
        for i in range(n):
            b.row({j: 1 for j in x[i]}, lower=1, upper=1)
        for k in range(m):
            terms = {x[i, k]: data["weights"][i][k] for i in range(n)}
            if formulation == "negated":
                b.row({j: -a for j, a in terms.items()}, lower=-data["capacities"][k])
            else:
                b.row(terms, upper=data["capacities"][k])
        for i, j in data["conflicts"]:
            for k in range(m):
                b.row({x[i, k]: 1, x[j, k]: 1}, upper=1)
        return b.build()
    if family != "cvrp":
        raise ValueError(family)
    b = Builder()
    coords, demand = np.asarray(data["coords"]), np.asarray(data["demands"])
    n, Q = len(demand) - 1, data["capacity"]
    arcs = arc_indices(n)
    dist = np.linalg.norm(coords[:, None] - coords[None, :], axis=-1)
    x = {a: b.var(cost=dist[a]) for a in arcs}
    for j in range(1, n + 1):
        b.row({v: 1 for (i, k), v in x.items() if k == j}, lower=1, upper=1)
        b.row({v: 1 for (i, k), v in x.items() if i == j}, lower=1, upper=1)
    b.row({x[0, j]: 1 for j in range(1, n + 1)}, upper=data["vehicles"])
    b.row({v: (1 if i == 0 else -1) for (i, j), v in x.items() if i == 0 or j == 0},
          lower=0, upper=0)
    if formulation == "flow":
        # Single commodity: flow delivers demand at every visited customer.
        f = {a: b.var(upper=Q if a[1] else 0, kind=VariableType.CONTINUOUS) for a in arcs}
        for a in arcs:
            b.row({f[a]: 1, x[a]: -Q}, upper=0)
        for j in range(1, n + 1):
            b.row({v: (1 if k == j else -1) for (i, k), v in f.items() if i == j or k == j},
                  lower=demand[j], upper=demand[j])
    elif formulation == "default":
        u = {j: b.var(lower=demand[j], upper=Q, kind=VariableType.CONTINUOUS)
             for j in range(1, n + 1)}
        for i, j in arcs:
            if i and j:
                b.row({u[j]: 1, u[i]: -1, x[i, j]: -Q}, lower=demand[j] - Q)
    else:
        raise ValueError(formulation)
    if "max_route_length" in data:
        L = data["max_route_length"]
        t = {j: b.var(upper=L, kind=VariableType.CONTINUOUS) for j in range(1, n + 1)}
        # Big-M derived from t bounds, not from a search heuristic.
        for i, j in arcs:
            d = dist[i, j]
            if i == 0:
                b.row({t[j]: 1, x[i, j]: -d}, lower=0)
            elif j == 0:
                b.row({t[i]: 1, x[i, j]: d}, upper=L)
            else:
                M = L + d
                b.row({t[j]: 1, t[i]: -1, x[i, j]: -M}, lower=d - M)
    return b.build()


def check(instance, vector, tol=1e-6):
    """Independent native checker; ignores auxiliary variables deliberately.

    The caller must ALSO check the full mathematical vector with Model.check.
    Native objective agrees with the original minimization/maximization sense.
    """
    data, family = instance.data, instance.family
    vec = np.asarray(vector, dtype=float)
    if vec.shape != (instance.model.n,) or not np.isfinite(vec).all():
        return Check(False, None, ("incomplete vector",))
    if family == "knapsack":
        n = len(data["profits"])
        x = vec[:n]
        if not binary(x, tol):
            return Check(False, None, ("not binary",))
        x = np.rint(x)
        feasible = np.all(np.asarray(data["weights"]) @ x <= np.asarray(data["capacities"]) + tol)
        return Check(bool(feasible), float(np.asarray(data["profits"]) @ x),
                     () if feasible else ("capacity",))
    if family == "gap":
        c = np.asarray(data["costs"])
        x = vec[:c.size].reshape(c.shape)
        if not binary(x, tol):
            return Check(False, None, ("not binary",))
        x = np.rint(x)
        issues = []
        if not np.all(x.sum(axis=1) == 1):
            issues.append("assignment")
        if np.any((x * data["weights"]).sum(axis=0) > np.asarray(data["capacities"]) + tol):
            issues.append("capacity")
        if any(np.any(x[i] + x[j] > 1) for i, j in data["conflicts"]):
            issues.append("conflict")
        return Check(not issues, float(np.sum(x * c)), tuple(issues))
    demand, coords = np.asarray(data["demands"]), np.asarray(data["coords"])
    n = len(demand) - 1
    arcs = arc_indices(n)
    x = vec[:len(arcs)]
    if not binary(x, tol):
        return Check(False, None, ("not binary",))
    selected = {a for a, v in zip(arcs, np.rint(x)) if v == 1}
    starts = sorted(j for i, j in selected if i == 0)
    issues = []
    seen, used = set(), set()
    if len(starts) > data["vehicles"]:
        issues.append("fleet")
    for start in starts:
        i, j, load, length = 0, start, 0, 0.
        while True:
            if (i, j) in used:
                issues.append("cycle")
                break
            used.add((i, j))
            length += float(np.linalg.norm(coords[i] - coords[j]))
            if j == 0:
                if load > data["capacity"] + tol:
                    issues.append("capacity")
                if length > data.get("max_route_length", np.inf) + tol:
                    issues.append("route length")
                break
            if j in seen:
                issues.append("revisit")
                break
            seen.add(j)
            load += demand[j]
            nxt = [k for a, k in selected if a == j]
            if len(nxt) != 1:
                issues.append("route continuity")
                break
            i, j = j, nxt[0]
    if seen != set(range(1, n + 1)) or used != selected:
        issues.append("missing or disconnected customers")
    cost = sum(float(np.linalg.norm(coords[i] - coords[j])) for i, j in selected)
    return Check(not issues, cost, tuple(issues))


def binary(x, tol):
    return bool(np.all((x >= -tol) & (x <= 1 + tol) & (np.abs(x - np.rint(x)) <= tol)))
