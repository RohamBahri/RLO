"""Typed, ragged graph batches. No native metadata, solver labels or reward in inputs."""
from dataclasses import dataclass
import numpy as np
import torch
from .model import Model
from .environment import State


def finite_features(a, scale):
    """Represent infinity explicitly, not with an arbitrary giant coefficient."""
    scaled = np.zeros_like(a, dtype=float)
    np.divide(a, scale, out=scaled, where=np.isfinite(a))
    return [scaled, np.isneginf(a).astype(float), np.isposinf(a).astype(float)]


@dataclass
class GraphBatch:
    x: dict
    edges: dict     # (source type, target type) -> (2xE indices, ExF attributes)
    batch: dict     # node -> instance id
    global_x: torch.Tensor
    offsets: dict

    def to(self, device):
        return GraphBatch({k: v.to(device) for k, v in self.x.items()},
                          {k: (i.to(device), a.to(device)) for k, (i, a) in self.edges.items()},
                          {k: v.to(device) for k, v in self.batch.items()},
                          self.global_x.to(device), {k: v.to(device) for k, v in self.offsets.items()})


class GraphBuilder:
    """Static sparse structure is cached; changing state features are computed on demand."""
    def __init__(self, random_features=0):
        if random_features < 0:
            raise ValueError("random_features must be nonnegative")
        self.random_features = random_features
        self._cache = {}

    def static(self, m):
        key = id(m)
        if key in self._cache and self._cache[key][0] is m:
            return self._cache[key][1]
        rs = m.row_scale
        vs = np.maximum(1., np.maximum(np.where(np.isfinite(m.lower), abs(m.lower), 0),
                                      np.where(np.isfinite(m.upper), abs(m.upper), 0)))
        cs = m.objective_scale
        v = np.column_stack([m.c / cs, np.eye(3)[m.kinds],
                             *finite_features(m.lower, vs), *finite_features(m.upper, vs),
                             np.log1p(vs)])
        c = np.column_stack([*finite_features(m.row_lower, rs), *finite_features(m.row_upper, rs),
                             np.log1p(np.diff(m.A.indptr)), np.log1p(rs),
                             (m.row_lower == m.row_upper).astype(float)])
        coo = m.A.tocoo()
        idx = np.stack((coo.col, coo.row)).astype(np.int64)
        attr = (coo.data / rs[coo.row])[:, None]
        result = v, c, idx, attr, vs, rs, cs
        # Limit cache to the active small set of instances (infinite training stream).
        if len(self._cache) >= 256:
            self._cache.clear()
        self._cache[key] = (m, result)
        return result

    def one(self, m, s):
        v, c, idx, attr, vs, rs, cs = self.static(m)
        has = np.isfinite(s.candidate)
        val = np.zeros(m.n)
        val[has] = s.candidate[has] / vs[has]
        vv = np.column_stack([v, *finite_features(s.lower, vs), *finite_features(s.upper, vs),
                              np.isfinite(s.commitments), s.lower == s.upper, has, val])
        # Interval activities refer to possible completions, not a fictitious zero-filled point.
        known_activity = m.A @ np.where(has, s.candidate, 0.0)
        # This is the assigned contribution, not an assertion that unassigned values are zero.
        unknown_terms = abs(m.A).astype(bool) @ (~has).astype(float)
        cc = np.column_stack([c, *finite_features(s.row_min, rs), *finite_features(s.row_max, rs),
                              *finite_features(m.row_upper - s.row_min, rs),
                              *finite_features(s.row_max - m.row_lower, rs),
                              known_activity / rs, np.log1p(unknown_terms)])
        if self.random_features:
            rng = np.random.default_rng(s.node_seed)
            vv = np.column_stack([vv, rng.standard_normal((m.n, self.random_features))])
            cc = np.column_stack([cc, rng.standard_normal((m.m, self.random_features))])
        g = np.asarray([np.log1p(m.n), np.log1p(m.m), np.log1p(m.A.nnz), np.log1p(cs),
                        np.mean(s.lower == s.upper) if m.n else 1.,
                        (m.c[has] @ s.candidate[has] + m.offset) / cs,
                        float(s.status.value == "certified_dead_end")])
        return vv, cc, idx, attr, g

    def build(self, models, states):
        if not models or len(models) != len(states):
            raise ValueError("Provide equally sized nonempty lists of models and states")
        vs, cs, es, attrs, gs, vb, cb = [], [], [], [], [], [], []
        vo, co = [0], [0]
        for i, (m, s) in enumerate(zip(models, states)):
            v, c, e, a, g = self.one(m, s)
            vs.append(v); cs.append(c); attrs.append(a); gs.append(g)
            es.append(e + np.array([[vo[-1]], [co[-1]]]))
            vb.append(np.full(m.n, i, dtype=np.int64))
            cb.append(np.full(m.m, i, dtype=np.int64))
            vo.append(vo[-1] + m.n); co.append(co[-1] + m.m)
        f = lambda xs: torch.as_tensor(np.concatenate(xs, axis=0), dtype=torch.float32)
        i = torch.as_tensor(np.concatenate(es, axis=1), dtype=torch.long)
        a = f(attrs)
        return GraphBatch(
            {"var": f(vs), "con": f(cs)},
            {("var", "con"): (i, a), ("con", "var"): (i.flip(0), a)},
            {"var": torch.as_tensor(np.concatenate(vb)), "con": torch.as_tensor(np.concatenate(cb))},
            torch.as_tensor(np.stack(gs), dtype=torch.float32),
            {"var": torch.tensor(vo), "con": torch.tensor(co)},
        )
