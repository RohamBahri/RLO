"""Canonical sparse MILP. All objectives are minimized internally."""

from dataclasses import dataclass
from enum import IntEnum
from functools import cached_property
import numpy as np
from scipy.sparse import csr_matrix


class VariableType(IntEnum):
    BINARY = 0
    INTEGER = 1
    CONTINUOUS = 2


@dataclass(frozen=True)
class Model:
    A: csr_matrix
    c: np.ndarray
    row_lower: np.ndarray
    row_upper: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    kinds: np.ndarray
    offset: float = 0.0
    objective_sign: int = 1

    def __post_init__(self):
        A = csr_matrix(self.A, dtype=np.float64).copy()
        A.sum_duplicates()
        A.eliminate_zeros()
        A.sort_indices()
        m, n = A.shape
        for name, size, dtype in (
            ("c", n, float), ("lower", n, float), ("upper", n, float),
            ("kinds", n, np.int8), ("row_lower", m, float), ("row_upper", m, float),
        ):
            array = np.array(getattr(self, name), dtype=dtype, copy=True)
            if array.shape != (size,) or np.isnan(array).any():
                raise ValueError(f"Invalid {name}: expected {size} non-NaN entries")
            array.setflags(write=False)
            object.__setattr__(self, name, array)
        if not np.isfinite(A.data).all() or not np.isfinite(self.c).all():
            raise ValueError("Coefficients must be finite")
        if not np.isfinite(self.offset) or self.objective_sign not in (-1, 1):
            raise ValueError("Invalid objective")
        for lo, hi in [(self.lower, self.upper), (self.row_lower, self.row_upper)]:
            if np.any(lo > hi) or np.isposinf(lo).any() or np.isneginf(hi).any():
                raise ValueError("Invalid bounds")
        if not np.isin(self.kinds, list(VariableType)).all():
            raise ValueError("Unknown variable type")
        binary = self.kinds == VariableType.BINARY
        if np.any(self.lower[binary] < 0) or np.any(self.upper[binary] > 1):
            raise ValueError("Binary variables must have bounds within [0, 1]")
        for a in (A.data, A.indices, A.indptr):
            a.setflags(write=False)
        object.__setattr__(self, "A", A)

    @property
    def n(self):
        return self.A.shape[1]

    @property
    def m(self):
        return self.A.shape[0]

    @cached_property
    def edge_rows(self):
        return np.repeat(np.arange(self.m), np.diff(self.A.indptr))

    @cached_property
    def row_scale(self):
        a = np.asarray(abs(self.A).max(axis=1).toarray()).ravel() if self.n else np.zeros(self.m)
        for bound in (self.row_lower, self.row_upper):
            a = np.maximum(a, np.where(np.isfinite(bound), np.abs(bound), 0))
        return np.maximum(a, 1e-12)

    @cached_property
    def objective_scale(self):
        return max(float(np.max(np.abs(self.c), initial=0)), 1e-12)

    def objective(self, x):
        return float(self.c @ np.asarray(x) + self.offset)

    def native_objective(self, x):
        return self.objective_sign * self.objective(x)

    def check(self, x, tol=1e-7):
        """Numerical verification of a *complete* assignment, not a proof of extendability."""
        x = np.asarray(x, dtype=float)
        if x.shape != (self.n,) or not np.isfinite(x).all():
            return False
        integer = self.kinds != VariableType.CONTINUOUS
        if np.any(np.abs(x[integer] - np.rint(x[integer])) > tol):
            return False
        if np.any(x < self.lower - tol) or np.any(x > self.upper + tol):
            return False
        ax = self.A @ x
        eps = tol * self.row_scale
        return bool(np.all(ax >= self.row_lower - eps) and np.all(ax <= self.row_upper + eps))

    def save(self, path):
        np.savez_compressed(
            path, data=self.A.data, indices=self.A.indices, indptr=self.A.indptr,
            shape=self.A.shape, c=self.c, row_lower=self.row_lower, row_upper=self.row_upper,
            lower=self.lower, upper=self.upper, kinds=self.kinds,
            offset=self.offset, objective_sign=self.objective_sign,
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            A = csr_matrix((f["data"], f["indices"], f["indptr"]), shape=tuple(f["shape"]))
            return cls(A, f["c"], f["row_lower"], f["row_upper"],
                       f["lower"], f["upper"], f["kinds"],
                       float(f["offset"]), int(f["objective_sign"]))


class Builder:
    """Readable formulation emitter; names and native instance data never reach the encoder."""
    def __init__(self, maximize=False):
        self.sign = -1 if maximize else 1
        self.c, self.lo, self.hi, self.kinds = [], [], [], []
        self.rows, self.cols, self.vals, self.rlo, self.rhi = [], [], [], [], []

    def var(self, cost=0.0, lower=0.0, upper=1.0, kind=VariableType.BINARY):
        j = len(self.c)
        self.c.append(self.sign * cost)
        self.lo.append(lower)
        self.hi.append(upper)
        self.kinds.append(kind)
        return j

    def row(self, terms, lower=-np.inf, upper=np.inf):
        r = len(self.rlo)
        for j, a in terms.items():
            if not 0 <= j < len(self.c):
                raise IndexError(j)
            if a:
                self.rows.append(r)
                self.cols.append(j)
                self.vals.append(a)
        self.rlo.append(lower)
        self.rhi.append(upper)
        return r

    def build(self):
        A = csr_matrix((self.vals, (self.rows, self.cols)),
                       shape=(len(self.rlo), len(self.c)), dtype=float)
        return Model(A, self.c, self.rlo, self.rhi, self.lo, self.hi, self.kinds,
                     objective_sign=self.sign)
