"""Generic deterministic transitions, independent of rewards and learning methods."""
from dataclasses import dataclass
from enum import Enum
import numpy as np
from .model import Model, VariableType
from .propagation import activity_bounds, propagate


class Status(str, Enum):
    RUNNING = "running"
    DEAD_END = "certified_dead_end"
    COMPLETE = "complete_feasible"
    NEEDS_COMPLETION = "needs_completion"
    INVALID_SOLUTION = "invalid_solution"


@dataclass(frozen=True)
class Action:
    kind: str
    indices: tuple[int, ...] = ()
    values: tuple[float, ...] = ()

    @classmethod
    def fix(cls, j, value):
        return cls("fix", (j,), (value,))

    @classmethod
    def set(cls, j, value):
        return cls("set", (j,), (value,))

    @classmethod
    def change(cls, indices, values):
        """Atomic multi-variable candidate edit; does not change commitments."""
        return cls("set", tuple(indices), tuple(values))

    @classmethod
    def release(cls, j):
        return cls("release", (j,))

    @classmethod
    def finish(cls):
        return cls("finish")

    @classmethod
    def stop_binary(cls):
        """Explicit constructive convention: fix remaining free binaries to zero."""
        return cls("stop_binary")


@dataclass
class State:
    commitments: np.ndarray  # NaN means free; explicit commitments only
    candidate: np.ndarray    # NaN means unknown; candidate values are not commitments
    lower: np.ndarray
    upper: np.ndarray
    row_min: np.ndarray
    row_max: np.ndarray
    status: Status
    steps: int
    propagation_passes: int
    converged: bool
    node_seed: int = 0

    def copy(self):
        return State(*(x.copy() for x in (self.commitments, self.candidate, self.lower,
                                         self.upper, self.row_min, self.row_max)),
                     self.status, self.steps, self.propagation_passes, self.converged, self.node_seed)


@dataclass
class StepResult:
    state: State
    accepted: bool
    reason: str
    objective_delta: float | None
    propagation_passes: int
    # No reward: learning methods decide how to use mathematical feedback.


@dataclass
class Candidates:
    variables: np.ndarray
    values: np.ndarray
    not_proven_infeasible: np.ndarray
    objective_delta: np.ndarray


class Environment:
    def __init__(self, model: Model, *, propagation=True, reject_dead_ends=True, max_passes=32):
        self.model = model
        self.propagation = propagation
        self.reject_dead_ends = reject_dead_ends
        self.max_passes = max_passes

    def reset(self, seed=0):
        empty = np.full(self.model.n, np.nan)
        return self.from_assignment(empty, node_seed=seed)

    def from_assignment(self, commitments, candidate=None, *, steps=0, node_seed=0):
        commitments = np.array(commitments, dtype=float, copy=True)
        candidate = commitments.copy() if candidate is None else np.array(candidate, dtype=float, copy=True)
        if commitments.shape != (self.model.n,) or candidate.shape != commitments.shape:
            raise ValueError("State has wrong dimension")
        fixed = ~np.isnan(commitments)
        if not np.isfinite(commitments[fixed]).all():
            raise ValueError("Infinite assignment")
        lo, hi = self.model.lower.copy(), self.model.upper.copy()
        lo[fixed] = np.maximum(lo[fixed], commitments[fixed])
        hi[fixed] = np.minimum(hi[fixed], commitments[fixed])
        invalid_integer = (fixed & (self.model.kinds != VariableType.CONTINUOUS)
                           & (np.nan_to_num(commitments) != np.rint(np.nan_to_num(commitments))))
        if invalid_integer.any():
            raise ValueError("Non-integral commitment")
        p = propagate(self.model, lo, hi, max_passes=self.max_passes if self.propagation else 0)
        implied = (p.lower == p.upper) & np.isfinite(p.lower)
        candidate[fixed] = commitments[fixed]
        unknown_implied = implied & np.isnan(candidate)
        candidate[unknown_implied] = p.lower[unknown_implied]
        status = Status.DEAD_END if p.infeasible else Status.RUNNING
        return State(commitments, candidate, p.lower, p.upper, p.row_min, p.row_max,
                     status, steps, p.passes, p.converged, node_seed)

    def snapshot(self, state):
        return state.copy()

    def observe(self, state):
        return state.copy()

    def restore(self, snapshot):
        return snapshot.copy()

    def objective_contribution(self, state):
        fixed = np.isfinite(state.candidate)
        return float(self.model.c[fixed] @ state.candidate[fixed] + self.model.offset)

    def candidates(self, state):
        """All binary fix-to-0/1 choices and cheap, sound necessary row checks.

        A true flag means *not proven infeasible*, never guaranteed extendable.
        Candidate generation is deliberately separate from transition semantics.
        """
        m = self.model
        cols = np.flatnonzero((m.kinds == VariableType.BINARY) & (state.lower < state.upper))
        vars_ = np.repeat(cols, 2)
        vals = np.tile([0., 1.], len(cols))
        mask = np.ones(len(vars_), dtype=bool)
        csc = m.A.tocsc()
        scale = m.row_scale
        for i, (j, v) in enumerate(zip(vars_, vals)):
            if not state.lower[j] <= v <= state.upper[j] or state.status == Status.DEAD_END:
                mask[i] = False
                continue
            s, e = csc.indptr[j:j + 2]
            rows, a = csc.indices[s:e], csc.data[s:e]
            # On unbounded rows skip this cheap certificate rather than subtract infinity.
            old_lo = a * np.where(a > 0, state.lower[j], state.upper[j])
            old_hi = a * np.where(a > 0, state.upper[j], state.lower[j])
            mn = state.row_min[rows] - old_lo + a * v
            mx = state.row_max[rows] - old_hi + a * v
            eps = 1e-8 * (scale[rows] + np.where(np.isfinite(mn), abs(mn), 0)
                          + np.where(np.isfinite(mx), abs(mx), 0))
            mask[i] = not (np.any(mn > m.row_upper[rows] + eps)
                           or np.any(mx < m.row_lower[rows] - eps))
        old = np.nan_to_num(state.candidate[vars_], nan=0.0)
        return Candidates(vars_, vals, mask, m.c[vars_] * (vals - old))

    def step(self, state, action):
        m = self.model
        if action.kind == "finish":
            out = state.copy()
            out.steps += 1
            if state.status == Status.DEAD_END:
                out.status = Status.DEAD_END
            elif not np.isfinite(out.candidate).all():
                out.status = Status.NEEDS_COMPLETION
            elif m.check(out.candidate):
                out.status = Status.COMPLETE
            else:
                out.status = Status.INVALID_SOLUTION
            return StepResult(out, True, out.status.value, 0.0, 0)

        if action.kind == "stop_binary":
            j = np.flatnonzero((m.kinds == VariableType.BINARY) & (state.lower < state.upper))
            action = Action("fix", tuple(j), tuple(np.zeros(len(j))))
        indices = np.asarray(action.indices, dtype=int)
        values = np.asarray(action.values, dtype=float)
        if len(set(indices)) != len(indices) or np.any(indices < 0) or np.any(indices >= m.n):
            return StepResult(state.copy(), False, "invalid_indices", None, 0)
        commitments, point = state.commitments.copy(), state.candidate.copy()
        if action.kind == "release":
            commitments[indices] = np.nan
            # Drop values derived from former commitments; do not retain accidental fixings.
            point = commitments.copy()
        elif action.kind in {"fix", "set"}:
            if len(values) != len(indices) or not np.isfinite(values).all():
                return StepResult(state.copy(), False, "invalid_values", None, 0)
            integral = m.kinds[indices] != VariableType.CONTINUOUS
            # Reject real domain violations; tolerate only floating-point roundoff
            # at continuous bounds (for example a solver returning Q + 1e-14).
            bound_scale = np.maximum(1., np.maximum(
                np.where(np.isfinite(m.lower[indices]), abs(m.lower[indices]), 0.),
                np.where(np.isfinite(m.upper[indices]), abs(m.upper[indices]), 0.)))
            eps = np.where(integral, 0., 1e-9 * bound_scale)
            if (np.any(values < m.lower[indices] - eps) or np.any(values > m.upper[indices] + eps)
                    or np.any(values[integral] != np.rint(values[integral]))):
                return StepResult(state.copy(), False, "outside_original_domain", None, 0)
            values = np.clip(values, m.lower[indices], m.upper[indices])
            fixed = np.isfinite(commitments[indices])
            if np.any(fixed & (commitments[indices] != values)):
                return StepResult(state.copy(), False, "release_commitment_first", None, 0)
            if action.kind == "fix":
                commitments[indices] = values
            # SET edits a trial point, which may violate implied bounds/constraints.
            # FIX commits a domain value; propagation and reject_dead_ends handle that.
            point[indices] = values
        else:
            return StepResult(state.copy(), False, "unknown_action", None, 0)
        out = self.from_assignment(commitments, point, steps=state.steps + 1, node_seed=state.node_seed)
        if out.status == Status.DEAD_END and self.reject_dead_ends:
            return StepResult(state.copy(), False, out.status.value, None, out.propagation_passes)
        delta = self.objective_contribution(out) - self.objective_contribution(state)
        return StepResult(out, True, out.status.value, delta, out.propagation_passes)
