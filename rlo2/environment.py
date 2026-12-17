"""Generic deterministic transitions, independent of rewards and learning methods."""
from dataclasses import dataclass
from enum import Enum
import numpy as np
from .model import Model, VariableType
from .propagation import propagate
from .completion import complete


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
    deductions: np.ndarray | None = None
    trials: np.ndarray | None = None

    failed_probes: int = 0

    def replay_inputs(self):
        """Rebuild a pre-finish state with env.from_assignment(**state.replay_inputs())."""
        return dict(commitments=self.commitments.copy(), candidate=self.trials.copy(),
                    deductions=self.deductions.copy(), steps=self.steps,
                    failed_probes=self.failed_probes, node_seed=self.node_seed)

    def copy(self):
        return State(*(x.copy() for x in (self.commitments, self.candidate, self.lower,
                                         self.upper, self.row_min, self.row_max)),
                     self.status, self.steps, self.propagation_passes, self.converged, self.node_seed,
                     self.deductions.copy(), self.trials.copy(), self.failed_probes)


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
    def __init__(self, model: Model, *, propagation=True, reject_dead_ends=True, max_passes=None, allow_lp=True):
        self.model = model
        self.propagation = propagation
        self.reject_dead_ends = reject_dead_ends
        self.max_passes = max(32, model.n) if max_passes is None else max_passes
        self.allow_lp = allow_lp

    def reset(self, seed=0):
        empty = np.full(self.model.n, np.nan)
        return self.from_assignment(empty, node_seed=seed)

    def from_assignment(self, commitments, candidate=None, *, steps=0, node_seed=0, deductions=None,
                        failed_probes=0):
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
        trials = candidate.copy()
        trials[fixed] = np.nan
        deductions = np.full(self.model.n, np.nan) if deductions is None else deductions.copy()
        known = np.isfinite(deductions)
        lo[known] = np.maximum(lo[known], deductions[known])
        hi[known] = np.minimum(hi[known], deductions[known])
        p = propagate(self.model, lo, hi, max_passes=self.max_passes if self.propagation else 0)
        implied = (p.lower == p.upper) & np.isfinite(p.lower)
        candidate[fixed] = commitments[fixed]
        unknown_implied = implied & np.isnan(candidate)
        candidate[unknown_implied] = p.lower[unknown_implied]
        status = Status.DEAD_END if p.infeasible else Status.RUNNING
        state = State(commitments, candidate, p.lower, p.upper, p.row_min, p.row_max,
                     status, steps, p.passes, p.converged, node_seed, deductions, trials, failed_probes)
        # Even without full propagation, two impossible values certify a dead end.
        if not p.infeasible and self._binary_blocked(state).any():
            state.status = Status.DEAD_END
        return state

    def snapshot(self, state):
        return state.copy()

    def observe(self, state):
        return state.copy()

    def restore(self, snapshot):
        return snapshot.copy()

    def objective_contribution(self, state):
        fixed = np.isfinite(state.candidate)
        return float(self.model.c[fixed] @ state.candidate[fixed] + self.model.offset)

    def _binary_blocked(self, state):
        free = (self.model.kinds == VariableType.BINARY) & (state.lower < state.upper)
        return free & ~self._binary_mask(state).any(axis=1)

    def _binary_mask(self, state):
        m = self.model
        # Evaluate all binary alternatives directly on sparse edges.
        edges = m.kinds[m.A.indices] == VariableType.BINARY
        r, j, a = m.edge_rows[edges], m.A.indices[edges], m.A.data[edges]
        mask = np.ones((m.n, 2), dtype=bool)
        scale = m.row_scale[r]
        for v in (0, 1):
            mn = state.row_min[r] + a * (v - np.where(a > 0, state.lower[j], state.upper[j]))
            mx = state.row_max[r] + a * (v - np.where(a > 0, state.upper[j], state.lower[j]))
            bad = (mn > m.row_upper[r] + 1e-8 * scale) | (mx < m.row_lower[r] - 1e-8 * scale)
            mask[j[bad], v] = False
        return mask

    def candidates(self, state):
        """All binary fix-to-0/1 choices and cheap, sound necessary row checks.

        A true flag means *not proven infeasible*, never guaranteed extendable.
        Candidate generation is deliberately separate from transition semantics.
        """
        m = self.model
        cols = np.flatnonzero((m.kinds == VariableType.BINARY) & (state.lower < state.upper))
        vars_ = np.repeat(cols, 2)
        vals = np.tile([0., 1.], len(cols))
        mask = self._binary_mask(state)[cols].ravel()
        if state.status == Status.DEAD_END:
            mask[:] = False
        old = np.nan_to_num(state.candidate[vars_], nan=0.0)
        return Candidates(vars_, vals, mask, m.c[vars_] * (vals - old))

    def step(self, state, action):
        m = self.model
        if action.kind == "finish":
            out = state.copy()
            out.steps += 1
            reason = "provided"
            if state.status != Status.DEAD_END:
                out.candidate, reason = complete(m, state, self.allow_lp)
            if state.status == Status.DEAD_END:
                out.status = Status.DEAD_END
            elif reason == "lp_infeasible":
                out.status = Status.INVALID_SOLUTION
            elif not np.isfinite(out.candidate).all():
                out.status = Status.NEEDS_COMPLETION
            elif m.check(out.candidate):
                out.status = Status.COMPLETE
            else:
                out.status = Status.INVALID_SOLUTION
            return StepResult(out, True, reason, 0.0, 0)

        if action.kind == "stop_binary":
            j = np.flatnonzero((m.kinds == VariableType.BINARY) & (state.lower < state.upper))
            action = Action("fix", tuple(j), tuple(np.zeros(len(j))))
        indices = np.asarray(action.indices, dtype=int)
        values = np.asarray(action.values, dtype=float)
        if len(set(indices)) != len(indices) or np.any(indices < 0) or np.any(indices >= m.n):
            return StepResult(state.copy(), False, "invalid_indices", None, 0)
        commitments, point = state.commitments.copy(), state.trials.copy()
        deductions = state.deductions.copy()
        if action.kind == "release":
            commitments[indices] = np.nan
            # Drop values derived from former commitments; do not retain accidental fixings.
            deductions[:] = np.nan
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
        out = self.from_assignment(commitments, point, steps=state.steps + 1, node_seed=state.node_seed,
                                   deductions=deductions, failed_probes=state.failed_probes)
        if out.status == Status.DEAD_END and self.reject_dead_ends:
            # A failed single binary probe proves its opposite only in this branch.
            if (action.kind == "fix" and len(indices) == 1
                    and m.kinds[indices[0]] == VariableType.BINARY
                    and state.lower[indices[0]] < state.upper[indices[0]]):
                deductions[indices] = 1 - values
                revised = self.from_assignment(state.commitments, state.trials, steps=state.steps,
                                               node_seed=state.node_seed, deductions=deductions,
                                               failed_probes=state.failed_probes + 1)
                return StepResult(revised, False, "failed_probe", None,
                                  out.propagation_passes + revised.propagation_passes)
            return StepResult(state.copy(), False, out.status.value, None, out.propagation_passes)
        delta = self.objective_contribution(out) - self.objective_contribution(state)
        return StepResult(out, True, out.status.value, delta, out.propagation_passes)
