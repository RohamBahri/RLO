"""CPU tests require only NumPy and SciPy, and run with unittest or pytest."""
import itertools
import tempfile
import unittest
from pathlib import Path
import numpy as np
from rlo2.model import Model, Builder, VariableType
from rlo2.problems import knapsack, gap, cvrp, check
from rlo2.propagation import propagate
from rlo2.environment import Action, Environment, Status
from rlo2.evaluation import reference, metrics
from rlo2.data import generate, stable_seed, save_instance, load_instance, train_stream
from rlo2.rollout import diagnostic


class FoundationTests(unittest.TestCase):
    def test_round_trip(self):
        inst = cvrp(5, 1)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "a"
            save_instance(inst, p)
            other = load_instance(p)
            np.testing.assert_array_equal(inst.model.A.toarray(), other.model.A.toarray())
            for field in ("c", "lower", "upper", "row_lower", "row_upper", "kinds"):
                np.testing.assert_array_equal(getattr(inst.model, field), getattr(other.model, field))
            self.assertEqual(inst.data, other.data)

    def test_binary_native_formulation_equivalence(self):
        for inst in (knapsack(6, 2), knapsack(5, 3, extra=True),
                     gap(4, 3, resources=2, extra=True), gap(4, 3, formulation="negated")):
            for x in itertools.product([0., 1.], repeat=inst.model.n):
                native = check(inst, x)
                self.assertEqual(inst.model.check(x), native.feasible)
                if native.feasible:
                    self.assertAlmostEqual(inst.model.native_objective(x), native.cost)

    def test_cvrp_binary_projection(self):
        # Check every arc vector of a 3-customer instance against native routes.
        # The continuous auxiliary feasibility is determined by an independent LP.
        from scipy.optimize import linprog
        for family in ("default", "flow"):
            inst = cvrp(3, 11, formulation=family, extra=True)
            m = inst.model
            nb = int(np.count_nonzero(m.kinds == VariableType.BINARY))
            A = m.A.toarray()
            sides = np.r_[m.row_upper, -m.row_lower]
            full = np.vstack([A, -A])
            finite = np.isfinite(sides)
            for x in itertools.product([0., 1.], repeat=nb):
                # Most arc patterns violate visit/fleet rows outright. Cheap
                # certificates keep LP calls limited without assuming native correctness.
                lo, hi = m.lower.copy(), m.upper.copy()
                lo[:nb] = hi[:nb] = x
                p = propagate(m, lo, hi, max_passes=4)
                if p.infeasible:
                    feasible = False
                else:
                    res = linprog(np.zeros(m.n - nb), A_ub=full[finite, nb:],
                                  b_ub=sides[finite] - full[finite, :nb] @ x,
                                  bounds=list(zip(m.lower[nb:], m.upper[nb:])), method="highs")
                    feasible = res.success
                native = check(inst, np.r_[x, np.zeros(m.n - nb)])
                self.assertEqual(native.feasible, feasible)

    def test_propagation_exhaustive_soundness(self):
        # Independent enumeration, including negative coefficients and equalities.
        rng = np.random.default_rng(4)
        for _ in range(30):
            b = Builder()
            for _ in range(5):
                b.var()
            A = rng.integers(-3, 4, (3, 5))
            witness = rng.integers(2, size=5)
            for row, target in zip(A, A @ witness):
                b.row(dict(enumerate(row)), lower=target-1, upper=target)
            model = b.build()
            for j in range(5):
                lo, hi = model.lower.copy(), model.upper.copy()
                lo[j] = hi[j] = rng.integers(2)
                p = propagate(model, lo, hi)
                completions = [np.asarray(x) for x in itertools.product([0., 1.], repeat=5)
                               if x[j] == lo[j] and model.check(x)]
                if completions:
                    self.assertFalse(p.infeasible)
                    for x in completions:
                        self.assertTrue(np.all(x >= p.lower-1e-7))
                        self.assertTrue(np.all(x <= p.upper+1e-7))
                if p.infeasible:
                    self.assertEqual(completions, [])

    def test_unknown_is_not_certified_feasible(self):
        # x+y=1, x+z=1, y+z=1 is infeasible over binaries,
        # but ordinary interval propagation cannot detect the contradiction.
        b = Builder()
        for _ in range(3): b.var()
        for i, j in [(0, 1), (0, 2), (1, 2)]:
            b.row({i: 1, j: 1}, lower=1, upper=1)
        env = Environment(b.build())
        state = env.reset()
        self.assertEqual(state.status, Status.RUNNING)
        self.assertEqual(env.step(state, Action.finish()).state.status, Status.NEEDS_COMPLETION)
        self.assertFalse(env.step(state, Action.fix(0, 1)).accepted)

    def test_unbounded_and_zero_rhs(self):
        b = Builder()
        a = b.var(lower=-np.inf, upper=np.inf, kind=VariableType.CONTINUOUS)
        z = b.var()
        b.row({a: 1, z: -2}, lower=0, upper=0)
        model = b.build()
        p = propagate(model)
        self.assertFalse(p.infeasible)
        self.assertGreaterEqual(p.lower[a], -1e-7)
        self.assertLessEqual(p.upper[a], 2 + 1e-7)
        self.assertTrue(np.all(model.row_scale > 0))

    def test_solution_reachability_and_snapshot(self):
        for inst in (knapsack(5, 10), gap(3, 10), cvrp(4, 10), cvrp(4, 10, formulation="flow")):
            r = reference(inst, 15)
            self.assertIsNotNone(r.solution)
            x = np.asarray(r.solution)
            env = Environment(inst.model)
            state = env.reset(seed=20)
            order = np.random.default_rng(3).permutation(inst.model.n)
            for j in order:
                if inst.model.kinds[j] != VariableType.BINARY:
                    continue
                snap = env.snapshot(state)
                out = env.step(state, Action.fix(int(j), float(round(x[j]))))
                self.assertTrue(out.accepted, out.reason)
                replay = env.step(env.restore(snap), Action.fix(int(j), float(round(x[j]))))
                np.testing.assert_allclose(out.state.candidate, replay.state.candidate, equal_nan=True)
                state = out.state
            j = np.flatnonzero(inst.model.kinds == VariableType.CONTINUOUS)
            if len(j): state = env.step(state, Action.change(j, x[j])).state
            state = env.step(state, Action.finish()).state
            self.assertEqual(state.status, Status.COMPLETE)
            self.assertTrue(check(inst, state.candidate).feasible)
            self.assertAlmostEqual(inst.model.objective(state.candidate), r.objective)
            self.assertTrue(metrics(inst, state.candidate, r)["feasible"])

    def test_set_and_release_are_separate(self):
        inst = gap(3, 1, resources=2)
        env = Environment(inst.model)
        state = env.reset()
        r = reference(inst)
        x = np.asarray(r.solution)
        out = env.step(state, Action.change(tuple(range(len(x))), tuple(x)))
        self.assertTrue(out.accepted)
        self.assertTrue(np.isnan(out.state.commitments).all())
        self.assertEqual(env.step(out.state, Action.finish()).state.status, Status.COMPLETE)
        fix = env.step(state, Action.fix(0, x[0]))
        self.assertTrue(fix.accepted)
        released = env.step(fix.state, Action.release(0)).state
        np.testing.assert_allclose(released.lower, state.lower)
        np.testing.assert_allclose(released.upper, state.upper)

    def test_diagnostic_does_not_claim_completion(self):
        for family in ("knapsack", "gap", "cvrp"):
            inst = generate(family, 5, 6)
            state, _ = diagnostic(inst)
            if state.status == Status.COMPLETE:
                self.assertTrue(check(inst, state.candidate).feasible)
                self.assertTrue(inst.model.check(state.candidate))

    def test_same_native_alternate_and_seed(self):
        s = stable_seed("test", 1, "gap")
        a = generate("gap", 5, s)
        b = generate("gap", 5, s, regime="alternative")
        self.assertEqual(a.data, b.data)
        stream = train_stream(4)
        self.assertEqual(next(stream).data, next(train_stream(4)).data)
        self.assertNotEqual(stable_seed("validation", 1), stable_seed("test", 1))


if __name__ == "__main__":
    unittest.main()
