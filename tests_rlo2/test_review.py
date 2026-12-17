import unittest
import numpy as np

from rlo2 import Builder, Action, Environment, VariableType
from rlo2.environment import Status
from rlo2.problems import cvrp, check, arc_indices


class ReviewTests(unittest.TestCase):
    def test_finish_both_route_formulations(self):
        for formulation in ("default", "flow"):
            inst = cvrp(4, 12, vehicles=1, formulation=formulation)
            env = Environment(inst.model)
            links = {(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)}
            x = np.full(inst.model.n, np.nan)
            x[:20] = [int(a in links) for a in arc_indices(4)]
            result = env.step(env.from_assignment(x), Action.finish())
            self.assertEqual(result.state.status, Status.COMPLETE)
            self.assertTrue(check(inst, result.state.candidate).feasible)
            np.testing.assert_equal(result.state.candidate[:20], x[:20])

    def test_lp_does_not_make_decisions(self):
        b = Builder()
        b.var(kind=VariableType.CONTINUOUS)
        b.var(kind=VariableType.CONTINUOUS)
        b.row({0: 1, 1: 1}, lower=1, upper=1)
        env = Environment(b.build())
        result = env.step(env.reset(), Action.finish())
        self.assertEqual(result.reason, "feasibility_lp")
        self.assertEqual(result.state.status, Status.COMPLETE)
        env = Environment(b.build(), allow_lp=False)
        self.assertEqual(env.step(env.reset(), Action.finish()).state.status, Status.NEEDS_COMPLETION)
        b.var(cost=1, kind=VariableType.CONTINUOUS)
        env = Environment(b.build())
        self.assertEqual(env.step(env.reset(), Action.finish()).state.status, Status.NEEDS_COMPLETION)

    def test_probe_and_release(self):
        # When x=1, y must be both zero and one. Propagation needs the probe.
        b = Builder()
        x, y, z = b.var(), b.var(), b.var()
        b.row({x: 1, y: 1}, upper=1)
        b.row({x: 1, y: -1, z: 1}, upper=1)
        env = Environment(b.build())
        s = env.step(env.reset(), Action.fix(z, 1)).state
        out = env.step(s, Action.fix(x, 1))
        self.assertFalse(out.accepted)
        self.assertEqual(out.state.upper[x], 0)
        self.assertEqual(s.upper[x], 1)
        trial = env.step(out.state, Action.set(y, 1)).state
        released = env.step(trial, Action.release(z)).state
        self.assertEqual(released.upper[x], 1)
        self.assertTrue(np.isnan(released.candidate[x]))
        self.assertEqual(released.candidate[y], 1)

    def test_both_values_impossible(self):
        b = Builder()
        for _ in range(3):
            b.var()
        for i, j in [(0, 1), (0, 2), (1, 2)]:
            b.row({i: 1, j: 1}, lower=1, upper=1)
        env = Environment(b.build())
        out = env.step(env.reset(), Action.fix(0, 1))
        self.assertFalse(out.accepted)
        self.assertEqual(out.state.status, Status.DEAD_END)

    def test_cheap_certificate_without_propagation(self):
        b = Builder()
        x, y = b.var(), b.var()
        b.row({x: 1, y: 1}, upper=1)
        b.row({x: 1, y: -1}, lower=0)
        env = Environment(b.build(), propagation=False, reject_dead_ends=False)
        s = env.step(env.reset(), Action.fix(y, 1)).state
        self.assertEqual(s.status, Status.DEAD_END)
        self.assertFalse(env.candidates(s).not_proven_infeasible.any())
        self.assertEqual(env.step(s, Action.release(y)).state.status, Status.RUNNING)

    def test_replay_failed_probe(self):
        b = Builder()
        x, y, z = b.var(), b.var(), b.var()
        b.row({x: 1, y: 1}, upper=1)
        b.row({x: 1, y: -1}, upper=0)
        env = Environment(b.build())
        s = env.step(env.reset(42), Action.fix(x, 1)).state
        self.assertEqual((s.steps, s.failed_probes), (0, 1))
        s = env.step(s, Action.set(z, 1)).state
        rebuilt = env.from_assignment(**s.replay_inputs())
        for key in vars(s):
            np.testing.assert_equal(getattr(s, key), getattr(rebuilt, key))

    def test_large_cells_are_optional(self):
        from rlo2.data import cells, SIZES
        extra = set(cells(True)) - set(cells())
        self.assertEqual(len(extra), 6)
        for family, axis, n, regime in extra:
            self.assertIn(n, [k * max(SIZES[family]["train"]) for k in (2, 3)])
