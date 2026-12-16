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
