"""Diagnostic policies. Recompute candidates after every failed probe."""
import numpy as np
from .environment import Environment, Action, Status


def diagnostic(instance, method="random", seed=0):
    if method not in {"random", "myopic"}:
        raise ValueError(method)
    env = Environment(instance.model)
    state = env.reset(seed)
    rng = np.random.default_rng(seed)
    attempts = accepted = passes = 0
    while state.status == Status.RUNNING and attempts < instance.model.n:
        c = env.candidates(state)
        if not len(c.variables):
            break
        if (~c.not_proven_infeasible.reshape(-1, 2).any(axis=1)).any():
            state.status = Status.DEAD_END
            break
        order = np.flatnonzero(c.not_proven_infeasible)
        if method == "random":
            i = rng.choice(order)
        else:
            ones = order[c.values[order] == 1]
            if not len(ones):
                state = env.step(state, Action.stop_binary()).state
                break
            i = ones[np.argmin(c.objective_delta[ones])]
        out = env.step(state, Action.fix(int(c.variables[i]), float(c.values[i])))
        attempts += 1
        passes += out.propagation_passes
        accepted += int(out.accepted)
        state = out.state
    finish = env.step(state, Action.finish())
    return finish.state, {"attempts": attempts, "accepted": accepted, "propagation_passes": passes,
                          "completion": finish.reason, "status": finish.state.status.value}
