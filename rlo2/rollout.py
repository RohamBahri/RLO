"""Non-learning diagnostic rollouts. Failed/incomplete attempts remain failures."""
import numpy as np
from .environment import Environment, Action, Status


def diagnostic(instance, method="random", seed=0):
    if method not in {"random", "myopic"}:
        raise ValueError(method)
    env = Environment(instance.model)
    state = env.reset(seed)
    rng = np.random.default_rng(seed)
    attempts = accepted = passes = 0
    # Not a training policy. No references, labels or heuristic solution are used.
    for _ in range(instance.model.n + 1):
        c = env.candidates(state)
        order = np.flatnonzero(c.not_proven_infeasible)
        if len(order) == 0:
            break
        if method == "random":
            rng.shuffle(order)
        else:
            order = order[np.argsort(c.objective_delta[order], kind="stable")]
        advanced = False
        for i in order:
            out = env.step(state, Action.fix(int(c.variables[i]), float(c.values[i])))
            attempts += 1
            passes += out.propagation_passes
            if out.accepted:
                state = out.state
                accepted += 1
                advanced = True
                break
        if not advanced:
            break
    state = env.step(state, Action.finish()).state
    return state, {"attempts": attempts, "accepted": accepted, "propagation_passes": passes,
                   "status": state.status.value}
