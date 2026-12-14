"""Rule-based baselines. Each policy takes (env, obs) and returns charging fractions in [0, 1]."""
import numpy as np

from src import config as C


def uncontrolled(env, obs):
    """Charge at full power as soon as the car is plugged in (what happens today)."""
    return np.ones(env.n_ports)


def cheapest_slots(env, obs):
    """For each car, charge only in its cheapest 15-minute slots before departure."""
    frac = np.zeros(env.n_ports)
    for i in env.active_cars():
        slots_needed = int(np.ceil(env.remaining[i] / (env.max_kw * C.DT_H) - 1e-9))
        future = np.arange(env.t, env.dep[i])
        cheapest = future[np.argsort(env.prices[future], kind="stable")[:slots_needed]]
        if env.t in cheapest:
            frac[env.port[i]] = 1.0
    return frac


def least_laxity_first(env, obs):
    """Serve the cars with the least spare time first, never exceeding the grid limit."""
    frac = np.zeros(env.n_ports)
    idx = env.active_cars()
    if len(idx) == 0:
        return frac
    laxity = (env.dep[idx] - env.t) * C.DT_H - env.remaining[idx] / env.max_kw
    budget = env.grid_limit
    for i in idx[np.argsort(laxity)]:
        p = min(env.max_kw, env.remaining[i] / C.DT_H, budget)
        frac[env.port[i]] = p / env.max_kw
        budget -= p
    return frac


BASELINES = {
    "Uncontrolled": uncontrolled,
    "Cheapest slots": cheapest_slots,
    "Least laxity first": least_laxity_first,
}