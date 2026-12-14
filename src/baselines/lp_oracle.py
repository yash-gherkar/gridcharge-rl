"""Optimal schedule for one day with perfect knowledge of prices and cars (linear program).

It is the theoretical best (a lower bound on cost), so you can report how close the agent gets.
The grid limit is a hard constraint here; missing energy is allowed but costs LAM_MISS per kWh,
exactly like in the agent's reward. Solver: HiGHS via scipy.optimize.linprog.
"""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from src import config as C


def solve_day(arr, dep, need, prices, max_kw=C.MAX_KW, grid_limit=C.GRID_LIMIT_KW,
              lam_miss=C.LAM_MISS):
    """Returns power per car and step, shape (n_cars, STEPS), in kW."""
    n = len(arr)
    power = np.zeros((n, C.STEPS))
    if n == 0:
        return power

    # variables: one power value per (car, step) while the car is plugged in, then one "miss" per car
    pairs = [(i, t) for i in range(n) for t in range(arr[i], dep[i])]
    m = len(pairs)
    car = np.array([i for i, _ in pairs])
    step = np.array([t for _, t in pairs])
    k = np.arange(m)

    cost = np.concatenate([C.DT_H * np.asarray(prices)[step] / 1000.0, np.full(n, lam_miss)])

    # rows 0..n-1   : -(delivered_i) - miss_i <= -need_i     (delivered + miss >= need)
    # rows n..2n-1  :   delivered_i          <=  need_i      (never over-deliver)
    # rows 2n..     :   sum_i power(i, t)    <=  grid_limit  (one row per step)
    rows = np.concatenate([car, n + car, 2 * n + step, np.arange(n)])
    cols = np.concatenate([k, k, k, m + np.arange(n)])
    vals = np.concatenate([np.full(m, -C.DT_H), np.full(m, C.DT_H), np.ones(m), np.full(n, -1.0)])
    A = coo_matrix((vals, (rows, cols)), shape=(2 * n + C.STEPS, m + n)).tocsr()
    b = np.concatenate([-np.asarray(need), np.asarray(need), np.full(C.STEPS, grid_limit)])
    bounds = [(0.0, max_kw)] * m + [(0.0, None)] * n

    res = linprog(cost, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"LP failed: {res.message}")
    power[car, step] = res.x[:m]
    return power