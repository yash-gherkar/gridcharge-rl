"""One metric function for every method (baselines, agent, oracle) so the comparison is fair."""
import numpy as np

from src import config as C


def episode_metrics(power_kw: np.ndarray, prices: np.ndarray,
                    delivered_kwh: np.ndarray, need_kwh: np.ndarray) -> dict:
    """power_kw: total station power per step (96,). delivered/need: per car."""
    power_kw = np.asarray(power_kw, dtype=float)
    cost = float((power_kw * C.DT_H * np.asarray(prices)[:C.STEPS] / 1000.0).sum())
    over = float(np.maximum(0.0, power_kw - C.GRID_LIMIT_KW).sum())
    over_steps = int((power_kw > C.GRID_LIMIT_KW + 1e-6).sum())
    missed = float(np.maximum(need_kwh - delivered_kwh, 0.0).sum())
    n_cars = len(need_kwh)
    on_time = float(np.mean(delivered_kwh >= C.ON_TIME_THRESHOLD * need_kwh)) if n_cars else 1.0
    return {
        "cost_eur": cost,
        "peak_kw": float(power_kw.max()),
        "on_time_pct": 100.0 * on_time,
        "over_limit_steps": over_steps,
        "missed_kwh": missed,
        "energy_kwh": float(power_kw.sum() * C.DT_H),
        "n_cars": n_cars,
        # same quantity the agent is trained on (reward = -objective)
        "objective": cost + C.LAM_MISS * missed + C.LAM_PEAK * over,
    }