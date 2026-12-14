"""Custom Gymnasium environment: one controller charges up to N_PORTS EVs for 24 h.

Episode  : 96 steps of 15 minutes, starting at START_HOUR local time.
Action   : Box(-1, 1, (N_PORTS,)); mapped to a charging fraction (a + 1) / 2 of MAX_KW.
Safety   : a car that has no slack left is charged at the minimum power it needs (must_charge_kw).
Reward   : -(energy cost + LAM_PEAK * kW over grid limit + LAM_MISS * kWh missing at departure)
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src import config as C

OBS_DIM = C.N_PORTS * 3 + 1 + C.LOOKAHEAD_HOURS + 3


def price_lookahead(window: np.ndarray, t: int) -> np.ndarray:
    """Mean price of each of the next LOOKAHEAD_HOURS hours (day-ahead prices are public)."""
    seg = window[t + 1: t + 1 + C.LOOKAHEAD_STEPS]
    return seg.reshape(C.LOOKAHEAD_HOURS, 4).mean(axis=1)


def must_charge_kw(remaining_kwh, steps_left, max_kw: float = C.MAX_KW):
    """Safety layer: minimum power NOW so that the car can still finish if it charged at full
    power in all later steps. Used by the environment and the API, so a car is never left
    uncharged by a bad policy; the agent only decides how much to delay or spread the rest."""
    later_kwh = np.maximum(np.asarray(steps_left) - 1, 0) * max_kw * C.DT_H
    return np.clip((np.asarray(remaining_kwh) - later_kwh) / C.DT_H, 0.0, max_kw)


def build_observation(connected, remaining_kwh, hours_to_departure,
                      price_now, price_ahead, step) -> np.ndarray:
    """The ONLY place where observations are built. The environment and the API both use it,
    so training and serving cannot drift apart."""
    connected = np.asarray(connected, dtype=np.float32)
    remaining = np.asarray(remaining_kwh, dtype=np.float32) * connected
    hours = np.asarray(hours_to_departure, dtype=np.float32) * connected
    ports = np.stack([connected, remaining / C.ENERGY_SCALE, hours / C.TIME_SCALE], axis=1).ravel()
    frac = step / C.STEPS
    obs = np.concatenate([
        ports,
        [price_now / C.PRICE_SCALE],
        np.asarray(price_ahead, dtype=np.float32) / C.PRICE_SCALE,
        [np.sin(2 * np.pi * frac), np.cos(2 * np.pi * frac), frac],
    ])
    return np.clip(obs, -10.0, 10.0).astype(np.float32)


class EVChargingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, windows, sessions, n_ports=C.N_PORTS, max_kw=C.MAX_KW,
                 grid_limit=C.GRID_LIMIT_KW, lam_peak=C.LAM_PEAK, lam_miss=C.LAM_MISS,
                 price_noise=0.0, reward_scale=1.0):
        super().__init__()
        self.windows = np.asarray(windows, dtype=np.float64)   # (n_days, 144) EUR/MWh
        self.sessions = np.asarray(sessions, dtype=np.float64)  # (n, 3)
        self.n_ports, self.max_kw, self.grid_limit = n_ports, max_kw, grid_limit
        self.lam_peak, self.lam_miss = lam_peak, lam_miss
        self.price_noise, self.reward_scale = price_noise, reward_scale
        self.action_space = spaces.Box(-1.0, 1.0, shape=(n_ports,), dtype=np.float32)
        self.observation_space = spaces.Box(-10.0, 10.0, shape=(OBS_DIM,), dtype=np.float32)
        self.t = 0

    # ---- scenario ----------------------------------------------------------
    def _make_scenario(self, rng: np.random.Generator):
        """Sample the cars of one day from the session table. Depends only on rng."""
        n_target = int(rng.integers(self.n_ports // 2 + 1, self.n_ports + 1))
        rows = self.sessions[rng.integers(len(self.sessions), size=n_target)]
        cars = []
        for arrival_min, stay_min, energy in rows:
            a = int(((arrival_min - C.START_HOUR * 60) % 1440) // 15)
            if a >= C.STEPS - 4:
                continue                                   # arrives too late to charge
            d = min(a + max(4, int(round(stay_min / 15))), C.STEPS)
            e = min(energy, 0.9 * self.max_kw * (d - a) * C.DT_H)   # always feasible
            cars.append((a, d, e))
        cars.sort()
        free_at = np.zeros(self.n_ports, dtype=int)
        arr, dep, need, port = [], [], [], []
        for a, d, e in cars:
            free = np.flatnonzero(free_at <= a)
            if len(free) == 0:
                continue                                   # no free port: car goes elsewhere
            p = int(free[0])
            free_at[p] = d
            arr.append(a); dep.append(d); need.append(e); port.append(p)
        return (np.array(arr, dtype=int), np.array(dep, dtype=int),
                np.array(need, dtype=float), np.array(port, dtype=int))

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        w = options.get("window", int(self.np_random.integers(len(self.windows))))
        scen_seed = options.get("scenario_seed", int(self.np_random.integers(2**31 - 1)))
        self.window_idx = int(w)
        self.prices = self.windows[self.window_idx].copy()
        if self.price_noise > 0 and "scenario_seed" not in options:   # training only
            self.prices *= 1.0 + self.price_noise * self.np_random.standard_normal(self.prices.shape)
        self.arr, self.dep, self.need, self.port = self._make_scenario(np.random.default_rng(scen_seed))
        self.remaining = self.need.copy()
        self.t = 0
        return self._obs(), {}

    # ---- helpers used by baselines, evaluation and tests --------------------
    def active_cars(self) -> np.ndarray:
        return np.flatnonzero((self.arr <= self.t) & (self.t < self.dep))

    def port_state(self):
        connected = np.zeros(self.n_ports)
        remaining = np.zeros(self.n_ports)
        hours = np.zeros(self.n_ports)
        idx = self.active_cars()
        connected[self.port[idx]] = 1.0
        remaining[self.port[idx]] = self.remaining[idx]
        hours[self.port[idx]] = (self.dep[idx] - self.t) * C.DT_H
        return connected, remaining, hours

    def _obs(self) -> np.ndarray:
        t = min(self.t, C.STEPS - 1)
        connected, remaining, hours = self.port_state()
        return build_observation(connected, remaining, hours, self.prices[t],
                                 price_lookahead(self.prices, t), t)

    # ---- dynamics -----------------------------------------------------------
    def step(self, action):
        frac = (np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0) + 1.0) / 2.0
        t = self.t
        idx = self.active_cars()
        p_car = np.zeros(len(self.arr))
        if len(idx):
            requested = np.maximum(frac[self.port[idx]] * self.max_kw,
                                   must_charge_kw(self.remaining[idx], self.dep[idx] - t, self.max_kw))
            useful = self.remaining[idx] / C.DT_H            # never charge more than needed
            p_car[idx] = np.minimum(requested, useful)
        energy = p_car * C.DT_H                              # kWh per car
        self.remaining = np.maximum(self.remaining - energy, 0.0)

        total_kw = float(p_car.sum())
        cost = float(energy.sum() * self.prices[t] / 1000.0)           # EUR/MWh -> EUR/kWh
        over_kw = max(0.0, total_kw - self.grid_limit)
        missed = float(self.remaining[self.dep == t + 1].sum())        # cars leaving now
        reward = -(cost + self.lam_peak * over_kw + self.lam_miss * missed) * self.reward_scale

        self.t += 1
        terminated = self.t >= C.STEPS
        info = {"cost": cost, "total_kw": total_kw, "over_kw": over_kw, "missed_kwh": missed}
        return self._obs(), reward, terminated, False, info