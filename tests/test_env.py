import numpy as np
from gymnasium.utils.env_checker import check_env

from src import config as C
from src.baselines.lp_oracle import solve_day
from src.baselines.rules import BASELINES
from src.env.ev_env import EVChargingEnv
from src.metrics import episode_metrics


def run(env, policy, window=0, seed=1):
    obs, _ = env.reset(options={"window": window, "scenario_seed": seed})
    power = np.zeros(C.STEPS)
    for t in range(C.STEPS):
        obs, _, term, _, info = env.step(2 * policy(env, obs) - 1)
        power[t] = info["total_kw"]
    assert term
    return power


def test_gymnasium_api(env):
    check_env(env, skip_render_check=True)


def test_same_seed_gives_same_scenario(env):
    env.reset(options={"window": 3, "scenario_seed": 7}); a = env.need.copy()
    env.reset(options={"window": 3, "scenario_seed": 7}); b = env.need.copy()
    assert np.array_equal(a, b)


def test_energy_never_negative_and_never_overcharged(env):
    run(env, lambda e, o: np.ones(e.n_ports))
    assert (env.remaining >= 0).all()
    assert (env.need - env.remaining <= env.need + 1e-9).all()


def test_only_connected_ports_draw_power(env):
    env.reset(options={"window": 0, "scenario_seed": 1})
    for _ in range(C.STEPS):
        n_active = len(env.active_cars())
        _, _, _, _, info = env.step(np.ones(env.n_ports))      # +1 = full power on every port
        assert info["total_kw"] <= env.max_kw * n_active + 1e-9
        if n_active == 0:
            assert info["total_kw"] == 0.0


def test_cost_scales_with_price(windows, sessions):
    a = EVChargingEnv(windows, sessions)
    b = EVChargingEnv(windows * 2.0, sessions)
    pa = run(a, BASELINES["Uncontrolled"]); pb = run(b, BASELINES["Uncontrolled"])
    ca = episode_metrics(pa, a.prices, a.need - a.remaining, a.need)["cost_eur"]
    cb = episode_metrics(pb, b.prices, b.need - b.remaining, b.need)["cost_eur"]
    assert np.isclose(cb, 2 * ca)


def test_step_cost_matches_metric_function(env):
    env.reset(options={"window": 2, "scenario_seed": 5})
    total_cost, power = 0.0, np.zeros(C.STEPS)
    for t in range(C.STEPS):
        _, _, _, _, info = env.step(np.ones(env.n_ports))
        total_cost += info["cost"]
        power[t] = info["total_kw"]
    m = episode_metrics(power, env.prices, env.need - env.remaining, env.need)
    assert np.isclose(total_cost, m["cost_eur"])


def test_oracle_is_never_worse_than_baselines(env):
    for window in range(5):
        objs = {}
        for name, policy in BASELINES.items():
            p = run(env, policy, window, seed=window)
            objs[name] = episode_metrics(p, env.prices, env.need - env.remaining, env.need)["objective"]
        P = solve_day(env.arr, env.dep, env.need, env.prices)
        oracle = episode_metrics(P.sum(0), env.prices, P.sum(1) * C.DT_H, env.need)["objective"]
        assert oracle <= min(objs.values()) + 1e-6, (window, oracle, objs)


def test_least_laxity_respects_grid_limit(env):
    p = run(env, BASELINES["Least laxity first"])
    assert p.max() <= C.GRID_LIMIT_KW + 1e-6


def test_safety_layer_finishes_cars_even_if_policy_never_charges(env):
    """A policy that always asks for zero power must still deliver the energy in time."""
    for window in range(5):
        run(env, lambda e, o: np.zeros(e.n_ports), window=window, seed=window)
        assert (env.remaining < 1e-6).all(), f"day {window}: cars left uncharged"