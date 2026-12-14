"""Compare PPO, rule-based baselines and the LP oracle on the same days with the same cars.

Usage:  python -m src.evaluate --seeds 0 1 2
Output: results/daily_metrics.csv, results/profiles.csv.gz, results/summary.csv,
        results/meta.json, models/ppo_best.zip
"""
import argparse
import json
import shutil

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from src import config as C
from src.baselines.lp_oracle import solve_day
from src.baselines.rules import BASELINES
from src.data.loaders import load_sessions, load_split
from src.env.ev_env import EVChargingEnv
from src.metrics import episode_metrics

SCENARIO_SEED_OFFSET = 100_000   # same cars for every method on the same day


def agent_policy(model):
    def policy(env, obs):
        action, _ = model.predict(obs, deterministic=True)
        return (action + 1.0) / 2.0
    return policy


def run_policy(env, policy, window, scenario_seed):
    obs, _ = env.reset(options={"window": window, "scenario_seed": scenario_seed})
    power = np.zeros(C.STEPS)
    for t in range(C.STEPS):
        frac = policy(env, obs)
        obs, _, _, _, info = env.step(2.0 * np.asarray(frac) - 1.0)
        power[t] = info["total_kw"]
    return power, env.need - env.remaining


def select_best_seed(models, sessions, max_days=61):
    """Pick the seed with the lowest mean objective on the VALIDATION period."""
    windows, _ = load_split("val")
    env = EVChargingEnv(windows, sessions)
    scores = {}
    for seed, model in models.items():
        objs = []
        for k in range(min(len(windows), max_days)):
            power, delivered = run_policy(env, agent_policy(model), k, SCENARIO_SEED_OFFSET + k)
            objs.append(episode_metrics(power, env.prices, delivered, env.need)["objective"])
        scores[seed] = float(np.mean(objs))
    print("validation objective per seed:", {s: round(v, 3) for s, v in scores.items()})
    return min(scores, key=scores.get)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--split", default="test")
    ap.add_argument("--stride", type=int, default=1, help="use every n-th day (for quick tests)")
    args = ap.parse_args()

    sessions = load_sessions()
    models = {s: PPO.load(C.MODELS / f"ppo_seed{s}", device="cpu") for s in args.seeds}
    best = select_best_seed(models, sessions)
    shutil.copy(C.MODELS / f"ppo_seed{best}.zip", C.MODELS / "ppo_best.zip")
    print(f"best seed on validation: {best} -> models/ppo_best.zip")

    windows, dates = load_split(args.split)
    env = EVChargingEnv(windows, sessions)
    policies = dict(BASELINES)
    policies.update({f"PPO_s{s}": agent_policy(m) for s, m in models.items()})

    rows, profiles = [], []
    days = range(0, len(windows), args.stride)
    for n_done, k in enumerate(days, 1):
        seed = SCENARIO_SEED_OFFSET + k
        results = {name: run_policy(env, pol, k, seed) for name, pol in policies.items()}
        power_lp = solve_day(env.arr, env.dep, env.need, env.prices)
        results["LP oracle"] = (power_lp.sum(axis=0), power_lp.sum(axis=1) * C.DT_H)

        for name, (power, delivered) in results.items():
            m = episode_metrics(power, env.prices, delivered, env.need)
            rows.append({"date": dates[k], "method": name, **m})
            profiles.append(pd.DataFrame({
                "date": dates[k], "method": name, "step": np.arange(C.STEPS),
                "power_kw": power.round(2), "price_eur_mwh": env.prices[:C.STEPS].round(2),
            }))
        if n_done % 25 == 0:
            print(f"  {n_done}/{len(days)} days")

    C.RESULTS.mkdir(exist_ok=True)
    daily = pd.DataFrame(rows)
    daily.to_csv(C.RESULTS / "daily_metrics.csv", index=False)
    pd.concat(profiles).to_csv(C.RESULTS / "profiles.csv.gz", index=False)
    (C.RESULTS / "meta.json").write_text(json.dumps({
        "best_seed": best, "best_method": f"PPO_s{best}", "split": args.split, "n_days": len(days),
        "grid_limit_kw": C.GRID_LIMIT_KW, "start_hour": C.START_HOUR}, indent=2))

    summary = summarize(daily, f"PPO_s{best}")
    print(summary.to_string())


def summarize(daily: pd.DataFrame, best_method: str) -> pd.DataFrame:
    g = daily.groupby("method")
    summary = g.agg(cost_eur=("cost_eur", "mean"), peak_kw=("peak_kw", "mean"),
                    over_limit_steps=("over_limit_steps", "mean"),
                    on_time_pct=("on_time_pct", "mean"), objective=("objective", "mean"))
    summary.to_csv(C.RESULTS / "summary.csv")

    unc = summary.loc["Uncontrolled"]
    ora = summary.loc["LP oracle"]
    seeds = [m for m in summary.index if m.startswith("PPO_s")]
    print("\n=== headline numbers (test period, mean per day) ===")
    for m in [best_method] + [s for s in seeds if s != best_method]:
        s = summary.loc[m]
        x = 100 * (1 - s.cost_eur / unc.cost_eur)
        y = 100 * (1 - s.peak_kw / unc.peak_kw)
        q = 100 * (unc.objective - s.objective) / (unc.objective - ora.objective)
        tag = " (best seed)" if m == best_method else ""
        print(f"{m}{tag}: X cost -{x:.1f} %  | Y peak -{y:.1f} %  | Z on time {s.on_time_pct:.1f} %"
              f"  | Q {q:.1f} % of optimal objective saving")
    return summary


if __name__ == "__main__":
    main()