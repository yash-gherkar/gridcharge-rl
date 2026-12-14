"""Make the README figures.   Usage: python -m src.plots
Output: results/learning_curve.png, results/cost_comparison.png, results/example_day.png
"""
import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as C


def learning_curve():
    fig, ax = plt.subplots(figsize=(7, 4))
    for seed_dir in sorted(glob.glob(str(C.LOGS / "seed*"))):
        frames = [pd.read_csv(f, skiprows=1) for f in glob.glob(f"{seed_dir}/*.monitor.csv")]
        if not frames:
            continue
        df = pd.concat(frames).sort_values("t").reset_index(drop=True)
        steps = df["l"].cumsum()
        ax.plot(steps, df["r"].rolling(200, min_periods=20).mean(), label=seed_dir.split("/")[-1])
    ax.set_xlabel("training steps"); ax.set_ylabel("episode reward (scaled)")
    ax.set_title("PPO learning curve (mean of last 200 episodes)"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(C.RESULTS / "learning_curve.png", dpi=150); plt.close(fig)


def cost_comparison():
    s = pd.read_csv(C.RESULTS / "summary.csv", index_col=0).sort_values("objective")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(s.index, s["cost_eur"], label="energy cost")
    ax.bar(s.index, s["objective"] - s["cost_eur"], bottom=s["cost_eur"], label="penalties", color="tab:red")
    ax.set_ylabel("EUR per day"); ax.set_title("Cost and penalties, test period (mean per day)")
    ax.legend(); plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout(); fig.savefig(C.RESULTS / "cost_comparison.png", dpi=150); plt.close(fig)


def example_day(day=None):
    meta = json.loads((C.RESULTS / "meta.json").read_text())
    prof = pd.read_csv(C.RESULTS / "profiles.csv.gz")
    day = day or sorted(prof["date"].unique())[len(prof["date"].unique()) // 2]
    d = prof[prof["date"] == day]
    hours = (C.START_HOUR + d["step"].unique() * 0.25)
    fig, ax = plt.subplots(figsize=(9, 4.5)); ax2 = ax.twinx()
    for m in ["Uncontrolled", "Least laxity first", meta["best_method"], "LP oracle"]:
        s = d[d["method"] == m].sort_values("step")
        ax.step(hours, s["power_kw"], where="post", label=m)
    p = d[d["method"] == "Uncontrolled"].sort_values("step")
    ax2.plot(hours, p["price_eur_mwh"], "k:", label="price"); ax2.set_ylabel("EUR/MWh")
    ax.axhline(C.GRID_LIMIT_KW, color="red", ls="--", lw=1)
    ticks = np.arange(C.START_HOUR, C.START_HOUR + 25, 3)
    ax.set_xticks(ticks); ax.set_xticklabels([f"{int(t % 24):02d}:00" for t in ticks])
    ax.set_xlabel(f"time of day (episode starts {day}, {C.START_HOUR}:00)")
    ax.set_ylabel("station power (kW)"); ax.legend(loc="upper left"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(C.RESULTS / "example_day.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    learning_curve(); cost_comparison(); example_day()
    print("saved plots in results/")