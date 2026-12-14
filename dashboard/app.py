"""Streamlit dashboard. Reads the files written by `python -m src.evaluate` (no model needed).

Run:  python3 -m streamlit run dashboard/app.py
"""
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

RESULTS = Path(__file__).resolve().parent.parent / "results"

st.set_page_config(page_title="GridCharge RL", page_icon="⚡", layout="wide")


@st.cache_data
def load():
    daily = pd.read_csv(RESULTS / "daily_metrics.csv")
    profiles = pd.read_csv(RESULTS / "profiles.csv.gz")
    meta = json.loads((RESULTS / "meta.json").read_text())
    return daily, profiles, meta


daily, profiles, meta = load()
best = meta["best_method"]
LABELS = {best: "PPO agent (best seed)", "LP oracle": "LP oracle (perfect foresight)"}
label = lambda m: LABELS.get(m, m)

st.title("⚡ GridCharge RL")
st.caption("Cost-optimised charging of an EV fleet with reinforcement learning (PPO), "
           "trained on German day-ahead prices. Price data: Bundesnetzagentur | SMARD.de via "
           "Energy-Charts, CC BY 4.0.")

# ---- headline numbers over the whole test period -----------------------------
mean = daily.groupby("method").mean(numeric_only=True)
unc, ora, ppo = mean.loc["Uncontrolled"], mean.loc["LP oracle"], mean.loc[best]
x = 100 * (1 - ppo.cost_eur / unc.cost_eur)
y = 100 * (1 - ppo.peak_kw / unc.peak_kw)
q = 100 * (unc.objective - ppo.objective) / (unc.objective - ora.objective)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Charging cost vs. uncontrolled", f"-{x:.1f} %")
c2.metric("Peak load vs. uncontrolled", f"{-y:+.1f} %")
c3.metric("Cars fully charged", f"{ppo.on_time_pct:.1f} %")
c4.metric("Share of optimal saving", f"{q:.0f} %",
          help="(cost + penalties of uncontrolled - agent) / (uncontrolled - LP oracle)")
st.caption(f"Test period: {meta['n_days']} days. Grid limit: {meta['grid_limit_kw']:.0f} kW.")

# ---- one day -----------------------------------------------------------------
st.sidebar.header("Settings")
dates = sorted(daily["date"].unique())
day = st.sidebar.selectbox("Day (episode starts 12:00)", dates, index=len(dates) // 2)
methods_all = [m for m in daily["method"].unique() if not m.startswith("PPO_s") or m == best]
chosen = st.sidebar.multiselect("Methods", methods_all, default=methods_all, format_func=label)

d = profiles[(profiles["date"] == day) & (profiles["method"].isin(chosen))]
price = profiles[(profiles["date"] == day)].drop_duplicates("step").sort_values("step")
start = pd.Timestamp(day) + pd.Timedelta(hours=meta["start_hour"])
time_axis = lambda steps: start + pd.to_timedelta(steps * 15, unit="min")

fig = make_subplots(specs=[[{"secondary_y": True}]])
for m in chosen:
    s = d[d["method"] == m].sort_values("step")
    fig.add_trace(go.Scatter(x=time_axis(s["step"]), y=s["power_kw"], name=label(m),
                             line_shape="hv"), secondary_y=False)
fig.add_trace(go.Scatter(x=time_axis(price["step"]), y=price["price_eur_mwh"], name="Day-ahead price",
                         line=dict(color="gray", dash="dot")), secondary_y=True)
fig.add_hline(y=meta["grid_limit_kw"], line_dash="dash", line_color="red",
              annotation_text="grid limit", secondary_y=False)
fig.update_yaxes(title_text="Station power (kW)", secondary_y=False)
fig.update_yaxes(title_text="Price (EUR/MWh)", secondary_y=True)
fig.update_layout(height=480, legend=dict(orientation="h", y=-0.2), margin=dict(t=20))
st.subheader(f"Charging schedule, {day}")
st.plotly_chart(fig, width="stretch")

day_tbl = daily[(daily["date"] == day) & (daily["method"].isin(chosen))].set_index("method")
day_tbl = day_tbl[["cost_eur", "peak_kw", "on_time_pct", "objective"]].round(2)
day_tbl.index = [label(m) for m in day_tbl.index]
day_tbl.columns = ["Cost (EUR)", "Peak (kW)", "Fully charged (%)", "Cost incl. penalties (EUR)"]
st.dataframe(day_tbl, width="stretch")

# ---- whole period ------------------------------------------------------------
st.subheader("Whole test period (mean per day)")
summary = mean[["cost_eur", "peak_kw", "over_limit_steps", "on_time_pct", "objective"]].round(2)
summary.index = [label(m) for m in summary.index]
summary.columns = ["Cost (EUR)", "Peak (kW)", "Steps above limit", "Fully charged (%)",
                   "Cost incl. penalties (EUR)"]
st.dataframe(summary.sort_values("Cost incl. penalties (EUR)"), width="stretch")

seeds = daily[daily["method"].str.startswith("PPO_s")].groupby("method")["objective"].mean()
if len(seeds) > 1:
    st.caption(f"PPO over {len(seeds)} training seeds, cost incl. penalties: "
               f"{seeds.mean():.2f} ± {seeds.std():.2f} EUR/day")