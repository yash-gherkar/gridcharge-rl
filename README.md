# ⚡ GridCharge RL

Cost-optimised charging of an electric-vehicle fleet with reinforcement learning (PPO), trained on real German day-ahead electricity prices.

**Live dashboard:** _link follows after deployment_

## Problem

Most EVs start charging the moment they are plugged in, which is usually in the evening, when electricity is most expensive and the grid is most loaded. A charging station with 10 ports and a 30 kW grid connection can save money by shifting charging into cheap hours, as long as every car is full when it leaves.

## Results

Test year 2024 (364 days the agent never saw during training), mean per day:

| Method | Energy cost (EUR) | Peak (kW) | 15-min steps above grid limit | Cost incl. penalties (EUR) |
|---|---|---|---|---|
| LP oracle (perfect foresight) | 5.08 | 29.5 | 0.00 | 5.08 |
| **PPO agent (seed 0)** | **6.25** | **24.1** | **0.35** | **6.34** |
| PPO agent (seed 2) | 6.33 | 23.0 | 0.28 | 6.39 |
| PPO agent (seed 1) | 6.79 | 21.1 | 0.10 | 6.81 |
| Least laxity first | 9.00 | 28.3 | 0.00 | 9.00 |
| Uncontrolled | 9.00 | 35.4 | 2.59 | 9.88 |
| Cheapest slots | 5.05 | 65.7 | 3.80 | 9.96 |

Compared with uncontrolled charging, the PPO agent (seed 0, selected on the validation period):

- **cuts charging cost by 30.6 %**
- **cuts peak load by 32.0 %**
- **reaches 73.9 % of the maximum possible saving** (uncontrolled → LP optimum, on cost including penalties)
- charges **100 %** of cars on time, guaranteed by the safety layer

Over all three training seeds: cost −28.3 ± 3.3 %, peak −35.8 ± 4.3 %, share of optimum 70.2 ± 5.5 %.

"Cheapest slots" has the lowest energy cost but ignores the grid limit and more than doubles the peak, so it is the worst method once the grid penalty counts.

![Example day](results/example_day.png)

![Cost comparison](results/cost_comparison.png)

## How it works

**Environment** (`src/env/ev_env.py`, custom Gymnasium environment)
- One episode = 24 hours from 12:00, in 96 steps of 15 minutes, so overnight charging stays in one episode
- 10 ports at up to 11 kW each, grid limit 30 kW
- Action: charging power per port
- Observation (46 values): per port connected / energy still needed / hours to departure, current price, mean price of each of the next 12 hours, time of day
- Reward: −(energy cost + 0.05 EUR per kW above the grid limit + 2 EUR per kWh missing at departure)

**Safety layer:** a car with no spare time left is always charged at the minimum power it needs to finish. The agent therefore only decides *when* to charge, and cannot leave a car empty. The same rule runs in the environment and in the API.

**Benchmarks** (`src/baselines/`)
- *Uncontrolled*: full power as soon as the car is plugged in
- *Cheapest slots*: each car charges in its cheapest slots before departure
- *Least laxity first*: cars with the least spare time first, within the grid limit
- *LP oracle*: linear program (SciPy/HiGHS) with perfect knowledge of all prices and cars, the theoretical optimum

**Training:** PPO (Stable-Baselines3), 3 seeds × 1.5M steps, CPU only.

**Data split by date:** training 01/2022–10/2023, validation 11–12/2023 (used only to pick the best seed), test 2024. All methods are evaluated on the same days with the same cars and the same metric function.

![Learning curve](results/learning_curve.png)

## Project structure

```
src/
  config.py            all settings
  data/                price download, session generation, loaders
  env/ev_env.py        Gymnasium environment and safety layer
  baselines/           rule-based strategies and LP oracle
  metrics.py           one metric function for every method
  train.py             PPO training
  evaluate.py          comparison on the test year
  plots.py             README figures
api/main.py            FastAPI endpoint
dashboard/app.py       Streamlit dashboard
tests/                 unit tests (pytest)
```

## Run it

```bash
python3 -m pip install -r requirements.txt
python3 -m pytest -q
python3 -m src.data.fetch_prices --start-year 2022 --end-year 2024
python3 -m src.data.make_sessions --source synthetic
python3 -m src.train --seeds 0 1 2 --n-envs 7
python3 -m src.evaluate --seeds 0 1 2
python3 -m src.plots
python3 -m streamlit run dashboard/app.py
python3 -m uvicorn api.main:app --reload     # docs at http://127.0.0.1:8000/docs
```

## API example

`POST /schedule` at 20:00 with three cars plugged in and prices falling overnight:

- car on port 2 leaves in 1 hour and needs 9.7 kWh → **5.8 kW** (the minimum to finish, from the safety layer)
- cars on ports 1 and 3 stay until morning → **0 kW**, the agent waits for cheaper hours

```json
{"charging_kw": [0, 5.8, 0, 0, 0, 0, 0, 0, 0, 0], "total_kw": 5.8, "grid_limit_kw": 30}
```

## Limitations

- Charging sessions are **synthetic** (evening arrival, morning departure), not measured data
- Prices for the next 12 hours are assumed known; day-ahead prices are published in advance, but intraday changes are not modelled
- The agent occasionally exceeds the grid limit (on average 0.35 fifteen-minute steps per day); the API scales its output down to the limit
- One station, no battery degradation, no vehicle-to-grid

## Data

Day-ahead prices: Bundesnetzagentur | SMARD.de via [Energy-Charts](https://energy-charts.info), licence CC BY 4.0.
