"""Central settings. Change values here, nowhere else."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
LOGS = ROOT / "logs"

# ---- time grid -------------------------------------------------------------
DT_H = 0.25            # one step = 15 minutes
STEPS = 96             # one episode = 24 hours
START_HOUR = 12        # an episode runs from 12:00 to 12:00 (local time), so
                       # overnight charging stays inside one episode.
                       # Workplace data (ACN-Data): set this to 4.
LOOKAHEAD_HOURS = 12   # agent sees the next 12 hourly mean prices
LOOKAHEAD_STEPS = LOOKAHEAD_HOURS * 4
WINDOW_LEN = STEPS + LOOKAHEAD_STEPS   # price values stored per episode (144)

# ---- charging station ------------------------------------------------------
N_PORTS = 10
MAX_KW = 11.0
GRID_LIMIT_KW = 30.0   # transformer limit: all 10 ports at full power would be 110 kW

# ---- reward ----------------------------------------------------------------
LAM_PEAK = 0.05        # EUR per kW above the grid limit, per step
LAM_MISS = 2.0         # EUR per kWh missing at departure (above any price)
ON_TIME_THRESHOLD = 0.98   # a car counts as "fully charged" at >= 98 % of its energy

# ---- observation scaling (keeps inputs roughly in [-1, 1]) ------------------
PRICE_SCALE = 100.0    # EUR/MWh
ENERGY_SCALE = 40.0    # kWh
TIME_SCALE = 24.0      # hours

# ---- data splits (by date of the episode start) ----------------------------
SPLITS = {
    "train": ("2022-01-01", "2023-10-31"),
    "val":   ("2023-11-01", "2023-12-31"),
    "test":  ("2024-01-01", "2024-12-31"),
}