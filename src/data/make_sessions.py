"""Create data/processed/sessions.csv  (columns: arrival_min, stay_min, energy_kwh).

arrival_min = minutes after local midnight, stay_min = parking time, energy_kwh = energy charged.

Two sources:
  python -m src.data.make_sessions --source synthetic
      Synthetic home/depot profile (arrive in the evening, leave in the morning).
      Fine for development. On your CV call it "synthetic charging profiles".
  python -m src.data.make_sessions --source acn --file path/to/acn_data.json
      Real sessions from Caltech ACN-Data (JSON with "_items", or the same columns as CSV).
      ACN is workplace charging: set START_HOUR = 4 in src/config.py when you use it.
"""
import argparse
import json

import numpy as np
import pandas as pd

from src.config import DATA_PROC


def synthetic_sessions(n: int = 5000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    arrival_h = rng.normal(18.5, 2.0, n) % 24
    stay_h = np.clip(rng.normal(13.0, 2.5, n), 2.0, 22.0)
    energy = np.clip(rng.lognormal(np.log(10.0), 0.5, n), 2.0, 40.0)
    return pd.DataFrame({
        "arrival_min": (arrival_h * 60).round().astype(int),
        "stay_min": (stay_h * 60).round().astype(int),
        "energy_kwh": energy.round(2),
    })


def acn_sessions(path: str) -> pd.DataFrame:
    if path.endswith(".json"):
        with open(path) as f:
            df = pd.DataFrame(json.load(f)["_items"])
    else:
        df = pd.read_csv(path)
    tz = df["timezone"].iloc[0] if "timezone" in df.columns else "America/Los_Angeles"
    conn = pd.to_datetime(df["connectionTime"], utc=True).dt.tz_convert(tz)
    disc = pd.to_datetime(df["disconnectTime"], utc=True).dt.tz_convert(tz)
    out = pd.DataFrame({
        "arrival_min": conn.dt.hour * 60 + conn.dt.minute,
        "stay_min": ((disc - conn).dt.total_seconds() // 60).astype(int),
        "energy_kwh": df["kWhDelivered"].astype(float),
    })
    out = out[(out.stay_min >= 30) & (out.energy_kwh >= 1.0) & (out.energy_kwh <= 60.0)]
    out["stay_min"] = out["stay_min"].clip(upper=23 * 60)
    return out.reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "acn"], default="synthetic")
    ap.add_argument("--file", help="ACN-Data file (json or csv)")
    args = ap.parse_args()

    df = synthetic_sessions() if args.source == "synthetic" else acn_sessions(args.file)
    DATA_PROC.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PROC / "sessions.csv", index=False)
    print(f"saved {len(df)} sessions from source '{args.source}'")
    print(df.describe().round(1))


if __name__ == "__main__":
    main()