"""Turn the processed CSV files into arrays the environment can use."""
import numpy as np
import pandas as pd

from src import config as C

LOCAL_TZ = "Europe/Berlin"


def load_prices() -> pd.Series:
    s = pd.read_csv(C.DATA_PROC / "prices.csv", index_col=0, parse_dates=True)["price_eur_mwh"]
    s.index = pd.DatetimeIndex(s.index).tz_convert("UTC")
    return s


def make_windows(prices: pd.Series, start_date: str, end_date: str):
    """One price window per day: 144 values (96 episode steps + 48 look-ahead steps),
    starting at START_HOUR local time. Days with gaps are skipped."""
    local_index = prices.index.tz_convert(LOCAL_TZ)
    values = prices.to_numpy()
    stamps = prices.index.tz_convert("UTC").tz_localize(None).to_numpy()   # datetime64, any unit
    span = np.timedelta64(15 * (C.WINDOW_LEN - 1), "m")
    start, end = pd.Timestamp(start_date).date(), pd.Timestamp(end_date).date()

    is_start = (local_index.hour == C.START_HOUR) & (local_index.minute == 0)
    windows, dates = [], []
    for i in np.flatnonzero(is_start):
        day = local_index[i].date()
        if day < start or day > end or i + C.WINDOW_LEN > len(values):
            continue
        if stamps[i + C.WINDOW_LEN - 1] - stamps[i] != span:
            continue                       # gap or duplicate inside the window
        w = values[i:i + C.WINDOW_LEN]
        if np.isnan(w).any():
            continue
        windows.append(w)
        dates.append(str(day))
    if not windows:
        raise RuntimeError(f"no complete price windows between {start_date} and {end_date}")
    return np.asarray(windows, dtype=np.float32), dates


def load_split(name: str):
    start, end = C.SPLITS[name]
    return make_windows(load_prices(), start, end)


def load_sessions() -> np.ndarray:
    df = pd.read_csv(C.DATA_PROC / "sessions.csv")
    return df[["arrival_min", "stay_min", "energy_kwh"]].to_numpy(dtype=np.float64)