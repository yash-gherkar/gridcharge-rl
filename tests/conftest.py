import numpy as np
import pytest

from src import config as C
from src.data.make_sessions import synthetic_sessions
from src.env.ev_env import EVChargingEnv


@pytest.fixture(scope="session")
def windows():
    """Fake but realistic price windows: cheap night, expensive evening, plus noise."""
    rng = np.random.default_rng(0)
    h = (np.arange(C.WINDOW_LEN) * 0.25 + C.START_HOUR) % 24
    base = 90 + 40 * np.exp(-((h - 19.5) / 2) ** 2) - 30 * np.exp(-((h - 3) / 3) ** 2)
    return np.stack([base * rng.uniform(0.7, 1.4) + rng.normal(0, 5, C.WINDOW_LEN) for _ in range(20)])


@pytest.fixture(scope="session")
def sessions():
    return synthetic_sessions(500, seed=1)[["arrival_min", "stay_min", "energy_kwh"]].to_numpy(float)


@pytest.fixture
def env(windows, sessions):
    return EVChargingEnv(windows, sessions)