import numpy as np
import pytest
from fastapi.testclient import TestClient
from stable_baselines3 import PPO

from src import config as C


@pytest.fixture
def client(tmp_path, monkeypatch, env):
    """Use a tiny untrained model, so the test needs no training run."""
    model = PPO("MlpPolicy", env, n_steps=64, batch_size=64, device="cpu", seed=0)
    path = tmp_path / "tiny.zip"
    model.save(path)
    monkeypatch.setenv("MODEL_PATH", str(path))
    import importlib
    import api.main as main
    importlib.reload(main)
    return TestClient(main.app)


def payload(n_connected=3):
    ports = [{"connected": i < n_connected, "energy_needed_kwh": 12.0 if i < n_connected else 0.0,
              "hours_to_departure": 9.0 if i < n_connected else 0.0} for i in range(C.N_PORTS)]
    return {"ports": ports, "price_now_eur_mwh": 95.0,
            "price_ahead_eur_mwh": [90.0] * C.LOOKAHEAD_HOURS, "step_of_day": 24}


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_schedule(client):
    r = client.post("/schedule", json=payload())
    assert r.status_code == 200
    body = r.json()
    kw = np.array(body["charging_kw"])
    assert len(kw) == C.N_PORTS
    assert (kw[3:] == 0).all()                    # disconnected ports get nothing
    assert kw.max() <= C.MAX_KW and body["total_kw"] <= C.GRID_LIMIT_KW + 1e-6


def test_wrong_port_count_is_rejected(client):
    bad = payload(); bad["ports"] = bad["ports"][:5]
    assert client.post("/schedule", json=bad).status_code == 422