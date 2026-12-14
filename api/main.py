"""REST API: send the current station state, get the charging power per port.

Run:  python3 -m uvicorn api.main:app --reload      then open http://localhost:8000/docs
"""
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from stable_baselines3 import PPO

from src import config as C
from src.env.ev_env import build_observation, must_charge_kw   # the SAME functions the training env uses

MODEL_PATH = Path(os.getenv("MODEL_PATH", C.MODELS / "ppo_best.zip"))

app = FastAPI(title="GridCharge RL", version="1.0",
              description="Cost-optimised EV charging with a PPO agent trained on German day-ahead prices.")


@lru_cache(maxsize=1)
def get_model() -> PPO:
    return PPO.load(MODEL_PATH, device="cpu")


class Port(BaseModel):
    connected: bool
    energy_needed_kwh: float = Field(0.0, ge=0, description="energy the car still needs")
    hours_to_departure: float = Field(0.0, ge=0)


class State(BaseModel):
    ports: list[Port] = Field(..., description=f"exactly {C.N_PORTS} ports")
    price_now_eur_mwh: float
    price_ahead_eur_mwh: list[float] = Field(
        ..., description=f"mean price of each of the next {C.LOOKAHEAD_HOURS} hours")
    step_of_day: int = Field(..., ge=0, lt=C.STEPS,
                             description=f"15-minute step since {C.START_HOUR}:00 local time (0-95)")


class Schedule(BaseModel):
    charging_kw: list[float]
    total_kw: float
    grid_limit_kw: float


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_PATH.name}


@app.post("/schedule", response_model=Schedule)
def schedule(state: State):
    if len(state.ports) != C.N_PORTS:
        raise HTTPException(422, f"expected {C.N_PORTS} ports, got {len(state.ports)}")
    if len(state.price_ahead_eur_mwh) != C.LOOKAHEAD_HOURS:
        raise HTTPException(422, f"expected {C.LOOKAHEAD_HOURS} look-ahead prices")

    connected = np.array([p.connected for p in state.ports], dtype=float)
    needed = np.array([p.energy_needed_kwh for p in state.ports])
    hours = np.array([p.hours_to_departure for p in state.ports])
    obs = build_observation(connected, needed, hours, state.price_now_eur_mwh,
                            state.price_ahead_eur_mwh, state.step_of_day)

    action, _ = get_model().predict(obs, deterministic=True)
    kw = (action + 1.0) / 2.0 * C.MAX_KW
    # safety layer (same rule as in training): cars with no slack left must charge
    steps_left = np.round(hours / C.DT_H)
    kw = np.maximum(kw, must_charge_kw(needed, steps_left))
    # only connected cars, never more than needed, never above the grid limit
    kw = np.minimum(kw * connected, needed / C.DT_H)
    if kw.sum() > C.GRID_LIMIT_KW:
        kw *= C.GRID_LIMIT_KW / kw.sum()
    return Schedule(charging_kw=kw.round(2).tolist(), total_kw=round(float(kw.sum()), 2),
                    grid_limit_kw=C.GRID_LIMIT_KW)