"""Train PPO agents (one per seed).

Usage:  python -m src.train --seeds 0 1 2 --timesteps 1500000 --n-envs 8
Output: models/ppo_seed{N}.zip, logs/seed{N}/*.monitor.csv, runs/ (TensorBoard)
"""
import argparse

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from src import config as C
from src.data.loaders import load_sessions, load_split
from src.env.ev_env import EVChargingEnv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--timesteps", type=int, default=1_500_000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--price-noise", type=float, default=0.05,
                    help="random price noise during training so the agent cannot memorise days")
    ap.add_argument("--reward-scale", type=float, default=0.1)
    args = ap.parse_args()

    windows, _ = load_split("train")
    sessions = load_sessions()
    print(f"training on {len(windows)} price days, {len(sessions)} sessions")
    C.MODELS.mkdir(exist_ok=True)

    for seed in args.seeds:
        vec_cls = SubprocVecEnv if args.n_envs > 1 else DummyVecEnv
        env = make_vec_env(
            EVChargingEnv, n_envs=args.n_envs, seed=seed, vec_env_cls=vec_cls,
            env_kwargs=dict(windows=windows, sessions=sessions,
                            price_noise=args.price_noise, reward_scale=args.reward_scale),
            monitor_dir=str(C.LOGS / f"seed{seed}"),
        )
        model = PPO(
            "MlpPolicy", env, seed=seed, device="cpu", verbose=1,
            n_steps=384,                 # 4 episodes per environment per update
            batch_size=512, n_epochs=10,
            gamma=0.995, gae_lambda=0.95, learning_rate=3e-4, ent_coef=0.0,
            policy_kwargs=dict(net_arch=[128, 128]),
            tensorboard_log=str(C.ROOT / "runs"),
        )
        model.learn(total_timesteps=args.timesteps, tb_log_name=f"ppo_seed{seed}")
        model.save(C.MODELS / f"ppo_seed{seed}")
        env.close()
        print(f"saved models/ppo_seed{seed}.zip")


if __name__ == "__main__":      # required on Windows for SubprocVecEnv
    main()