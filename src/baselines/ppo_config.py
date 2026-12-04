"""Frozen MaskablePPO budget and architecture (plan P3). P5 reuses these
values unchanged for fairness-aware RL (R8: same architecture and budget).

Changing anything here after P3 needs a dated Deviations entry.
"""

PPO_CONFIG = {
    "algorithm": "MaskablePPO (sb3-contrib)",
    "policy": "MlpPolicy",
    "net_arch": [256, 256],          # shared actor/critic sizes (SB3 default activation, tanh)
    "total_timesteps": 1_000_000,    # per training seed
    "n_envs": 4,                     # parallel envs (SubprocVecEnv), scenarios drawn from the train split
    "n_steps": 1024,                 # per env per rollout -> 4096 transitions per update
    "batch_size": 256,
    "n_epochs": 10,
    "learning_rate": 3e-4,
    "gamma": 0.995,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.01,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
    "seeds": [0, 1, 2],
    "eval_every_timesteps": 200_000, # model selection on the validation split only
    "eval_split": "val",
    "selection_metric": "mean total delay per scenario incl. D8 penalty (lower is better)",
    "features": "base",              # delay-only PPO; P5 fairness-aware RL uses 'fairness'
    "reward": "delay",               # DelayReward(scale_s=3600, penalty_s=D8_PENALTY_S)
    "torch_threads_per_process": 1,
}
