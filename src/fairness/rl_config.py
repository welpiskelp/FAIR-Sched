"""P5 RL configurations (R8, E3, E4). Architecture and budget are the frozen
P3 values (``src/baselines/ppo_config.PPO_CONFIG``), imported unchanged; a
config may only set the feature set and the reward.

* E3 sweep (validation only, training seed 0): lambda in ``SWEEP_LAMBDAS`` x
  tau in ``TAUS_S``, fairness features.
* E3 final: the lambda chosen per tau on validation (``results/p5/selected.json``),
  training seeds 0, 1, 2 (seed 0 is the sweep model).
* E4 ablations at the primary tau (20 min):
  - ``abl_no_penalty``: fairness features, lambda = 0 (mean d_i only);
  - ``abl_no_features``: base features, the chosen lambda at 20 min.
"""

from __future__ import annotations

from src.baselines.ppo_config import PPO_CONFIG

TAUS_S = (600, 1200, 1800)
PRIMARY_TAU_S = 1200
SWEEP_LAMBDAS = (0.25, 1.0, 4.0)
SEEDS = (0, 1, 2)


def sweep_name(lam: float, tau_s: int, features: str = "fairness") -> str:
    tag = "" if features == "fairness" else "_basefeat"
    return f"fair_l{lam:g}_t{tau_s // 60}{tag}"


def rl_config(name: str) -> dict:
    """Parse a config name into {features, reward, lam, tau_s}."""
    if name == "abl_no_penalty":
        return {"name": name, "features": "fairness", "reward": "fairness", "lam": 0.0,
                "tau_s": PRIMARY_TAU_S}
    if not name.startswith("fair_l"):
        raise ValueError(name)
    body = name[len("fair_l"):]
    features = "fairness"
    if body.endswith("_basefeat"):
        body, features = body[: -len("_basefeat")], "base"
    lam, tau_min = body.split("_t")
    return {"name": name, "features": features, "reward": "fairness", "lam": float(lam),
            "tau_s": int(tau_min) * 60}


def ppo_config_for(name: str) -> dict:
    """The frozen P3 config with only ``features`` and ``reward`` changed."""
    cfg = rl_config(name)
    out = dict(PPO_CONFIG)
    out["features"] = cfg["features"]
    out["reward"] = f"FairnessReward(lam={cfg['lam']:g}, tau_s={cfg['tau_s']})"
    out["selection_metric"] = "mean validation objective J incl. D8 penalty (lower is better)"
    return out
