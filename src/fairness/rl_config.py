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

# P5b (docs/p5b_protocol.md): "v2_" configs add the liveness mask and the
# FCFS warm start; budget, network and PPO hyperparameters stay frozen.
V2_PREFIX = "v2_"
V2_LIVENESS_S = 600
V2_LAMBDAS = (0.25, 1.0, 4.0)

# P6 (docs/p6_protocol.md): "p6_age_" configs are the P5b v2 fairness config
# with the R10 age features, trained on the faulty-observation env
# (``src/envs/fault_env.py``, estimator view, fault level drawn per episode)
# and warm-started from the privileged FCFS teacher (``src/faults/teacher.py``).
P6_PREFIX = "p6_age_"


def model_dir(name: str):
    """Folder of a config's trained models."""
    from src.data.loader import REPO_ROOT
    return REPO_ROOT / "results" / ("p6" if name.startswith(P6_PREFIX) else "p5") / "rl" / name


def sweep_name(lam: float, tau_s: int, features: str = "fairness") -> str:
    tag = "" if features == "fairness" else "_basefeat"
    return f"fair_l{lam:g}_t{tau_s // 60}{tag}"


def rl_config(name: str) -> dict:
    """Parse a config name into {features, reward, lam, tau_s} (P5), plus
    {liveness_s, warmstart} (P5b ``v2_`` configs; off for P5 configs), plus
    ``faults: True`` for P6 ``p6_age_`` configs."""
    if name.startswith(P6_PREFIX):
        cfg = dict(rl_config(V2_PREFIX + "fair_" + name[len(P6_PREFIX):]))
        cfg.update(name=name, features="age", faults=True)
        return cfg
    if name.startswith(V2_PREFIX):
        if name == "v2_delay":
            cfg = {"name": name, "features": "base", "reward": "delay", "lam": 0.0,
                   "tau_s": PRIMARY_TAU_S}
        else:
            cfg = dict(rl_config(name[len(V2_PREFIX):]))
            cfg["name"] = name
        cfg.update(liveness_s=V2_LIVENESS_S, warmstart=True)
        return cfg
    cfg = _p5_config(name)
    cfg.update(liveness_s=None, warmstart=False)
    return cfg


def _p5_config(name: str) -> dict:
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
    if cfg["reward"] == "delay":
        out["reward"] = "delay"
    else:
        out["reward"] = f"FairnessReward(lam={cfg['lam']:g}, tau_s={cfg['tau_s']})"
        out["selection_metric"] = "mean validation objective J incl. D8 penalty (lower is better)"
    if cfg["warmstart"]:
        out["liveness_s"] = cfg["liveness_s"]
        out["warmstart"] = "behaviour cloning of FCFS entry_time on the train split (src/fairness/warmstart.py)"
    if cfg.get("faults"):
        out["warmstart"] = ("behaviour cloning of the privileged FCFS teacher on the faulty-observation env, "
                            "train split x E5 levels (src/faults/teacher.py)")
        out["fault_training"] = "estimator view; fault level uniform over the 8 E5 levels per episode"
    return out
