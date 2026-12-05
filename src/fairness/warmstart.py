"""P5b: FCFS warm start (behaviour cloning) for MaskablePPO.

``collect_demos`` runs the base policy (FCFS, ``entry_time``) through the
Gymnasium env on **train** scenarios and records, at every env step, the
observation, the action mask and FCFS's action, plus the live quantities
from which any config's reward can be rebuilt (total live delay, mean live
``d_i``, mean live ``S_i`` at each tau). Observations are kept for every
``every``-th step (float16 to save memory); the reward series is kept for
every step so discounted returns are exact.

``pretrain`` then fits the policy network (cross-entropy on FCFS's action,
over the masked distribution) and the value network (MSE on the discounted
return of that config's reward along the FCFS trajectory). The PPO budget is
unchanged: these are demonstrations, not PPO environment steps, and every
P5b config (fairness-aware and delay-only) gets the same warm start.
"""

from __future__ import annotations

import numpy as np

DEMO_EVERY = 4
BC_EPOCHS = 4
BC_BATCH = 256
BC_LR = 1e-3


class _Recorder:
    """Reward hook that only records the live quantities (returns 0)."""

    name = "recorder"

    def __init__(self, taus):
        from .rl import FairnessReward
        self.taus = taus
        self.parts = {t: FairnessReward(1.0, t, 1.0, 1.0) for t in taus}

    def _row(self, env):
        row = {"total": float(env.tracker.total(env.sim))}
        for t, fr in self.parts.items():
            md, ms = fr.components(env)
            row["md"] = md
            row[f"ms_{t}"] = ms
        return row

    def reset(self, env):
        for fr in self.parts.values():
            fr.reset(env)
        self.rows = [self._row(env)]

    def __call__(self, env):
        self.rows.append(self._row(env))
        return 0.0


def collect_demos(net: dict, scenarios: list[dict], features: str, taus=(600, 1200, 1800),
                  every: int = DEMO_EVERY, liveness_s: int | None = None) -> dict:
    from src.baselines.heuristics import FCFS
    from src.envs import RailDispatchEnv
    obs, masks, acts, ep, step_idx = [], [], [], [], []
    series = []
    for k, s in enumerate(scenarios):
        rec = _Recorder(taus)
        env = RailDispatchEnv(net, [s], features=features, reward_fn=rec, liveness_s=liveness_s)
        o, _ = env.reset(options={"scenario": s})
        pol = FCFS("entry_time")
        pol.reset(env.sim)
        done, j = False, 0
        while not done:
            a = pol.decide(env.sim)
            a = env.n if a is None else a
            if j % every == 0:
                obs.append(o.astype(np.float16))
                masks.append(env.action_masks())
                acts.append(a)
                ep.append(k)
                step_idx.append(j)
            o, _, term, trunc, _ = env.step(a)
            done = term or trunc
            j += 1
        r = rec.rows
        completed = env.sim.status == "completed"
        series.append({"total": np.array([x["total"] for x in r]), "md": np.array([x["md"] for x in r]),
                       **{f"ms_{t}": np.array([x[f"ms_{t}"] for x in r]) for t in taus},
                       "completed": completed})
    out = {"obs": np.stack(obs), "masks": np.stack(masks), "acts": np.array(acts, np.int64),
           "ep": np.array(ep, np.int64), "step": np.array(step_idx, np.int64), "taus": np.array(taus)}
    for k, sr in enumerate(series):
        for key, v in sr.items():
            out[f"s{k}_{key}"] = np.asarray(v)
    out["n_episodes"] = np.array(len(series))
    return out


def step_rewards(demo: dict, k: int, cfg: dict, refs: dict | None) -> np.ndarray:
    """Per-step rewards of episode k under a config's reward (same formula as
    ``DelayReward`` / ``FairnessReward``). The D8 term of an episode that did
    not complete is added at its last step when the demonstrations recorded
    it (P6, ``s{k}_pen_*``); older demonstrations (P5b) must have completed."""
    done = bool(demo[f"s{k}_completed"])
    has_pen = f"s{k}_pen_d" in demo
    if not done and not has_pen:
        raise ValueError("demonstration run did not complete")
    if cfg["reward"] == "delay":
        r = -np.diff(demo[f"s{k}_total"]) / 3600.0
        if not done:
            r[-1] -= float(demo[f"s{k}_pen_total"]) / 3600.0
        return r
    tau = cfg["tau_s"]
    J = demo[f"s{k}_md"] / refs["d_ref"] + cfg["lam"] * demo[f"s{k}_ms_{tau}"] / refs["s_ref"][tau]
    r = -100.0 * np.diff(J)
    if not done:
        r[-1] -= 100.0 * float(demo[f"s{k}_pen_d"]) / refs["d_ref"]
    return r


def returns(demo: dict, cfg: dict, refs: dict | None, gamma: float) -> np.ndarray:
    """Discounted return at every kept demonstration step."""
    out = np.zeros(len(demo["acts"]), np.float32)
    for k in range(int(demo["n_episodes"])):
        r = step_rewards(demo, k, cfg, refs)
        G = np.zeros(len(r) + 1)
        for t in range(len(r) - 1, -1, -1):
            G[t] = r[t] + gamma * G[t + 1]
        sel = demo["ep"] == k
        out[sel] = G[demo["step"][sel]]
    return out


def pretrain(model, demo: dict, G: np.ndarray, seed: int, epochs: int = BC_EPOCHS,
             batch: int = BC_BATCH, lr: float = BC_LR) -> list[dict]:
    """Behaviour cloning of the actor and regression of the critic, in place."""
    import torch as th
    pol = model.policy
    rng = np.random.default_rng(seed)
    opt = th.optim.Adam(pol.parameters(), lr=lr)
    n = len(demo["acts"])
    log = []
    pol.set_training_mode(True)
    for e in range(epochs):
        idx = rng.permutation(n)
        tot, ce_sum, v_sum, acc = 0, 0.0, 0.0, 0
        for b in range(0, n, batch):
            j = idx[b:b + batch]
            obs = th.as_tensor(demo["obs"][j].astype(np.float32))
            m = demo["masks"][j]
            a = th.as_tensor(demo["acts"][j])
            g = th.as_tensor(G[j])
            dist = pol.get_distribution(obs, action_masks=m)
            ce = -dist.log_prob(a).mean()
            v = pol.predict_values(obs).flatten()
            vl = th.nn.functional.mse_loss(v, g)
            loss = ce + 0.5 * vl
            opt.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(pol.parameters(), 0.5)
            opt.step()
            with th.no_grad():
                acc += int((dist.distribution.probs.argmax(dim=1) == a).sum())
            tot += len(j)
            ce_sum += float(ce) * len(j)
            v_sum += float(vl) * len(j)
        log.append({"epoch": e + 1, "ce": ce_sum / tot, "value_mse": v_sum / tot, "accuracy": acc / tot})
    pol.set_training_mode(False)
    return log


__all__ = ["collect_demos", "pretrain", "returns", "step_rewards"]
