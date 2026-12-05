"""P5: train fairness-aware MaskablePPO (R8) for one config and seed.

Identical to ``experiments/p3_train_ppo.py`` (same frozen budget and
architecture, same train-split episodes, same 200k-step validation schedule)
except for the feature set and the reward (``src/fairness/rl_config.py``).
The checkpoint kept is the one with the lowest mean **validation objective J**
(the config's own objective, D8 penalty included). Validation is used for
nothing else here; test scenarios are never loaded.

Outputs in ``results/p5/rl/<config>/seed<k>/``: ``monitor.*.csv``,
``eval.csv`` (validation curve, with mean d, starvation rate at the config's
tau and total delay per checkpoint), ``best_model.zip``, ``final_model.zip``
(untracked), ``run_metadata.json``.

P5b ``v2_`` configs (docs/p5b_protocol.md) add the liveness mask (training
envs and evaluation alike) and the FCFS warm start: before PPO, the policy and
value networks are fitted to FCFS demonstrations on the train split
(``results/p5/rl/demos_<features>.npz``, built by ``experiments.p5b_demos``),
and the warm-started model is evaluated on validation as the timestep-0
checkpoint. A delay-reward config is selected by mean total delay (as in P3).

P6 ``p6_age_`` configs (docs/p6_protocol.md) train on the faulty-observation
env (``src/envs/fault_env.py``: estimator view, fault level drawn per episode
from the 8 E5 levels) with the age features, warm-started from
``results/p6/rl/demos_age.npz`` (``experiments.p6_demos``). Their validation
runs go through the fault wrapper: validation scenario k runs at E5 level
``VAL_LEVELS[k % 8]`` with the fixed channel seed of that (scenario, level).
Outputs go to ``results/p6/rl/<config>/seed<k>/``.

Run:  python -m experiments.p5_train_rl <config> <seed>
"""

from __future__ import annotations

import sys
import time

import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from experiments.p3_train_ppo import load_split
from src.data.loader import DATA_ROOT, REPO_ROOT
from src.data.network import build_network
from src.data.scenarios import apply_scenario
from src.envs import EnvDispatcher, RailDispatchEnv
from src.envs.rail_env import D8_PENALTY_S
from src.fairness.metrics import train_metrics
from src.fairness.rl import load_refs, make_reward, run_components
from src.envs.fault_env import FaultyDispatchEnv
from src.fairness.rl_config import model_dir, ppo_config_for, rl_config
from src.faults import E5_LEVELS, FaultSession, fault_seed
from src.sim import STUDY_SIM_CONFIG, SimInstance, Simulator
from src.utils.runlog import run_metadata, write_csv, write_json

OUT = REPO_ROOT / "results" / "p5" / "rl"
REFS = REPO_ROOT / "results" / "p5" / "reward_refs.json"
VAL_LEVELS = tuple(E5_LEVELS)            # P6: validation scenario k runs at VAL_LEVELS[k % 8]


def make_env(net, scenarios, seed, monitor_path, cfg, refs, threads):
    def f():
        torch.set_num_threads(threads)
        cls = FaultyDispatchEnv if cfg.get("faults") else RailDispatchEnv
        return Monitor(cls(net, scenarios, features=cfg["features"],
                           reward_fn=make_reward(cfg, refs), seed=seed,
                           liveness_s=cfg["liveness_s"]),
                       str(monitor_path))
    return f


def evaluate(model, net, scenarios, cfg, refs) -> dict:
    """Deterministic run on each scenario: mean J and its parts (frozen metrics)."""
    env = RailDispatchEnv(net, scenarios, features=cfg["features"], liveness_s=cfg["liveness_s"])
    tau, lam = cfg["tau_s"], cfg["lam"]
    d_ref, s_ref = refs["d_ref"], refs["s_ref"][tau]
    Js, mds, starved, totals, done = [], [], [], [], 0
    for k, s in enumerate(scenarios):
        snet, restr = apply_scenario(net, s)
        sim = Simulator(SimInstance.from_network(snet, restr), STUDY_SIM_CONFIG, seed=s["seed"])
        if cfg.get("faults"):
            lv = VAL_LEVELS[k % len(VAL_LEVELS)]
            res = FaultSession(sim, E5_LEVELS[lv], "estimator", fault_seed(s["seed"], lv)).run(
                EnvDispatcher(model, env, "rl"))
        else:
            res = sim.run(EnvDispatcher(model, env, "rl"))
        md, ms = run_components(snet, res.events, res.trains, res.t_end, restr, tau)
        tm = train_metrics(snet, res.events, res.trains, res.t_end, tau, restr, penalty_s=D8_PENALTY_S)
        Js.append(md / d_ref + lam * ms / s_ref)
        mds.append(md)
        starved.append(sum(m.starved for m in tm) / len(tm))
        totals.append(sum(m.delay_s for m in tm))
        done += res.status == "completed"
    n = len(scenarios)
    out = {"mean_J": sum(Js) / n, "mean_d": sum(mds) / n, "frac_starved": sum(starved) / n,
           "mean_total_delay_s": sum(totals) / n, "completed": done, "n": n}
    out["score"] = out["mean_total_delay_s"] if cfg["reward"] == "delay" else out["mean_J"]
    return out


class ValCallback(BaseCallback):
    def __init__(self, net, val, every, out, rows, cfg, refs):
        super().__init__()
        self.net, self.val, self.every, self.out, self.rows = net, val, every, out, rows
        self.cfg, self.refs = cfg, refs
        self.next_eval = every
        self.best = float("inf")

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.every
            self._eval()
        return True

    def _eval(self):
        t0 = time.perf_counter()
        r = evaluate(self.model, self.net, self.val, self.cfg, self.refs)
        best = r["score"] < self.best
        if best:
            self.best = r["score"]
            self.model.save(self.out / "best_model.zip")
        row = {"timesteps": self.num_timesteps, **r, "best": best,
               "eval_wall_s": round(time.perf_counter() - t0, 1)}
        self.rows.append(row)
        write_csv(self.out / "eval.csv", self.rows)
        print(row, flush=True)


def main(name: str, seed: int) -> int:
    C = ppo_config_for(name)
    cfg = rl_config(name)
    refs = load_refs(REFS)
    torch.set_num_threads(C["torch_threads_per_process"])
    out = model_dir(name) / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    net = build_network("Konkan")
    train, val = load_split("train"), load_split("val")
    venv = SubprocVecEnv([make_env(net, train, seed * 1000 + k, out / f"monitor.{k}", cfg, refs,
                                   C["torch_threads_per_process"]) for k in range(C["n_envs"])])
    model = MaskablePPO(C["policy"], venv, n_steps=C["n_steps"], batch_size=C["batch_size"],
                        n_epochs=C["n_epochs"], learning_rate=C["learning_rate"], gamma=C["gamma"],
                        gae_lambda=C["gae_lambda"], clip_range=C["clip_range"], ent_coef=C["ent_coef"],
                        vf_coef=C["vf_coef"], max_grad_norm=C["max_grad_norm"],
                        policy_kwargs={"net_arch": C["net_arch"]}, seed=seed, verbose=0)
    rows: list[dict] = []
    cb = ValCallback(net, val, C["eval_every_timesteps"], out, rows, cfg, refs)
    t0 = time.perf_counter()
    bc_log = None
    if cfg["warmstart"]:
        import numpy as np

        from src.fairness.warmstart import pretrain, returns
        demo = dict(np.load(model_dir(name).parent / f"demos_{cfg['features']}.npz"))
        G = returns(demo, cfg, refs, C["gamma"])
        bc_log = pretrain(model, demo, G, seed)
        del demo, G
        write_csv(out / "warmstart.csv", bc_log)
        cb.model = model
        cb.num_timesteps = 0
        cb._eval()                    # timestep-0 checkpoint: the warm-started policy
    model.learn(C["total_timesteps"], callback=cb)
    model.save(out / "final_model.zip")
    if not rows or rows[-1]["timesteps"] < model.num_timesteps:
        cb._eval()
    venv.close()
    write_json(out / "run_metadata.json", run_metadata(
        config={"ppo": C, "rl": cfg, "refs": refs,
                "val_levels": list(VAL_LEVELS) if cfg.get("faults") else None, "warmstart_log": bc_log, "train_scenarios": [s["id"] for s in train],
                "val_scenarios": [s["id"] for s in val], "train_wall_s": round(time.perf_counter() - t0)},
        data_files=[p for p in (DATA_ROOT / "Konkan").rglob("*") if p.is_file()], seed=seed))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], int(sys.argv[2])))
