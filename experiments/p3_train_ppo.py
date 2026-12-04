"""P3: train delay-only MaskablePPO (R4) with the frozen budget in
``src/baselines/ppo_config.py``.

Training uses the **train split only** (episodes draw train scenarios at
random). Every ``eval_every_timesteps`` the current policy is run
deterministically on the **validation split** and scored by mean total delay
per scenario (D8 penalty included); the best checkpoint is kept. Validation
is used for nothing else. Test scenarios are never loaded here.

Outputs per seed in ``results/p3/ppo/seed<k>/``: ``monitor.*.csv`` (training
episode returns), ``eval.csv`` (validation curve), ``best_model.zip``,
``final_model.zip``.

Run:  python -m experiments.p3_train_ppo <seed>
"""

from __future__ import annotations

import json
import sys
import time

import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from src.baselines.common import DelayTracker
from src.baselines.ppo_config import PPO_CONFIG as C
from src.data.loader import DATA_ROOT, REPO_ROOT
from src.data.network import build_network
from src.data.scenarios import apply_scenario
from src.envs import EnvDispatcher, RailDispatchEnv
from src.envs.rail_env import D8_PENALTY_S
from src.sim import STUDY_SIM_CONFIG, SimInstance, Simulator
from src.utils.runlog import run_metadata, write_csv, write_json

OUT = REPO_ROOT / "results" / "p3" / "ppo"
SCEN = REPO_ROOT / "results" / "p2" / "scenarios"


def load_split(split: str) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(SCEN.glob(f"{split}-*.json"))]


def make_env(net, scenarios, seed, monitor_path):
    def f():
        torch.set_num_threads(C["torch_threads_per_process"])
        return Monitor(RailDispatchEnv(net, scenarios, features=C["features"], seed=seed),
                       str(monitor_path))
    return f


def evaluate(model, net, scenarios) -> dict:
    """Deterministic run on each scenario; mean total delay incl. D8 penalty."""
    env = RailDispatchEnv(net, scenarios, features=C["features"])
    totals, statuses = [], []
    for s in scenarios:
        snet, restr = apply_scenario(net, s)
        sim = Simulator(SimInstance.from_network(snet, restr), STUDY_SIM_CONFIG, seed=s["seed"])
        res = sim.run(EnvDispatcher(model, env, "ppo"))
        tr = DelayTracker(sim.inst)
        totals.append(tr.total(sim) + D8_PENALTY_S * len(res.unfinished))
        statuses.append(res.status)
    return {"mean_total_delay_s": sum(totals) / len(totals),
            "completed": statuses.count("completed"), "n": len(statuses)}


class ValCallback(BaseCallback):
    def __init__(self, net, val, every, out, log_rows):
        super().__init__()
        self.net, self.val, self.every, self.out, self.rows = net, val, every, out, log_rows
        self.next_eval = every
        self.best = float("inf")

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.every
            self._eval()
        return True

    def _eval(self):
        t0 = time.perf_counter()
        r = evaluate(self.model, self.net, self.val)
        best = r["mean_total_delay_s"] < self.best
        if best:
            self.best = r["mean_total_delay_s"]
            self.model.save(self.out / "best_model.zip")
        row = {"timesteps": self.num_timesteps, **r, "best": best,
               "eval_wall_s": round(time.perf_counter() - t0, 1)}
        self.rows.append(row)
        write_csv(self.out / "eval.csv", self.rows)
        print(row, flush=True)


def main(seed: int) -> int:
    torch.set_num_threads(C["torch_threads_per_process"])
    out = OUT / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    net = build_network("Konkan")
    train, val = load_split("train"), load_split("val")
    venv = SubprocVecEnv([make_env(net, train, seed * 1000 + k, out / f"monitor.{k}")
                          for k in range(C["n_envs"])])
    model = MaskablePPO(C["policy"], venv, n_steps=C["n_steps"], batch_size=C["batch_size"],
                        n_epochs=C["n_epochs"], learning_rate=C["learning_rate"], gamma=C["gamma"],
                        gae_lambda=C["gae_lambda"], clip_range=C["clip_range"], ent_coef=C["ent_coef"],
                        vf_coef=C["vf_coef"], max_grad_norm=C["max_grad_norm"],
                        policy_kwargs={"net_arch": C["net_arch"]}, seed=seed, verbose=0)
    rows: list[dict] = []
    cb = ValCallback(net, val, C["eval_every_timesteps"], out, rows)
    t0 = time.perf_counter()
    model.learn(C["total_timesteps"], callback=cb)
    model.save(out / "final_model.zip")
    if not rows or rows[-1]["timesteps"] < model.num_timesteps:
        cb._eval()
    venv.close()
    write_json(out / "run_metadata.json", run_metadata(
        config={"ppo": C, "train_scenarios": [s["id"] for s in train],
                "val_scenarios": [s["id"] for s in val], "train_wall_s": round(time.perf_counter() - t0)},
        data_files=[p for p in (DATA_ROOT / "Konkan").rglob("*") if p.is_file()], seed=seed))
    return 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1])))
