"""Warm start of the age-aware RL (R10, P6): a privileged FCFS teacher.

The student (the age-aware policy) sees only the belief view and its age
features. The teacher sees the true state too, and answers the question the
student must learn: *which of the trains that look movable really are, and
which of those would FCFS move first?*

At a decision, with the student's action mask (view-feasible trains):

1. candidates: view-feasible trains that are truly ready at the position the
   view shows and truly guard-feasible (a command for them moves the train);
2. if there are candidates, the teacher picks the one FCFS (``entry_time``
   tie-break) would pick on the true state;
3. otherwise it ends the epoch (every view-feasible proposal would be a stale
   command or a guard rejection), unless the liveness rule forbids it, in
   which case it picks by FCFS on the view.

With no faults the view is the true state and the teacher is FCFS exactly.
The teacher is used only to build demonstrations on the **train** split.

``collect_fault_demos`` runs it through ``FaultyDispatchEnv`` on every
(train scenario, E5 level) pair and records what ``src/fairness/warmstart``
needs (observations every ``every``-th step, masks, actions, and the per-step
live reward quantities, with the D8 penalty terms if a run did not finish).
"""

from __future__ import annotations

import numpy as np

DEMO_EVERY = 16


def teacher_action(env) -> int:
    view, sim = env.obs_sim, env.sim
    trains = sim.inst.trains
    mask = env.action_masks()
    M = np.flatnonzero(mask[:env.n])
    C = [int(i) for i in M if sim.is_ready(int(i)) and sim.st.pos[i] == view.st.pos[i] and sim.check(int(i))[0]]
    if C:
        rs = sim.st.ready_since
        return min(C, key=lambda i: (rs[i], trains[i].entry_s, trains[i].train_id))
    if mask[env.n]:
        return env.n
    rs = view.st.ready_since
    return int(min(M, key=lambda i: (rs[i], trains[i].entry_s, trains[i].train_id)))


def _episode(job):
    """One demonstration episode: (scenario, level, features, every, liveness, taus)."""
    from src.data.network import build_network
    from src.envs.fault_env import FaultyDispatchEnv
    from src.envs.rail_env import D8_PENALTY_S
    from src.fairness.rl import n_sections
    from src.fairness.warmstart import _Recorder
    scen, level, features, every, liveness_s, taus = job
    net = build_network("Konkan")
    rec = _Recorder(taus)
    env = FaultyDispatchEnv(net, [scen], features=features, reward_fn=rec, liveness_s=liveness_s)
    o, _ = env.reset(options={"scenario": scen, "level": level})
    obs, masks, acts, steps = [], [], [], []
    done, j = False, 0
    while not done:
        a = teacher_action(env)
        if j % every == 0:
            obs.append(o.astype(np.float16))
            masks.append(env.action_masks())
            acts.append(a)
            steps.append(j)
        o, _, term, trunc, _ = env.step(a)
        done = term or trunc
        j += 1
    sim = env.sim
    trains = sim.inst.trains
    unf = [i for i in range(len(trains)) if not sim.st.finished[i]]
    r = rec.rows
    series = {"total": np.array([x["total"] for x in r]), "md": np.array([x["md"] for x in r]),
              **{f"ms_{t}": np.array([x[f"ms_{t}"] for x in r]) for t in taus},
              "completed": sim.status == "completed",
              "pen_total": float(D8_PENALTY_S * len(unf)),
              "pen_d": float(sum(D8_PENALTY_S / n_sections(trains[i]) for i in unf) / len(trains)),
              "level": level, "scenario": scen["id"]}
    return np.stack(obs), np.stack(masks), np.array(acts, np.int64), np.array(steps, np.int64), series


def collect_fault_demos(scenarios: list[dict], levels, features: str = "age", every: int = DEMO_EVERY,
                        liveness_s: int | None = 600, taus=(600, 1200, 1800), workers: int = 1) -> dict:
    jobs = [(s, lv, features, every, liveness_s, taus) for s in scenarios for lv in levels]
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            res = pool.map(_episode, jobs, chunksize=1)
    else:
        res = [_episode(j) for j in jobs]
    obs, masks, acts, ep, step_idx = [], [], [], [], []
    out = {}
    for k, (o, m, a, st, series) in enumerate(res):
        obs.append(o)
        masks.append(m)
        acts.append(a)
        step_idx.append(st)
        ep.append(np.full(len(a), k, np.int64))
        for key, v in series.items():
            out[f"s{k}_{key}"] = np.asarray(v)
    out.update(obs=np.concatenate(obs), masks=np.concatenate(masks), acts=np.concatenate(acts),
               ep=np.concatenate(ep), step=np.concatenate(step_idx), taus=np.array(taus),
               n_episodes=np.array(len(res)))
    return out
