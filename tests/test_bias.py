"""P4: the pre-registered statistics (src/fairness/bias.py), on synthetic rows only."""

import math

import numpy as np
import pytest

from src.fairness import bias


def rows_from(d_fn, n=81, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        up = i % 2 == 0
        ns = int(rng.integers(1, 59))
        entry = int(rng.integers(0, 50 * 3600))
        D = d_fn(up, ns, entry) * ns
        out.append({"train": 1000 + i, "direction": "up" if up else "down", "n_sections": ns,
                    "entry_s": entry, "censored": False, "delay0_s": D,
                    **{f"W_sd_{t}": 0 for t in (600, 1200, 1800)},
                    **{f"starved_{t}": False for t in (600, 1200, 1800)},
                    "W_s": 0, "max_spell_denials": 0})
    return out


def test_scenario_effects_recover_known_coefficients():
    rows = rows_from(lambda up, ns, e: 100 + 40 * up + 20 * ns / 49)
    ent = np.array([r["entry_s"] for r in rows], float)
    iqr = np.subtract(*np.percentile(ent, [75, 25]))
    rows2 = rows_from(lambda up, ns, e: 100 + 40 * up + 20 * ns / 49 + 15 * e / iqr)
    e1 = bias.scenario_effects(rows, 0)
    assert e1["direction"] == pytest.approx(40, abs=1e-6)
    assert e1["length"] == pytest.approx(20, abs=1e-6)
    assert e1["entry"] == pytest.approx(0, abs=1e-6)
    assert bias.scenario_effects(rows2, 0)["entry"] == pytest.approx(15, abs=1e-6)


def test_penalty_applies_to_censored_trains_only():
    rows = rows_from(lambda up, ns, e: 10)
    rows[0]["censored"] = True
    D0, _ = bias.delays(rows, 0)
    D1, d1 = bias.delays(rows, 7200)
    assert D1[0] - D0[0] == 7200 and (D1[1:] == D0[1:]).all()
    assert d1[0] == pytest.approx(D1[0] / rows[0]["n_sections"])


def test_tail_stats_by_hand():
    # 10 trains, 1 section each: d = D. Worst decile = 1 train (ceil(10/10)).
    rows = [{"direction": "up", "n_sections": 1, "entry_s": 0, "censored": False, "delay0_s": D,
             "W_sd_1200": w} for D, w in zip([100, 200, 300, 400, 500, 600, 700, 800, 900, 5000],
                                             [0] * 9 + [2000])]
    t = bias.tail_stats(rows, 0, 1200)
    assert t["A"] == pytest.approx(2000 / 5000)
    assert t["G"] == pytest.approx(5000 - 550)
    rows[-1]["censored"] = True
    t = bias.tail_stats(rows, 7200, 1200)
    assert t["A"] == pytest.approx(2000 / 12200)


def test_bootstrap_constant_and_coverage():
    est, ci = bias.bootstrap(np.full(40, 3.0), (0.95, 0.999), b=2000)
    assert est == 3.0 and ci[0.95] == (3.0, 3.0)
    v = np.random.default_rng(1).normal(5, 2, 40)
    est, ci = bias.bootstrap(v, (0.95, 0.999), b=5000)
    assert ci[0.999][0] < ci[0.95][0] < est < ci[0.95][1] < ci[0.999][1]
    se = v.std(ddof=1) / math.sqrt(len(v))
    assert ci[0.95][1] - ci[0.95][0] == pytest.approx(2 * 1.96 * se, rel=0.15)


def test_decision_rules():
    lev = bias.family_level(24)
    assert lev == pytest.approx(1 - 0.05 / 24)
    assert bias.effect_passes(35.0, (5.0, 60.0))
    assert bias.effect_passes(-35.0, (-60.0, -5.0))
    assert not bias.effect_passes(35.0, (-1.0, 60.0))      # CI includes zero
    assert not bias.effect_passes(20.0, (5.0, 40.0))       # below delta
    assert bias.tail_passes(0.30, (0.12, 0.5), 40.0)
    assert not bias.tail_passes(0.30, (0.08, 0.5), 40.0)   # lower bound below 0.10
    assert not bias.tail_passes(0.20, (0.12, 0.5), 40.0)   # A below 0.25
    assert not bias.tail_passes(0.30, (0.12, 0.5), 10.0)   # G below delta


def test_constants_match_other_phases():
    from src.envs.rail_env import D8_PENALTY_S
    assert bias.PENALTY_S == D8_PENALTY_S
    assert bias.TAU_SENSITIVITY_S == (600, 1800) and bias.TAU_S == 1200


def test_analysis_runner_on_synthetic_runs():
    """Smoke test of every step of experiments/p4_bias_analysis.py on synthetic runs."""
    from experiments import p4_bias_analysis as pa
    rng = np.random.default_rng(3)
    runs = {}
    for k in range(6):
        scen = f"test-{k:03d}"
        for g, members in pa.GROUPS.items():
            for m in members:
                rows = rows_from(lambda up, ns, e: 50 + rng.normal(0, 10), seed=k)
                for r in rows:
                    r.update(config="study", policy=m, scenario=scen, split="test", clock_hour=r["train"] % 24,
                             W_s=100, W_policy_s=50, W_physical_s=30, W_reservation_s=20, W_disruption_s=0,
                             denials=1, max_spell_denials=1)
                runs[("study", m, scen)] = rows
    eff, dec = pa.g0_analysis(runs, "study", "test", list(pa.GROUPS), bias.PENALTY_S, bias.TAU_S, "primary")
    assert dec["family_size"] == 24 and len(dec["policies"]) == 6
    assert len(eff) == 6 * 5
    assert not dec["g0_pass"]                      # no built-in effect, all |est| << delta
    fc, level, worst = pa.fcfs_comparison(runs, "test", bias.PENALTY_S, bias.TAU_S)
    assert len(fc) == 3 * 6 and worst in pa.FCFS
    assert pa.secondary(runs, "test", bias.PENALTY_S, bias.TAU_S)
    assert len(pa.waiting_attribution(runs, "test")) == 12
    assert len(pa.entry_blocks(runs, "test", bias.PENALTY_S)) == 6 * 4


def test_trace_round_trip_gives_frozen_metrics(tmp_path):
    import gzip
    from src.data.network import build_network
    from src.fairness.metrics import train_metrics
    from src.sim import STUDY_SIM_CONFIG, SimInstance, Simulator
    from src.sim.policies import GreedyDispatcher
    net = build_network("Konkan")
    res = Simulator(SimInstance.from_network(net), STUDY_SIM_CONFIG).run(GreedyDispatcher("critical_first"))
    p = tmp_path / "t.jsonl.gz"
    with gzip.open(p, "wb") as fh:
        fh.write(res.trace_bytes("greedy"))
    ev, trains, t_end, status = bias.load_trace(p)
    assert status == res.status and t_end == res.t_end
    rows = bias.train_table(net, [], ev, trains, t_end, {int(t["id"]): 0 for t in net["trains"]})
    tm = train_metrics(net, res.events, res.trains, res.t_end, bias.TAU_S)
    assert [r["delay0_s"] for r in rows] == [m.delay_s for m in tm]
    assert [r[f"starved_{bias.TAU_S}"] for r in rows] == [m.starved for m in tm]
    assert all(r[f"W_sd_{bias.TAU_S}"] <= r["W_s"] for r in rows)
