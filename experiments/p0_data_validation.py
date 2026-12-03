"""P0 data validation analysis (R1).

Re-derives, from the files, every data fact the plan relies on (plan §2) and
writes the numbers behind ``docs/data_validation.md``:

    results/p0/summary.json                      headline numbers
    results/p0/run_time_by_section_direction.csv TTRunTime - MinRunTime by section and direction
    results/p0/run_time_by_train.csv             ... by train
    results/p0/run_time_diff_hist.csv            ... overall distribution
    results/p0/conflicts_by_resource.csv         capacity conflicts per section / station
    results/p0/perturbed_timetables.csv          what the provided perturbations change
    results/p0/excluded_trains.csv               exclusion list (D1)
    results/p0/run_metadata.json                 provenance

Run:  python -m experiments.p0_data_validation
"""

from __future__ import annotations

import statistics as stats
import sys
from collections import Counter, defaultdict
from pathlib import Path

from src.data import build_itineraries, hash_data_dir, load_corridor, validate_konkan
from src.data.conflicts import capacity_maps, count_conflicts
from src.data.loader import DATA_ROOT, REPO_ROOT
from src.utils.runlog import run_metadata, write_csv, write_json

OUT = REPO_ROOT / "results" / "p0"
CORRIDOR = "Konkan"


def pct(num: int, den: int) -> float:
    return round(100.0 * num / den, 1) if den else float("nan")


def describe(values: list[int | float]) -> dict:
    v = sorted(values)
    if not v:
        return {"n": 0}
    q = stats.quantiles(v, n=4) if len(v) > 1 else [v[0]] * 3
    return {"n": len(v), "mean": round(stats.fmean(v), 2), "min": v[0], "q1": q[0],
            "median": stats.median(v), "q3": q[2], "max": v[-1]}


def run_time_analysis(corridor, itins) -> dict:
    rows = corridor.rows_by_train()
    pos = {s: i for i, s in enumerate(itins.line)}

    # Consecutive record pairs (a, b) within a train = traversals.
    pairs = [(a, b) for rs in rows.values() for a, b in zip(rs, rs[1:])]
    n_pairs = len(pairs)
    tt_matches_gap = sum(a.tt_run == b.arr - a.dep for a, b in pairs)
    faster = [(a, b) for a, b in pairs if a.tt_run < a.min_run]
    n_rows = len(corridor.timetable)
    rows_faster = sum(r.tt_run < r.min_run for r in corridor.timetable)
    last_rows = [rs[-1] for rs in rows.values()]

    # Row-offset hypothesis: compare TTRunTime(i) with MinRunTime of the
    # neighbouring row instead of its own.
    shift_next = [(a.tt_run, b.min_run) for rs in rows.values() for a, b in zip(rs, rs[1:])
                  if b is not rs[-1]]
    shift_prev = [(b.tt_run, a.min_run) for rs in rows.values() for a, b in zip(rs, rs[1:])
                  if b is not rs[-1]]

    # Stop pattern at either end of the traversal.
    by_stop: dict[str, list[bool]] = defaultdict(list)
    for a, b in pairs:
        key = f"{'stop' if a.tt_halt > 0 else 'pass'}->{'stop' if b.tt_halt > 0 else 'pass'}"
        by_stop[key].append(a.tt_run < a.min_run)
    stop_table = {k: {"n": len(v), "pct_tt_lt_min": pct(sum(v), len(v))}
                  for k, v in sorted(by_stop.items())}

    # Per-train totals.
    train_rows = []
    for t in itins.trains:
        tt, mn = sum(t.tt_run), sum(t.min_run)
        diffs = [x - y for x, y in zip(t.tt_run, t.min_run)]
        train_rows.append({
            "train_id": t.train_id, "direction": t.direction_label, "n_sections": t.n_sections,
            "sum_tt_run": tt, "sum_min_run": mn, "ratio_tt_over_min": round(tt / mn, 3),
            "pct_tt_lt_min": pct(sum(d < 0 for d in diffs), len(diffs)),
            "mean_diff": round(stats.fmean(diffs), 2), "min_diff": min(diffs),
            "max_diff": max(diffs),
        })
    ratios = [r["ratio_tt_over_min"] for r in train_rows]

    # By section and direction.
    groups: dict[tuple[int, str], list[tuple[int, int, int]]] = defaultdict(list)
    for a, b in pairs:
        k = min(pos[a.station], pos[b.station])
        d = "up" if pos[b.station] > pos[a.station] else "down"
        groups[(k, d)].append((a.train_id, a.tt_run, a.min_run))
    sec_rows = []
    for (k, d), vals in sorted(groups.items()):
        diffs = [tt - mn for _, tt, mn in vals]
        mins = [mn for _, _, mn in vals]
        sec_rows.append({
            "section": k, "from_to": f"{itins.line[k]}-{itins.line[k + 1]}", "direction": d,
            "n_trains": len(vals), "distinct_min_run": len(set(mins)),
            "min_run_min": min(mins), "min_run_max": max(mins),
            "pct_tt_lt_min": pct(sum(x < 0 for x in diffs), len(diffs)),
            "diff_mean": round(stats.fmean(diffs), 2), "diff_median": stats.median(diffs),
            "diff_min": min(diffs), "diff_max": max(diffs),
        })
    multi = [r for r in sec_rows if r["n_trains"] >= 2]
    varying = [r for r in multi if r["distinct_min_run"] > 1]

    all_diffs = [a.tt_run - a.min_run for a, _ in pairs]
    hist = sorted(Counter(all_diffs).items())

    # Is MinRunTime a property of the section, or of the train? Ratio of each
    # train's MinRunTime to the section-direction median, then the spread of
    # that ratio within vs between trains.
    med = {key: stats.median(mn for _, _, mn in vals) for key, vals in groups.items()}
    per_train_ratio: dict[int, list[float]] = defaultdict(list)
    for (k, d), vals in groups.items():
        for tid, _, mn in vals:
            per_train_ratio[tid].append(mn / med[(k, d)])
    train_means = [stats.fmean(v) for v in per_train_ratio.values()]
    within_sd = stats.fmean(stats.pstdev(v) for v in per_train_ratio.values() if len(v) > 1)

    examples = []
    for a, b in faster[:3]:
        examples.append({"train_id": a.train_id, "from": a.station, "to": b.station,
                         "dep": a.dep_time.isoformat(sep=" "), "arr": b.arr_time.isoformat(sep=" "),
                         "TTRunTime": a.tt_run, "MinRunTime": a.min_run})

    halts = {
        "tt_halt_eq_min_halt_rows": sum(r.tt_halt == r.min_halt for r in corridor.timetable),
        "rows": n_rows,
        "min_halt_values": dict(sorted(Counter(r.min_halt for r in corridor.timetable).items())),
    }

    return {
        "summary": {
            "traversals": n_pairs,
            "tt_run_equals_next_arr_minus_dep": tt_matches_gap,
            "pct_tt_run_equals_next_arr_minus_dep": pct(tt_matches_gap, n_pairs),
            "last_row_tt_run_values": dict(Counter(r.tt_run for r in last_rows)),
            "last_row_min_run_values": dict(Counter(r.min_run for r in last_rows)),
            "traversals_tt_lt_min": len(faster),
            "pct_traversals_tt_lt_min": pct(len(faster), n_pairs),
            "rows_tt_lt_min": rows_faster, "pct_rows_tt_lt_min": pct(rows_faster, n_rows),
            "traversals_tt_gt_min": sum(a.tt_run > a.min_run for a, _ in pairs),
            "traversals_tt_eq_min": sum(a.tt_run == a.min_run for a, _ in pairs),
            "pct_tt_lt_min_shift_next_row": pct(sum(t < m for t, m in shift_next), len(shift_next)),
            "pct_tt_lt_min_shift_prev_row": pct(sum(t < m for t, m in shift_prev), len(shift_prev)),
            "by_stop_pattern": stop_table,
            "diff_tt_minus_min": describe(all_diffs),
            "train_ratio_tt_over_min": describe(ratios),
            "section_direction_groups": len(sec_rows),
            "section_direction_groups_with_2plus_trains": len(multi),
            "section_direction_groups_min_run_varies": len(varying),
            "train_speed_factor_between_train_sd": round(stats.pstdev(train_means), 3),
            "train_speed_factor_within_train_sd": round(within_sd, 3),
            "train_speed_factor_range": [round(min(train_means), 3), round(max(train_means), 3)],
            "examples_tt_lt_min": examples,
            "halts": halts,
        },
        "by_train": train_rows,
        "by_section_direction": sec_rows,
        "hist": [{"tt_minus_min": d, "count": n} for d, n in hist],
    }


def conflict_analysis(corridor, itins) -> tuple[dict, list[dict]]:
    sec_cap, stn_cap = capacity_maps(corridor, itins.line)
    variants = {
        "timetable": ("timetable", "min", 0),
        "timetable_pass_holds_1min": ("timetable", "min", 1),
        "free_flow_min": ("free_flow", "min", 0),
        "free_flow_min_pass_holds_1min": ("free_flow", "min", 1),
        "free_flow_min_tt": ("free_flow", "min_tt", 0),
    }
    out, rows = {}, []
    for name, (sched, rule, hold) in variants.items():
        summary, sec_res, stn_res = count_conflicts(itins, sec_cap, stn_cap, sched, rule, hold)
        out[name] = summary.__dict__
        if name in ("timetable", "free_flow_min"):
            for k, r in sec_res.items():
                rows.append({"schedule": name, "resource": "section", "index": k,
                             "name": f"{itins.line[k]}-{itins.line[k + 1]}",
                             "capacity": sec_cap[k], **r.__dict__})
            for k, r in stn_res.items():
                rows.append({"schedule": name, "resource": "station", "index": k,
                             "name": itins.line[k], "capacity": stn_cap[k], **r.__dict__})
    return out, rows


def perturbed_analysis(base) -> list[dict]:
    """Compare each perturbed timetable with the base, row by (train, station).

    The perturbed files list rows sorted by train ID, so rows are matched by
    key, not by position.
    """
    base_rows = {(r.train_id, r.station): r for r in base.timetable}
    base_routes = {t: [r.station for r in rs] for t, rs in base.rows_by_train().items()}
    moving = {t for t, route in base_routes.items() if len(route) > 1}
    out = []
    for k in range(1, 11):
        p = load_corridor(CORRIDOR, perturbed=k)
        p_rows = {(r.train_id, r.station): r for r in p.timetable}
        same_keys = set(p_rows) == set(base_rows) and len(p_rows) == len(p.timetable)
        same_routes = {t: [r.station for r in rs]
                       for t, rs in p.rows_by_train().items()} == base_routes
        changed = sum((base_rows[key].arr, base_rows[key].dep) != (r.arr, r.dep)
                      for key, r in p_rows.items())
        min_changed = sum((base_rows[key].min_run, base_rows[key].min_halt) != (r.min_run, r.min_halt)
                          for key, r in p_rows.items())
        prio_moving = Counter(p.rows_by_train()[t][0].priority for t in moving)
        out.append({"k": k, "same_train_station_keys": same_keys, "same_routes": same_routes,
                    "rows": len(p.timetable), "row_order_same": [
                        (r.train_id, r.station) for r in p.timetable] == [
                        (r.train_id, r.station) for r in base.timetable],
                    "pct_rows_time_changed": pct(changed, len(p.timetable)),
                    "rows_min_times_changed": min_changed,
                    "moving_trains_prio1": prio_moving.get(1, 0),
                    "moving_trains_prio2": prio_moving.get(2, 0),
                    "moving_trains_prio3": prio_moving.get(3, 0)})
    return out


def main() -> int:
    hashes_before = hash_data_dir(CORRIDOR)

    corridor = load_corridor(CORRIDOR)
    validate_konkan(corridor)
    itins = build_itineraries(corridor)

    cfg = corridor.config
    st_caps = Counter(s.capacity for s in corridor.stations)
    sec_caps = Counter(s.capacity for s in corridor.sections)
    directions = Counter(t.direction_label for t in itins.trains)
    times = [r.arr_time for r in corridor.timetable] + [r.dep_time for r in corridor.timetable]

    rt = run_time_analysis(corridor, itins)
    conflicts, conflict_rows = conflict_analysis(corridor, itins)
    perturbed = perturbed_analysis(corridor)

    hashes_after = hash_data_dir(CORRIDOR)

    summary = {
        "corridor": CORRIDOR,
        "label": "simulation, synthetic",
        "cnf": {k: v for k, v in cfg.raw.items()},
        "cnf_start_time_parsed": cfg.start_time.isoformat(sep=" "),
        "counts": {"stations": len(corridor.stations), "sections": len(corridor.sections),
                   "trains": len(corridor.train_ids), "timetable_rows": len(corridor.timetable)},
        "counts_match_cnf": (len(corridor.stations), len(corridor.sections),
                             len(corridor.train_ids)) == (cfg.stations, cfg.sections, cfg.trains),
        "station_capacity_counts": dict(sorted(st_caps.items())),
        "section_capacity_counts": dict(sorted(sec_caps.items())),
        "line": f"{itins.line[0]} ... {itins.line[-1]} ({len(itins.line)} stations, linear)",
        "timespan": [min(times).isoformat(sep=" "), max(times).isoformat(sep=" ")],
        "timespan_hours": round((max(times) - min(times)).total_seconds() / 3600, 2),
        "priorities": dict(Counter({r.train_id: r.priority for r in corridor.timetable}.values())),
        "analysed_trains": len(itins.trains),
        "direction_counts": dict(directions),
        "excluded_trains": [{"train_id": e.train_id, "reason": e.reason,
                             "stations": list(e.stations)} for e in itins.excluded],
        "n_sections_per_train": describe([t.n_sections for t in itins.trains]),
        "entry_hours": dict(sorted(Counter(t.entry_hour for t in itins.trains).items())),
        "run_time": rt["summary"],
        "conflicts": conflicts,
        "data_unchanged_after_loading": hashes_before == hashes_after,
    }

    write_json(OUT / "summary.json", summary)
    write_csv(OUT / "run_time_by_section_direction.csv", rt["by_section_direction"])
    write_csv(OUT / "run_time_by_train.csv", rt["by_train"])
    write_csv(OUT / "run_time_diff_hist.csv", rt["hist"])
    write_csv(OUT / "conflicts_by_resource.csv", conflict_rows)
    write_csv(OUT / "perturbed_timetables.csv", perturbed)
    write_csv(OUT / "excluded_trains.csv", [
        {"train_id": e.train_id, "reason": e.reason, "stations": " ".join(e.stations)}
        for e in itins.excluded])
    write_json(OUT / "run_metadata.json", run_metadata(
        config={"script": "experiments/p0_data_validation.py", "corridor": CORRIDOR},
        data_files=[p for p in (DATA_ROOT / CORRIDOR).rglob("*") if p.is_file()]))

    s = rt["summary"]
    print(f"counts {summary['counts']} match .cnf: {summary['counts_match_cnf']}")
    print(f"analysed {len(itins.trains)} trains {dict(directions)}; excluded "
          f"{[e.train_id for e in itins.excluded]}")
    print(f"TTRunTime == next arr - dep: {s['pct_tt_run_equals_next_arr_minus_dep']}% "
          f"of {s['traversals']} traversals")
    print(f"TTRunTime < MinRunTime: {s['pct_traversals_tt_lt_min']}% of traversals, "
          f"{s['pct_rows_tt_lt_min']}% of rows")
    print(f"conflicts (timetable): {conflicts['timetable']}")
    print(f"conflicts (free flow, min): {conflicts['free_flow_min']}")
    print(f"data unchanged: {summary['data_unchanged_after_loading']}")
    print(f"wrote {OUT.relative_to(REPO_ROOT)}")
    return 0 if summary["data_unchanged_after_loading"] else 1


if __name__ == "__main__":
    sys.exit(main())
