"""P2: scenario generator (R5) and split manifest."""

import json

import pytest

from src.data.loader import REPO_ROOT
from src.data.network import build_network
from src.data.scenarios import (LABEL, N_SCENARIOS, SPLITS, apply_scenario, generate_all,
                                generate_scenario, location_pools, manifest)

SCEN_DIR = REPO_ROOT / "results" / "p2" / "scenarios"


@pytest.fixture(scope="module")
def net():
    return build_network("Konkan")


@pytest.fixture(scope="module")
def scenarios(net):
    return generate_all(net)


def test_counts_and_labels(scenarios):
    assert len(scenarios) >= 60
    assert sum(s["split"] == "test" for s in scenarios) >= 30
    assert {s["split"]: 0 for s in scenarios}.keys() == set(SPLITS)
    assert all(s["label"] == LABEL == "simulation, synthetic" for s in scenarios)
    assert len({s["id"] for s in scenarios}) == len(scenarios) == sum(N_SCENARIOS.values())


def test_deterministic(net, scenarios):
    again = generate_all(net)
    assert json.dumps(again, sort_keys=True) == json.dumps(scenarios, sort_keys=True)
    assert generate_scenario(net, "test", 7) == next(s for s in scenarios if s["id"] == "test-007")


def test_pools_partition_the_line(net):
    pools = location_pools(net)
    for kind, n in (("stations", 59), ("sections", 58)):
        allx = [x for sp in SPLITS for x in pools[sp][kind]]
        assert len(allx) == len(set(allx)) == n


def test_test_split_is_held_out_by_location_and_seed(net, scenarios):
    man = manifest(scenarios, location_pools(net))
    assert all(man["checks"].values()), man["checks"]
    pools = location_pools(net)
    for s in scenarios:
        assert s["station_reduction"]["resource"] in pools[s["split"]]["stations"]
        assert s["section_closure"]["resource"] in pools[s["split"]]["sections"]


def test_each_scenario_has_all_four_disruptions(net, scenarios):
    base = {t["id"]: t["entry_s"] for t in net["trains"]}
    caps = dict((s, c) for s, c in net["stations"])
    for s in scenarios:
        assert 0.7 <= s["compression"] <= 1.0
        assert s["initial_delay_s"], s["id"]
        sr, sc = s["station_reduction"], s["section_closure"]
        assert sr["capacity"] == max(1, caps[sr["resource"]] - 1) < caps[sr["resource"]]
        assert sc["capacity"] == 0 and "|" in sc["resource"]
        for x in s["restrictions"]:
            assert x["start_s"] % 60 == 0 and x["end_s"] > x["start_s"]
        assert set(map(int, s["entry_s"])) == set(base)
        assert all(v % 60 == 0 for v in s["entry_s"].values())


def test_apply_keeps_base_and_priorities(net, scenarios):
    before = json.dumps(net, sort_keys=True)
    snet, restr = apply_scenario(net, scenarios[0])
    assert json.dumps(net, sort_keys=True) == before
    assert all(t["priority"] == 1 for t in snet["trains"])
    assert [t["id"] for t in snet["trains"]] == [t["id"] for t in net["trains"]]
    assert restr == scenarios[0]["restrictions"]


def test_written_scenarios_match_the_generator(scenarios):
    """The stored scenario files are the frozen set: regenerating must give the same."""
    if not SCEN_DIR.exists():
        pytest.skip("run python -m experiments.p2_scenarios first")
    for s in scenarios:
        on_disk = json.loads((SCEN_DIR / f"{s['id']}.json").read_text(encoding="utf-8"))
        assert on_disk == json.loads(json.dumps(s)), s["id"]
