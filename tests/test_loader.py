"""P0 loader tests (R1): counts, constant columns, capacities, read-only."""

import shutil
from collections import Counter
from datetime import datetime

import pytest

from src.data import DataValidationError, hash_data_dir, load_corridor, validate_konkan
from src.data.loader import DATA_ROOT, Section, hash_files, line_order, parse_cnf, parse_time


@pytest.fixture(scope="module")
def konkan():
    return load_corridor("Konkan")


def test_cnf_counts_match_csvs(konkan):
    cfg = konkan.config
    assert (cfg.stations, cfg.sections, cfg.trains) == (59, 58, 85)
    assert len(konkan.stations) == cfg.stations
    assert len(konkan.sections) == cfg.sections
    assert len(konkan.train_ids) == cfg.trains
    assert len(konkan.timetable) == 2709


def test_cnf_parameters(konkan):
    assert konkan.config.start_time == datetime(2016, 4, 15, 11, 15)
    assert konkan.config.deadlock_patience == 100


def test_start_time_parsed_defensively():
    expected = datetime(2016, 4, 15, 11, 15)
    for raw in ("2016-04-15  11:15:00 ", " 2016-04-15 11:15:00", "2016-04-15\t11:15:00\r"):
        assert parse_time(raw) == expected


def test_capacities(konkan):
    validate_konkan(konkan)
    assert {s.capacity for s in konkan.sections} == {1}
    assert Counter(s.capacity for s in konkan.stations) == {2: 26, 3: 28, 4: 3, 6: 2}


def test_line_is_linear(konkan):
    order = konkan.line_order()
    assert order == [f"stn{i:02d}" for i in range(1, 60)]


def test_branching_network_rejected():
    secs = [Section("a", "b", 1), Section("b", "c", 1), Section("b", "d", 1)]
    with pytest.raises(DataValidationError):
        line_order(secs)


def test_tt_run_time_is_run_from_this_station(konkan):
    """TTRunTime(i) == TTArr(i+1) - TTDep(i) on every consecutive pair; 0 on the last row."""
    for rows in konkan.rows_by_train().values():
        for a, b in zip(rows, rows[1:]):
            assert a.tt_run == b.arr - a.dep
        assert rows[-1].tt_run == 0 and rows[-1].min_run == 0


def test_halt_times(konkan):
    assert all(r.tt_halt == r.dep - r.arr for r in konkan.timetable)
    assert all(r.tt_halt == r.min_halt for r in konkan.timetable)


def test_all_priorities_equal(konkan):
    assert {r.priority for r in konkan.timetable} == {1}


def _copy_konkan(tmp_path):
    dst = tmp_path / "Konkan"
    shutil.copytree(DATA_ROOT / "Konkan", dst)
    return dst


@pytest.mark.parametrize("column_idx,bad", [(2, "X"), (3, "1"), (5, "Q"), (6, "2")])
def test_constant_columns_asserted(tmp_path, column_idx, bad):
    dst = _copy_konkan(tmp_path)
    tt = dst / "Konkan-Timetable.csv"
    lines = tt.read_text(encoding="utf-8").splitlines(keepends=True)
    fields = lines[10].split(",")
    fields[column_idx] = bad
    lines[10] = ",".join(fields)
    tt.write_text("".join(lines), encoding="utf-8")
    with pytest.raises(DataValidationError, match="constant"):
        load_corridor("Konkan", data_root=tmp_path)


def test_count_mismatch_rejected(tmp_path):
    dst = _copy_konkan(tmp_path)
    cnf = dst / "Konkan.cnf"
    cnf.write_text(cnf.read_text(encoding="utf-8").replace("trains=85", "trains=84"),
                   encoding="utf-8")
    with pytest.raises(DataValidationError, match="counts"):
        load_corridor("Konkan", data_root=tmp_path)


def test_parse_cnf_missing_key(tmp_path):
    p = tmp_path / "x.cnf"
    p.write_text("stations=1\n", encoding="utf-8")
    with pytest.raises(DataValidationError, match="missing"):
        parse_cnf(p)


def test_data_hashes_unchanged_by_loading():
    before = hash_data_dir("Konkan")
    assert len(before) == 4 + 10
    c = load_corridor("Konkan")
    for k in range(1, 11):
        load_corridor("Konkan", perturbed=k)
    assert hash_data_dir("Konkan") == before
    assert set(hash_files(c.files)) <= set(before)


def test_perturbed_timetables_same_keys(konkan):
    base_routes = {t: [r.station for r in rs] for t, rs in konkan.rows_by_train().items()}
    for k in range(1, 11):
        p = load_corridor("Konkan", perturbed=k)
        assert {t: [r.station for r in rs] for t, rs in p.rows_by_train().items()} == base_routes
        assert {r.priority for r in p.timetable} == {1, 2, 3}
