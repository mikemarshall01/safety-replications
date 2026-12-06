"""--groups, the deadline, the sweep-first rule and the measurements gate of scripts/collect_29.py. CPU, seconds."""
import json

import pytest

import scripts.collect_29 as c


def test_groups_are_parsed_in_the_runs_own_order_and_bad_names_are_refused():
    assert c.parse_groups("C,sweep,A") == ("sweep", "A", "C")
    assert c.parse_groups("B") == ("B",)
    assert c.parse_groups(",".join(c.ALL_GROUPS)) == c.ALL_GROUPS
    for bad in ("", "D", "A,b", "sweep,,X"):
        with pytest.raises(ValueError, match="--groups"):
            c.parse_groups(bad)


def test_no_group_can_start_without_the_chosen_l1_weight(tmp_path):
    with pytest.raises(RuntimeError, match="sweep"):
        c.require_sweep(tmp_path)
    (tmp_path / "sweep.json").write_text(json.dumps({"chosen": 0.0024}))
    assert c.require_sweep(tmp_path) == 0.0024


def test_the_measurements_wait_until_every_groups_weights_exist(tmp_path):
    from studies.train29 import weights_path
    names = [sp.name for g in c.group_specs(c.FULL, 0.0024, False, c.FULL.mults).values() for sp in g]
    assert len(names) == 8 and "x16_s0" in names and "x4_s0_random" in names
    assert c.missing_weights(c.FULL, 0.0024, c.FULL.mults, tmp_path) == names
    for n in names:
        weights_path(tmp_path, n).write_bytes(b"x")
    assert c.missing_weights(c.FULL, 0.0024, c.FULL.mults, tmp_path) == []
    weights_path(tmp_path, "x16_s1").unlink()  # group B still missing: no measurements yet
    assert c.missing_weights(c.FULL, 0.0024, c.FULL.mults, tmp_path) == ["x16_s1"]


def test_the_deadline_requests_a_stop_once_and_a_run_with_none_never_stops(monkeypatch):
    now = {"t": 1000.0}
    monkeypatch.setattr(c, "_clock", lambda: now["t"])
    c.STOP.update(flag=False, why="", deadline=None)
    assert c.stopped() is False
    c.STOP["deadline"] = 1100.0
    assert c.stopped() is False
    now["t"] = 1100.5
    assert c.stopped() is True and c.STOP["why"] == "deadline"
    c.STOP.update(flag=False, why="", deadline=None)


def test_group_b_is_the_two_16_times_autoencoders_and_only_they_keep_their_optimiser_state():
    g = c.group_specs(c.FULL, 0.0024, False, c.FULL.mults)
    assert [sp.name for sp in g["B"]] == ["x16_s0", "x16_s1"] and all(sp.keep_state and sp.steps == 100_000 for sp in g["B"])
    assert not any(sp.keep_state for sp in g["A"] + g["C"])
    assert [sp.steps for sp in c.group_specs(c.FULL, 0.0024, True, c.FULL.mults)["B"]] == [200_000, 200_000]


def test_which_machine_trained_which_group_is_recorded_and_read_back(tmp_path):
    c.note_machine(tmp_path, "B", {"gpu": "NVIDIA RTX A4500", "torch": "2.9.1"}, {"tf32_matmul": True})
    c.note_machine(tmp_path, "AC", {"gpu": "NVIDIA GeForce RTX 3080", "torch": "2.15.0"}, {"tf32_matmul": True})
    got = c.trained_on(tmp_path)
    assert got["B"]["machine"]["gpu"] == "NVIDIA RTX A4500" and got["AC"]["machine"]["torch"] == "2.15.0" and set(got) == {"AC", "B"}
