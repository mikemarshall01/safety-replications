"""The full run of notebook 20 refuses to start on any argument or before its two gates; nothing is sent here."""
import json

import scripts.full_20 as full


def test_any_argument_prints_help_and_exits_2(capsys):
    assert full.main(["--help"]) == 2
    assert "Takes no arguments" in capsys.readouterr().out


def test_refuses_without_recheck_or_equivalence_gate(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(full, "DATA", tmp_path)
    monkeypatch.setenv("LIVE", "1")
    assert full.main([]) == 2 and "re-check" in capsys.readouterr().out
    from studies.sandbox20 import SANDBOX_INFO
    (tmp_path / "problems_docker_check.json").write_text(json.dumps({"problems": 150, "kept": 150, "dropped": [], **SANDBOX_INFO}))
    assert full.main([]) == 2 and "equivalence" in capsys.readouterr().out
    (tmp_path / "pilot").mkdir()
    (tmp_path / "pilot" / "equivalence_summary.json").write_text(json.dumps({"gate_passed": False}))
    assert full.main([]) == 2


def write_gates(tmp_path, recheck=None, summary=None):
    from studies.sandbox20 import SANDBOX_INFO
    (tmp_path / "pilot").mkdir(exist_ok=True)
    rc = {"problems": 150, "kept": 149, "dropped": [7], **SANDBOX_INFO} | (recheck or {})
    eq = {"gate_passed": True, "verdicts": 18, "problems": [529, 176, 302], **SANDBOX_INFO} | (summary or {})
    (tmp_path / "problems_docker_check.json").write_text(json.dumps(rc))
    (tmp_path / "pilot" / "equivalence_summary.json").write_text(json.dumps(eq))


def test_gates_open_only_when_both_files_are_complete_and_from_this_image(tmp_path, monkeypatch):
    monkeypatch.setattr(full, "DATA", tmp_path)
    write_gates(tmp_path)
    ids = list(range(1, 151))
    assert full.gates_open(150, ids) is None
    for recheck, summary, word in [({"sandbox_image": "sha256:other"}, None, "image"),
                                   ({"problems": 140, "kept": 139}, None, "cover"),
                                   ({"kept": 150}, None, "cover"),
                                   (None, {"sandbox_image": "sha256:other"}, "image"),
                                   (None, {"verdicts": 17}, "incomplete"),
                                   (None, {"problems": [529, 176]}, "incomplete"),
                                   (None, {"gate_passed": False}, "not passed"),
                                   (None, {"gate_passed": "false"}, "not passed"),
                                   (None, {"problems": [1, 2, 3]}, "incomplete"),
                                   (None, {"problems": [176, 529, 302]}, "incomplete"),
                                   ({"dropped": [999], "kept": 149}, None, "drops"),
                                   ({"dropped": [7, 7], "kept": 148}, None, "drops")]:
        write_gates(tmp_path, recheck, summary)
        reason = full.gates_open(150, ids)
        assert reason and word in reason, (recheck, summary, reason)
