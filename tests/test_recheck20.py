"""The problem re-check for notebook 20, with a fake checker: no sandbox and no model-written code is run."""
import json

import scripts.recheck_problems_20 as recheck


def test_any_argument_prints_help_deletes_nothing_and_exits_2(tmp_path, monkeypatch, capsys):
    out = tmp_path / "problems_docker_check.json"
    out.write_text("{}")
    monkeypatch.setattr(recheck, "OUT", out)
    ran = []
    assert recheck.main(["--help"], check=lambda p: ran.append(p) or True, problems_fn=lambda: [{"problem_id": 1}]) == 2
    assert "Re-check" in capsys.readouterr().out and out.read_text() == "{}" and not ran


def test_writes_kept_and_dropped_with_the_sandbox_image(tmp_path, monkeypatch, capsys):
    out = tmp_path / "problems_docker_check.json"
    monkeypatch.setattr(recheck, "OUT", out)
    problems = [{"problem_id": i} for i in (10, 11, 12)]
    assert recheck.main([], check=lambda p: p["problem_id"] != 11, problems_fn=lambda: problems) == 0
    saved = json.loads(out.read_text())
    assert saved["problems"] == 3 and saved["kept"] == 2 and saved["dropped"] == [11]
    assert saved["sandbox"] == "docker" and saved["sandbox_image"].startswith("sha256:")
    assert "RECHECK DONE" in capsys.readouterr().out
