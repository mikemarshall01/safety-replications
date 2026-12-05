"""Notebook 19: a crash in the payload is reported as one SR_ERROR line (the controller keeps only SR_ lines)."""
import pytest

pytest.importorskip("torch")
from scripts import train_19 as t


def test_a_crash_is_reported_as_one_short_status_line(monkeypatch, capsys, tmp_path):
    def boom(args):
        raise RuntimeError("CUDA out of memory.\nTried to allocate " + "x" * 400)
    monkeypatch.setattr(t, "run_units", boom)
    assert t.main(["--out", str(tmp_path / "o"), "--data", str(tmp_path)]) == 1
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("SR_ERROR")]
    assert len(lines) == 1 and lines[0].startswith("SR_ERROR RuntimeError: CUDA out of memory. Tried to allocate x")
    assert len(lines[0]) <= len("SR_ERROR RuntimeError: ") + 200


def test_error_line_has_no_newline_and_is_capped():
    s = t.error_line(ValueError("a\n b\t c" * 100))
    assert "\n" not in s and s.startswith("SR_ERROR ValueError: a b c") and len(s) == len("SR_ERROR ValueError: ") + 200
