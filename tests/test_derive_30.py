"""derive_30 skips a model whose output files all exist."""
import numpy as np

from scripts import derive_30 as D


def test_a_finished_model_is_skipped(tmp_path, capsys):
    for p in D.outputs("70m", tmp_path):
        p.write_bytes(b"x")
    D.derive_model("70m", {0: tmp_path / "nowhere"}, None, tmp_path)      # would fail if it tried to read the folder
    assert "skipped" in capsys.readouterr().out
