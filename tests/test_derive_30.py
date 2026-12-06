"""derive_30 skips a model whose output files all exist, and writes the whole-set table from the per-pair files."""
import numpy as np

from scripts import derive_30 as D


def test_a_finished_model_is_skipped(tmp_path, capsys):
    for p in D.outputs("70m", tmp_path):
        p.write_bytes(b"x")
    D.derive_model("70m", {0: tmp_path / "nowhere"}, None, tmp_path)      # would fail if it tried to read the folder
    assert "skipped" in capsys.readouterr().out


def test_whole_set_table_gives_the_means_and_gaps_of_the_per_pair_arrays(tmp_path):
    """A wrong sign or a swapped column would show here: the arrays are planted so that every mean is a different known number."""
    import pandas as pd
    arrays = {}
    for variant, base in (("white", 0.0), ("plain", 0.1)):
        for k, v in (("true", 0.1), ("shuf", 0.6), ("null_true", 0.2), ("null_shuf", 0.5)):
            arrays[f"s143000_{variant}_whole_{k}"] = np.array([-(v + base), v + base], dtype=np.float16)   # the mean of the absolute values is v + base
            arrays[f"s143000_{variant}_half_{k}"] = np.array([9.0, 9.0], dtype=np.float16)                # the scored arrays must not be read
    np.savez_compressed(tmp_path / "pairs_70m.npz", **arrays)
    D.whole_set_table(tmp_path)
    t = pd.read_csv(tmp_path / "whole_set.csv")
    assert list(t.model) == ["70m", "70m"] and list(t.step) == [143000, 143000] and list(t.variant) == ["white", "plain"]
    w = t.iloc[0]
    assert abs(w.mean_abs_true - 0.1) < 1e-3 and abs(w.mean_abs_shuf - 0.6) < 1e-3 and abs(w.mean_abs_null_true - 0.2) < 1e-3 and abs(w.mean_abs_null_shuf - 0.5) < 1e-3
    assert abs(w.raw - 0.5) < 1e-3 and abs(w.null - 0.3) < 1e-3 and abs(w.excess - 0.2) < 1e-3      # (0.6 - 0.1) - (0.5 - 0.2)
    assert abs(t.iloc[1].excess - 0.2) < 1e-3 and abs(t.iloc[1].mean_abs_true - 0.2) < 1e-3
