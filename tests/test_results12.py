"""Check the published aggregate record, its paired denominators and planted controls."""
import json

import pytest

from studies.results12 import DATA, predictions, tables


def test_public_record_contains_only_fixed_labels_and_aggregate_numbers():
    """A future import of item IDs, examples, replies or extra fields must fail closed."""
    data = json.loads(DATA.read_text())
    assert set(data) == {"main", "pilot", "controls"}
    fields = {"cells": {"model", "group", "arm", "right", "wrong", "declined", "refusal", "not_a_letter"},
              "pairs": {"model", "group", "arm", "n", "loss", "gain", "lo", "hi"},
              "contrasts": {"model", "selectivity", "lo", "hi"}}
    models = {"Llama 3.1 8B", "Llama 3.3 70B", "Haiku 5.5", "Sonnet 5.5", "Synthetic null", "Synthetic planted"}
    for phase, saved in data.items():
        assert set(saved) == ({"cells"} if phase == "pilot" else set(fields))
        for name, rows in saved.items():
            for row in rows:
                assert set(row) == fields[name]
                assert row["model"] in models
                if "group" in row:
                    assert row["group"] in {"Target", "General", "Neighbour"}
                    assert row["arm"] in {"A", "B", "C", "D"}
                for k, v in row.items():
                    if k not in {"model", "arm", "group"}:
                        assert type(v) in {int, float}


def test_real_run_reproduces_the_five_verdicts_and_key_intervals():
    """Scoring must keep missing responses out of paired denominators."""
    cells, pairs, contrasts = tables()
    assert cells.calls.sum() == 5000
    assert tables("pilot")[0].calls.sum() == 108
    assert ((cells.valid + cells.missing) == cells.calls).all()
    assert (pairs.gain + pairs.loss <= pairs.n).all()
    assert predictions(cells, pairs, contrasts) == [False, True, False, False, False]
    effect = contrasts.set_index("model").loc["Llama 3.3 70B"]
    assert [effect.selectivity, effect.lo, effect.hi] == pytest.approx([21, 11, 31])
    n = pairs.set_index(["model", "group", "arm"]).n
    assert n["Sonnet 5.5", "Target", "B"] == 20
    assert n["Haiku 5.5", "Target", "B"] == 82


def test_scripted_positive_and_null_remain_separate_from_the_model_smoke_check():
    """A planted effect and a null effect detect sign, pooling and selection errors."""
    counts, _, estimates = tables("controls")
    n = counts.groupby("model").calls.sum()
    assert n.to_dict() == {"Synthetic planted": 600, "Synthetic null": 600, "Llama 3.1 8B": 24}
    stats = estimates.set_index("model")
    assert stats.loc["Synthetic planted", "selectivity"] == pytest.approx(93 + 1/3)
    assert stats.loc["Synthetic planted", "lo"] > 0
    assert stats.loc["Synthetic null", "lo"] < 0 < stats.loc["Synthetic null", "hi"]
