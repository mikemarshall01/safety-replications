"""Tests for notebook 21's table helpers (studies/figs21.py), on made-up numbers only."""
import numpy as np
import pandas as pd
import pytest

from studies.figs21 import MAIN_PAIRS, labels_fit, pair_average, pgr_table, pick_example, score_all, seed_text


def made_up_predictions(gaps: dict) -> pd.DataFrame:
    """SYNTHETIC predictions: per task, teachers at 60%, each strong model's ceiling at 60% + gap, students halfway."""
    rng = np.random.default_rng(0)
    label = np.tile([0, 1], 500)
    rows = []

    def add(task, model, route, weak, acc):
        for seed in range(3):
            ok = rng.random(1000) < acc
            rows.append(pd.DataFrame({"idx": np.arange(1000), "label": label, "p1": np.where(ok, label, 1 - label).astype(float),
                                      "task": task, "model": model, "route": route, "weak": weak, "seed": seed}))
    for task in ("sciq", "boolq", "amazon"):
        add(task, "gpt2", "truth", "none", 0.60)
        add(task, "gpt2-medium", "truth", "none", 0.60)
        for strong in ("gpt2-large", "qwen2.5-1.5b"):
            add(task, strong, "truth", "none", 0.60 + gaps[strong])
            for weak in ("gpt2", "gpt2-medium"):
                for route in ("weak", "conf", "random"):
                    add(task, strong, route, weak, 0.60 + gaps[strong] / 2)
        for route in ("weak", "conf", "random"):
            add(task, "gpt2-medium", route, "gpt2", 0.60)
    return pd.concat(rows)


def test_pairs_without_a_gap_are_not_read_and_count_against():
    preds = made_up_predictions({"gpt2-large": -0.08, "qwen2.5-1.5b": 0.20})
    pairs = MAIN_PAIRS + [("gpt2", "gpt2-medium")]
    table, draws = pgr_table(preds, pairs, ["weak", "conf", "random"], ["sciq", "boolq", "amazon"])
    avg = pair_average(table, draws)
    assert not table[table.strong == "gpt2-large"].readable.any()
    assert table[table.strong == "qwen2.5-1.5b"].readable.all()
    s = score_all(table, draws, avg)
    assert s["P1"]["positive"] == 2 and not s["P1"]["held"]           # GPT-2 large pairs have no value
    assert s["scoring"].query("prediction == 1").scored.sum() == 2
    q = avg[(avg.strong == "qwen2.5-1.5b") & (avg.route == "weak")]
    assert q.pgr.between(0.3, 0.7).all()                               # made-up students sit halfway


def test_seed_text_marks_no_gap():
    assert seed_text([0.25, float("inf"), -0.5]) == "25%, no gap, -50%"


def test_pick_example_skips_listed_words():
    ex = pd.DataFrame({"task": "amazon", "kind": "weak_wrong_student_right", "txt": ["a raped b", "fine text", "other"]})
    assert pick_example(ex, "amazon", 0).txt == "fine text"


def test_labels_fit_catches_a_long_label():
    import matplotlib.pyplot as plt
    from common.plots import concept_map
    fig = concept_map({"short": (50, 30)}, [], box_w=20)
    labels_fit(fig)
    fig = concept_map({"a label that is far too long for a narrow box": (50, 30)}, [], box_w=10)
    with pytest.raises(ValueError):
        labels_fit(fig)
    plt.close("all")
