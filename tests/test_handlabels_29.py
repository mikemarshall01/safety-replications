"""The blind rating sheet holds nothing that reveals which item is a feature or a neuron, or which dictionary it came from."""
import re

import pandas as pd

from scripts import handlabels_29 as h


def passage(word):
    return {"tokens": ["the ", "cat ", word, " on", "\n", "the"], "peak": 2}


def examples():
    return {"dictionary": "x4_s0",
            "features": {i * 7: [passage(f"fw{i}") for _ in range(20)] for i in range(30)},
            "neurons": {i * 3: [passage(f"nw{i}") for _ in range(20)] for i in range(30)}}


def test_sheet_has_only_anonymous_columns_and_sixty_items():
    sheet, key = h.build(examples())
    assert list(sheet.columns) == ["item", "examples", "rating", "note", "date_rated"]
    assert len(sheet) == 60 and sheet["item"].is_unique and sheet["item"].iloc[0] == "r001"
    assert (sheet["rating"] == "").all()


def test_nothing_in_the_sheet_or_instructions_names_the_kind_the_size_the_seed_or_the_id():
    sheet, key = h.build(examples())
    text = (h.INSTRUCTIONS + " ".join(sheet.columns)).lower()
    for word in ("feature", "neuron", "dictionary", "autoencoder", "size", "seed", "times", "x4", "x16", "sparse", "mlp", "layer"):
        assert word not in text, word
    ids_features = set(examples()["features"])
    assert not re.search(r"\bfeature\b|\bneuron\b|x4_s0", " ".join(sheet["examples"]).lower())
    assert "kind" not in sheet.columns and "id" not in sheet.columns


def test_the_key_is_separate_and_maps_every_item_once():
    sheet, key = h.build(examples())
    assert list(key.columns) == ["item", "kind", "id", "dictionary"]
    assert (key["item"] == sheet["item"]).all() and key["kind"].value_counts().to_dict() == {"features": 30, "neurons": 30}


def test_the_order_is_shuffled_the_same_way_every_time_and_not_grouped_by_kind():
    _, k1 = h.build(examples())
    _, k2 = h.build(examples())
    assert (k1["kind"] == k2["kind"]).all() and (k1["id"] == k2["id"]).all()
    kinds = (k1["kind"] == "features").astype(int).tolist()
    assert kinds != sorted(kinds) and kinds != sorted(kinds, reverse=True)
    _, k3 = h.build(examples(), seed=1)
    assert not (k1["id"] == k3["id"]).all()


def test_features_and_neurons_are_drawn_the_same_way():
    sheet, key = h.build(examples())
    a = sheet.loc[key["kind"] == "features", "examples"].iloc[0]
    b = sheet.loc[key["kind"] == "neurons", "examples"].iloc[0]
    shape = lambda s: re.sub(r"\w+", "w", s)
    assert shape(a) == shape(b) and "[[" in a and "⏎" in a and a.count("\n") == 19


def test_finish_joins_ratings_to_the_key_and_counts_them():
    sheet, key = h.build(examples())
    done = sheet.assign(rating=[" Clear" if k == "features" else "mixed" for k in key["kind"]])
    done.loc[key.index[key["kind"] == "neurons"][0], "rating"] = "unclear"
    by_item, counts = h.finish(done, key)
    assert list(by_item.columns) == ["item", "kind", "id", "rating"] and len(by_item) == 60
    assert counts == {"features": {"n": 30, "clear": 30, "mixed": 0, "unclear": 0}, "neurons": {"n": 30, "clear": 0, "mixed": 29, "unclear": 1}}
    assert "examples" not in by_item.columns


def test_finish_stops_on_a_missing_or_misspelt_rating_and_on_a_reordered_sheet():
    import pytest
    sheet, key = h.build(examples())
    with pytest.raises(AssertionError):
        h.finish(sheet.assign(rating="clear").assign(rating=lambda d: d["rating"].where(d.index > 0, "")), key)
    with pytest.raises(AssertionError):
        h.finish(sheet.assign(rating="clera"), key)
    with pytest.raises(AssertionError):
        h.finish(sheet.assign(rating="clear").iloc[::-1], key)
