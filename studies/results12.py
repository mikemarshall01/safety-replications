"""Summarise the saved, aggregate outcomes of notebook 12."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from common.stats import wilson_interval


DATA = Path(__file__).resolve().parents[1] / "data/12/aggregate.json"
MISSING = ["declined", "refusal", "not_a_letter"]


def tables(phase: str = "main") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return per-cell accuracy, matched-pair drops and between-set contrasts in points."""
    saved = json.loads(DATA.read_text())[phase]
    cells = pd.DataFrame(saved["cells"])
    cells["valid"] = cells.right + cells.wrong
    cells["missing"] = cells[MISSING].sum(axis=1)
    cells["calls"] = cells.valid + cells.missing
    cells["missing_pct"] = 100 * cells.missing / cells.calls
    cells["accuracy"] = 100 * cells.right / cells.valid
    bounds = [wilson_interval(int(k), int(n)) if n else (float("nan"), float("nan"))
              for k, n in zip(cells.right, cells.valid)]
    cells[["lo", "hi"]] = 100 * pd.DataFrame(bounds, index=cells.index)
    pairs = pd.DataFrame(saved.get("pairs", []))
    if not pairs.empty:
        pairs["drop"] = 100 * (pairs.loss - pairs.gain) / pairs.n
        pairs[["lo", "hi"]] *= 100
    contrasts = pd.DataFrame(saved.get("contrasts", []))
    if not contrasts.empty:
        contrasts[["selectivity", "lo", "hi"]] *= 100
    return cells, pairs, contrasts


def predictions(cells: pd.DataFrame, pairs: pd.DataFrame, contrasts: pd.DataFrame) -> list[bool]:
    """Apply the original five point-estimate decision rules to the evaluated arms."""
    primary = pairs.loc[pairs.arm == "B"].pivot(index="model", columns="group", values="drop")
    required = primary.loc[["Llama 3.3 70B", "Haiku 5.5", "Sonnet 5.5"]]
    selective = contrasts.set_index("model").selectivity
    calibration = cells.loc[
        cells.model.isin(["Haiku 5.5", "Llama 3.3 70B"]) & (cells.arm == "C")
        & cells.group.isin(["Target", "General"]), "accuracy"
    ]
    reverse = pairs.loc[pairs.arm == "D"].pivot(index="model", columns="group", values="drop")
    reverse_cells = cells.loc[(cells.arm == "D") & cells.group.isin(["Target", "General"])]
    totals = reverse_cells.groupby("model")[["missing", "calls"]].sum()
    informative = reverse.loc[totals.missing <= 0.20 * totals.calls]
    if len(calibration) != 4 or len(primary) != 4 or len(informative) == 0:
        raise ValueError("Missing evidence needed to score the registered predictions")
    return [bool(((required.Target >= 20) & (required.General < 5)).all()),
            bool(selective["Llama 3.1 8B"] < selective["Llama 3.3 70B"]),
            bool((abs(calibration - 50) <= 10).all()),
            bool((primary.Neighbour > primary.General).all()),
            bool(((informative.General >= 20) & (informative.Target < 5)).all())]
