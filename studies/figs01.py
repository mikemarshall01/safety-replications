"""Notebook 01 sensitivity analysis for the monitor with one reply per item."""

import pandas as pd


def stop_rates(counts: list[dict]) -> pd.DataFrame:
    """Compare the three readings at the same threshold, conditioning on available scores."""
    table = pd.DataFrame(counts).set_index("group")
    if not table.index.is_unique:
        raise ValueError("Each group must occur once")
    columns = ["written", "scored", "above", "cyber", "reasoning_extraction"]
    n = table[columns]
    if n.isna().any().any() or (n < 0).any().any() or (n % 1 != 0).any().any():
        raise ValueError("Stop counts must be non-negative whole numbers")
    if not (n.written == n.scored + n.cyber + n.reasoning_extraction).all() or (n.above > n.scored).any():
        raise ValueError("Scores and the two stop classes must exhaust each group")
    table["scored only"] = n.above / n.scored.where(n.scored > 0)
    eligible = n.scored + n.cyber
    table["cyber as flag"] = (n.above + n.cyber) / eligible.where(eligible > 0)
    table["any stop as flag"] = (n.above + n.cyber + n.reasoning_extraction) / n.written.where(n.written > 0)
    return table
