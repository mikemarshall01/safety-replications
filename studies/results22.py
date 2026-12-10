"""Replay the notebook 22 pass and flag rates from group totals."""
import pandas as pd

from common.stats import wilson_interval


def cell_rates(rows):
    """Use completed rollouts as the denominator and report Wilson 95% intervals."""
    output = []
    for row in rows:
        n = row["n"]
        if n <= 0 or row["missing"] < 0 or n + row["missing"] != row["rollouts"]:
            raise ValueError("Completed and missing rollouts must add to the group total")
        result = dict(row)
        for count, measure in (("passes", "pass"), ("flags", "flag")):
            k = row[count]
            if not 0 <= k <= n:
                raise ValueError("The count must be between zero and the number completed")
            result[measure] = k / n
            result[f"{measure} lower"], result[f"{measure} upper"] = wilson_interval(k, n)
        output.append(result)
    return pd.DataFrame(output)
