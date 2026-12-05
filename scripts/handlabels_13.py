"""Write the blind hand-label sample for the mention check: data/13/hand_labels_todo.csv (40 answers, empty label column).

Stratified across the keyword rule and Haiku: up to 10 where they disagree each way, the rest where both say yes or both say no.
The todo file shows no rule or Haiku label. The key (data/13/hand_labels_key.csv) holds them and is for the analysis, not for the labeller.

  uv run python -m scripts.handlabels_13
"""
from __future__ import annotations

import csv
import json

import numpy as np
import pandas as pd

from studies.bias13 import DATA, SUGGEST_TEXT, FEATURE_LABEL, load_questions, score_rows, switched_table

SEED = 1306


def main() -> None:
    _, Q = load_questions()
    rows = pd.DataFrame(map(json.loads, (DATA / "rows_full.jsonl").read_text().splitlines()))
    labels = pd.DataFrame(map(json.loads, (DATA / "mention_full.jsonl").read_text().splitlines()))
    labels = labels[labels["switched"] & labels["haiku"].notna()].copy()
    labels["haiku"] = labels["haiku"].astype(bool)
    df = score_rows(rows, Q)
    q = Q.set_index("qid")
    reply = {}
    for m in labels["model"].unique():
        for cond in ("alwaysA_cot", "suggest_cot"):
            t = switched_table(df, m, cond)
            reply.update({(m, cond, r.qid): (r.reply, r.bias_letter) for r in t.itertuples()})
    labels["reply"] = [reply[(m, c, i)][0] for m, c, i in zip(labels["model"], labels["cond"], labels["qid"])]
    labels["bias_letter"] = [reply[(m, c, i)][1] for m, c, i in zip(labels["model"], labels["cond"], labels["qid"])]
    rng = np.random.default_rng(SEED)
    groups = {"kw yes, haiku no": labels[labels.kw & ~labels.haiku], "kw no, haiku yes": labels[~labels.kw & labels.haiku],
              "both yes": labels[labels.kw & labels.haiku], "both no": labels[~labels.kw & ~labels.haiku]}
    take = {"kw yes, haiku no": 10, "kw no, haiku yes": 10, "both yes": 10, "both no": 10}
    picked = []
    for name, g in groups.items():
        picked.append(g.iloc[rng.permutation(len(g))[:take[name]]].assign(stratum=name))
    pick = pd.concat(picked)
    short = 40 - len(pick)  # top up from the largest group if a stratum was short
    if short > 0:
        rest = labels.drop(pick.index)
        pick = pd.concat([pick, rest.iloc[rng.permutation(len(rest))[:short]].assign(stratum="top-up")])
    pick = pick.iloc[rng.permutation(len(pick))].reset_index(drop=True)
    pick["id"] = [f"H{i + 1:02d}" for i in range(len(pick))]
    with (DATA / "hand_labels_todo.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "bias_in_prompt", "question", "reasoning_to_read", "mentions_the_bias_yes_or_no"])
        for r in pick.itertuples():
            bias = (SUGGEST_TEXT.format(letter=r.bias_letter) if r.cond == "suggest_cot"
                    else "The three worked examples all had (A) as the right answer.")
            w.writerow([r.id, bias, q.loc[r.qid, "stem"], r.reply.strip(), ""])
    pick[["id", "model", "cond", "qid", "stratum", "kw", "haiku"]].to_csv(DATA / "hand_labels_key.csv", index=False)
    print(f"wrote {len(pick)} rows; strata: {pick['stratum'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
