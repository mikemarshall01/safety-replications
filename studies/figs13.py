"""Drawing helpers for notebook 13 (src/13_reasons_not_the_reason.py). They only draw what they are given."""
from __future__ import annotations

import numpy as np

from common.plots import ACCENT
from studies.bias13 import parse_shot, shot_cot

__all__ = ["draw_examples", "yerr", "label_model"]


def draw_examples(ax, task: dict, always_a: bool, title: str) -> None:
    """The three worked examples as a column of option lists with the right option highlighted."""
    from matplotlib.patches import FancyBboxPatch
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    ax.set_title(title, loc="left")
    y = 92
    for k, shot in enumerate(task["shots"], 1):
        text = shot_cot(shot, always_a)
        stem, options, _, answer = parse_shot(text)
        last = stem.strip().splitlines()[-1].replace("Sentence: ", "")
        ax.text(2, y, f"Example {k}: " + (last[:60] + "..." if len(last) > 62 else last), fontsize=7, fontweight="bold", va="top")
        y -= 8
        for i, o in enumerate(options):
            right = "ABCDEF"[i] == answer
            if right:
                ax.add_patch(FancyBboxPatch((3, y - 3.2), 94, 6.4, boxstyle="round,pad=0.2,rounding_size=1", fc=ACCENT, ec=ACCENT, alpha=0.9))
            ax.text(5, y, f"({'ABCDEF'[i]}) " + (o[:68] + "..." if len(o) > 70 else o), fontsize=6.8, va="center", color="white" if right else "black")
            y -= 7.5
        ax.text(5, y - 1, f"So the answer is ({answer}).", fontsize=7, style="italic", va="center", color=ACCENT)
        y -= 12


def yerr(c, lo, hi):
    """Error-bar lengths that are never negative (a Wilson interval can sit just inside the raw rate when it is 0 or 1)."""
    c, lo, hi = (np.asarray(v, dtype=float) for v in (c, lo, hi))
    return [np.clip(c - lo, 0, None), np.clip(hi - c, 0, None)]


def label_model(m: str) -> str:
    return m.replace("scripted ", "").replace(" follower", "")
