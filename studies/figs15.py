"""Drawing and reading helpers for notebook 15 (Grokking). They only read the saved tables in data/15; nothing here trains."""

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

from common.plots import ACCENT, INK, MUTED, SERIES, before_after, new_fig, series_style, takeaway_title
from studies.fourier_15 import fourier_basis

DATA = Path(__file__).resolve().parents[1] / "data/15"
P, N_PAIRS = 113, 113 * 113
CHANCE_LOSS = float(np.log(P))  # loss of a uniform guess over 113 answers
T_MEM_ACC, T95_ACC, B_ACC, GROK_GAP = 0.99, 0.95, 0.20, 2_000  # the pre-registered definitions
RUN_LABEL = {"s0": "seed s0", "s1": "seed s1", "s2": "seed s2", "nowd": "no weight decay", "frac60": "60% of data", "shuffled": "shuffled answers"}
RUN_STYLE = {"s0": 0, "s1": 1, "s2": 2, "nowd": 3, "frac60": 1, "shuffled": 2}


def clock_points(n: int, r: float = 1.0):
    """(x, y) of hour h on an n-hour clock face, hour 0 at the top, moving clockwise."""
    ang = np.pi / 2 - 2 * np.pi * np.arange(n) / n
    return r * np.cos(ang), r * np.sin(ang)


def box(ax, x, y, w, h, text, fc="#F1EFE8", fg=INK, fs=7.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec="#8A857B", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=fg, linespacing=1.25)


def arrow(ax, p0, p1):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=11, color=MUTED, lw=1.2))


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def load_run(name: str, folder: Path = DATA) -> dict:
    """Load one run's saved files (curves, progress table, embeddings, meta) and print what was loaded."""
    paths = {k: folder / f"{name}_{k}" for k in ("curves.csv.gz", "progress.csv.gz", "embeddings.npz", "meta.json")}
    missing = [p.name for p in paths.values() if not p.exists()]
    assert not missing, f"missing {missing}: run scripts/train_15.py (BUILD_CACHE is not enough, it never trains)"
    run = {"name": name, "curves": pd.read_csv(paths["curves.csv.gz"]), "prog": pd.read_csv(paths["progress.csv.gz"]),
           "emb": dict(np.load(paths["embeddings.npz"])), "meta": json.loads(paths["meta.json"].read_text())}
    print(f"loaded {name}: {len(run['curves'])} curve rows, {len(run['prog'])} checkpoints, sha256 {file_hash(paths['progress.csv.gz'])} (progress table)")
    return run


def fw_cols(prog: pd.DataFrame) -> list[str]:
    return [c for c in prog.columns if c.startswith("fw_")]


def line_style(i: int) -> dict:
    s = series_style(i)
    return {"color": s["color"], "ls": s["ls"], "marker": ""}


def find_events(R: dict) -> dict:
    """Key moments from the saved tables: t_mem, t95, A (lowest excluded loss), B (test accuracy reaches 20%), and the gap."""
    c, g = R["curves"], R["prog"]
    mem = c.epoch[c.train_acc >= T_MEM_ACC]
    t_mem = int(mem.iloc[0]) if len(mem) else None
    stays = (c.test_acc >= T95_ACC).astype(int)[::-1].cummin()[::-1].astype(bool)
    t95 = int(c.epoch[stays].iloc[0]) if stays.any() else None
    b = c.epoch[c.test_acc >= B_ACC]
    return {"t_mem": t_mem, "t95": t95, "A": int(g.epoch.iloc[int(g.excluded_loss.argmin())]), "B": int(b.iloc[0]) if len(b) else None,
            "gap": (t95 - t_mem) if (t95 is not None and t_mem is not None) else None}


def shade_phases(ax, ev: dict, xmax: float) -> None:
    """Shade memorising, circuit formation and cleanup (needs a run that groks)."""
    if None in (ev["A"], ev["B"], ev["t95"]) or not ev["A"] < ev["B"] < ev["t95"]:
        return
    edges = [1, ev["A"] + 1, ev["B"] + 1, ev["t95"] + 1]
    for (lo, hi), col, lab in zip(zip(edges[:-1], edges[1:]), (SERIES[0], SERIES[2], SERIES[3]), ("memorising", "circuit forming", "cleanup")):
        ax.axvspan(lo, hi, color=col, alpha=0.10, lw=0, label=lab)


def log_marks(n: int, k: int = 9) -> list[int]:
    """Row positions of k markers spread evenly on a log epoch axis, so a curve with many rows keeps a few markers."""
    return sorted({int(round(x)) for x in np.geomspace(1, n - 1, k)})


def fmt_epoch(e) -> str:
    return "never" if e is None else f"{int(e):,}"


def plot_loss(R: dict, sentence: str):
    ev, c = find_events(R), R["curves"]
    fig, ax = new_fig("full")
    x = c.epoch + 1
    ax.plot(x, c.train_loss, label="train loss", **line_style(0)); ax.plot(x, c.test_loss, label="test loss", **line_style(1))
    ax.axhline(CHANCE_LOSS, color=MUTED, lw=0.8, ls=":"); ax.text(1.2, CHANCE_LOSS * 1.15, "random guess", fontsize=7, color=MUTED)
    shade_phases(ax, ev, x.max())
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("epoch (log scale)"); ax.set_ylabel("loss (log scale; lower is better)")
    if ev["t_mem"] is not None:
        ax.axvline(ev["t_mem"] + 1, color=SERIES[0], lw=0.8, ls=":")
        ax.text(ev["t_mem"] + 1, 0.30, f" memorised\n at {fmt_epoch(ev['t_mem'])}", transform=ax.get_xaxis_transform(), fontsize=7, ha="right", va="center",
                bbox=dict(fc="white", ec="none", pad=0.8))
    if ev["t95"] is not None:
        ax.axvline(ev["t95"] + 1, color=SERIES[1], lw=0.8, ls=":")
        ax.text(ev["t95"] + 1, 0.30, f" understood\n at {fmt_epoch(ev['t95'])}", transform=ax.get_xaxis_transform(), fontsize=7, ha="left", va="center",
                bbox=dict(fc="white", ec="none", pad=0.8))
    ax.legend(loc="lower left", fontsize=7, ncol=1)
    takeaway_title(ax, sentence)
    return fig


BWO = LinearSegmentedColormap.from_list("blue_white_orange", ["#0072B2", "#FFFFFF", "#E69F00"])  # Okabe-Ito blue and orange


def plot_embedding(R: dict, which: str, vmax: float, sentence: str, note: str):
    W, keys = R["emb"][f"W_E_{which}"], [int(k) for k in R["emb"]["key_freqs"]]
    p, d = W.shape
    F = fourier_basis(p) @ W
    fig, (a, b) = new_fig("full", ncols=2, gridspec_kw={"width_ratios": [1.0, 1.0]})
    kw = dict(cmap=BWO, vmin=-vmax, vmax=vmax, aspect="auto", interpolation="nearest")
    a.imshow(W.T, **kw); a.grid(False); a.set_xlabel("token: the number 0 to %d" % (p - 1)); a.set_ylabel("embedding dimension")
    a.set_title("the table itself", fontsize=8.5)
    a.text(0.02, 0.97, note, transform=a.transAxes, fontsize=6.8, va="top", bbox=dict(fc="white", ec="#8A857B", pad=2))
    b.imshow(F.T, **kw); b.grid(False); b.set_title("after the Fourier transform", fontsize=8.5, pad=14)
    b.set_xlabel("frequency (sin and cos columns)")
    ticks = [f for f in range(10, p // 2 + 1, 10)]
    b.set_xticks([2 * f - 0.5 for f in ticks], [str(f) for f in ticks])
    for k in keys:
        b.add_patch(Rectangle((2 * k - 1.5, -0.5), 2, d, fill=False, ec="black", lw=1.1))
        b.text(2 * k - 0.5, -2.0, str(k), ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    b.text(0.02, 0.97, "boxes: the key frequencies\n(from the final model)", transform=b.transAxes, fontsize=6.8, ha="left", va="top",
           bbox=dict(fc="white", ec="#8A857B", pad=2))
    fig.suptitle(sentence, x=0.01, ha="left", fontweight="bold", fontsize=9.5)
    return fig


def plot_fourier_before_after(R: dict, sentence: str):
    g, keys, emb = R["prog"], [int(k) for k in R["emb"]["key_freqs"]], R["emb"]
    cols = fw_cols(g)
    fb = g[g.epoch == int(emb["epoch_before"])][cols].iloc[0].to_numpy()
    fa = g.iloc[-1][cols].to_numpy()
    ymax = 1.08 * max(fb.max(), fa.max())

    def draw(ax, fw, label):
        ks = np.arange(1, len(fw) + 1)
        ax.bar(ks, fw, color=["#0F5E5A" if k in keys else "#B9B4A8" for k in ks], hatch=None)
        for k in keys:
            ax.bar(k, fw[k - 1], color="none", edgecolor="black", hatch="///", lw=0.5)
        ax.set_ylim(0, ymax); ax.set_xlabel("frequency (waves across the 113 numbers)"); ax.set_ylabel("Fourier weight")
        ax.text(0.98, 0.95, f"{label}\nkey frequencies hold {100 * fw[np.array(keys) - 1].dot(fw[np.array(keys) - 1]) / fw.dot(fw):.0f}% of the weight",
                transform=ax.transAxes, ha="right", va="top", fontsize=7, bbox=dict(fc="white", ec="none", pad=1))

    return before_after(lambda ax: draw(ax, fb, f"epoch {int(emb['epoch_before']):,}, just memorised"), lambda ax: draw(ax, fa, f"epoch {int(g.epoch.iloc[-1]):,}, the end"),
                        "before: just memorised", "after: the end of training", sentence)


def plot_progress(R: dict, sentence: str):
    ev, g = find_events(R), R["prog"]
    g = g[g.epoch > 0]
    fig, ax = new_fig("full")
    for i, (col, lab) in enumerate((("train_loss", "train loss"), ("test_loss", "test loss"), ("restricted_loss", "restricted loss (test pairs, key part only)"),
                                    ("excluded_loss", "excluded loss (train pairs, key part removed)"))):
        ax.plot(g.epoch, g[col].clip(lower=1e-8), label=lab, markevery=12, ms=4, **series_style(i))
    shade_phases(ax, ev, g.epoch.max())
    ax.axhline(CHANCE_LOSS, color=MUTED, lw=0.8, ls=":")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("epoch (log scale)"); ax.set_ylabel("loss (log scale)"); ax.set_xlim(80, 3e4)
    ax.legend(loc="lower left", fontsize=6.5, ncol=2, bbox_to_anchor=(0.0, -0.02))
    takeaway_title(ax, sentence)
    return fig


def plot_attention(R: dict, sentence: str):
    def draw(ax, A):
        im = ax.imshow(A, cmap="Blues", vmin=0, vmax=1, aspect="auto"); ax.grid(False)
        ax.set_xticks([0, 1, 2], ["a", "b", "="]); ax.set_yticks(range(A.shape[0]), [f"head {h + 1}" for h in range(A.shape[0])])
        ax.set_xlabel("token being looked at")
        for h in range(A.shape[0]):
            for t in range(3):
                ax.text(t, h, f"{A[h, t]:.2f}", ha="center", va="center", fontsize=7.5, color="white" if A[h, t] > 0.55 else INK)
            for t in np.flatnonzero(A[h] >= A[h].max() - 0.02):  # box the strongest cell, or both when they tie
                ax.add_patch(Rectangle((t - 0.5, h - 0.5), 1, 1, fill=False, ec=SERIES[1], lw=2))
    e = R["emb"]
    return before_after(lambda ax: draw(ax, e["attn_before"]), lambda ax: draw(ax, e["attn_after"]),
                        f"before: epoch {int(e['epoch_before']):,}", f"after: epoch {int(e['epoch_after']):,}", sentence)


def plot_fw_by_epoch(R: dict, sentence: str):
    g, keys = R["prog"], [int(k) for k in R["emb"]["key_freqs"]]
    fw = g[fw_cols(g)].to_numpy().T
    fig, ax = new_fig("full")
    im = ax.imshow(fw, origin="lower", aspect="auto", cmap="viridis", extent=(g.epoch.min() - 50, g.epoch.max() + 50, 0.5, fw.shape[0] + 0.5))
    ax.grid(False); ax.set_xlabel("epoch"); ax.set_ylabel("frequency (the key ones are labelled)")
    ax.set_yticks(keys, [str(k) for k in keys])
    for k in keys:
        ax.axhline(k, color="white", lw=0.4, ls=":", alpha=0.7)
    fig.colorbar(im, ax=ax, label="Fourier weight", shrink=0.9, pad=0.02)
    takeaway_title(ax, sentence)
    return fig


def plot_clock_hands(R: dict, example: int = 0):
    e = R["emb"]
    a_, b_ = [int(v) for v in e["examples"][example]]
    keys = [int(k) for k in e["key_freqs"]]
    fw_final = R["prog"].iloc[-1][fw_cols(R["prog"])].to_numpy()
    show = sorted(sorted(keys, key=lambda k: -fw_final[k - 1])[:2])
    fig = plt.figure(figsize=(7.0, 3.6), layout="constrained")
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.9])
    c = (a_ + b_) % P
    for r, k in enumerate(show):
        for col, (title, hands) in enumerate(((f"a = {a_}", [(a_, SERIES[0])]), (f"b = {b_}", [(b_, SERIES[2])]),
                                              (f"turn a, then b", [(a_, SERIES[0] + "55"), (b_, SERIES[2] + "55"), (a_ + b_, SERIES[1])]))):
            ax = fig.add_subplot(gs[r, col]); ax.set_aspect("equal"); ax.set_axis_off(); ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.35, 1.5)
            ax.add_patch(Circle((0, 0), 1, fill=False, ec="#8A857B", lw=1))
            for v, colr in hands:
                th = np.pi / 2 - 2 * np.pi * k * v / P
                ax.add_patch(FancyArrowPatch((0, 0), (0.92 * np.cos(th), 0.92 * np.sin(th)), arrowstyle="-|>", mutation_scale=10, color=colr, lw=2))
            ax.set_title(title if r == 0 else "", fontsize=7.5)
            if col == 0:
                ax.text(-1.5, -1.3, f"frequency {k}", fontsize=7, fontweight="bold", ha="left")
    ax = fig.add_subplot(gs[:, 3])
    score = sum(np.cos(2 * np.pi * k * (a_ + b_ - np.arange(P)) / P) for k in keys)
    model = e["example_logits_after"][example]
    model = (model - model.mean()) / model.std() * score.std() + score.mean()
    ax.plot(np.arange(P), score, label="rule: add cosines of all key frequencies", **line_style(0)); ax.plot(np.arange(P), model, label="trained model (rescaled)", lw=1.1, alpha=0.9, **{k: v for k, v in line_style(1).items()})
    ax.axvline(c, color=MUTED, lw=0.8, ls=":"); ax.annotate(f"answer {c}", (c, score.max()), xytext=(c + 6, score.max() * 1.02), fontsize=7)
    ax.set_xlabel("possible answer c (0 to 112)"); ax.set_ylabel("score"); ax.set_title("score every answer; the highest wins", fontsize=8.5)
    ax.legend(fontsize=6.3, loc="lower left", frameon=True, framealpha=0.95, edgecolor="none"); ax.set_ylim(score.min() * 1.5, score.max() * 1.25)
    fig.suptitle(f"The clock-hands rule for {a_} + {b_}: turn, add the turns, pick the answer the hands point to", x=0.01, ha="left", fontweight="bold", fontsize=9.5)
    return fig


def plot_seeds(Rs: dict, sentence: str):
    fig, (a, b) = new_fig("full", ncols=2, sharey=True)
    for i, (n, R) in enumerate(Rs.items()):
        c = R["curves"]
        a.plot(c.epoch + 1, c.train_loss, label=RUN_LABEL[n], markevery=log_marks(len(c)), ms=4, **series_style(RUN_STYLE[n]))
        b.plot(c.epoch + 1, c.test_loss, label=RUN_LABEL[n], markevery=log_marks(len(c)), ms=4, **series_style(RUN_STYLE[n]))
    for ax, t in ((a, "train loss: memorising comes first, in every seed"), (b, "test loss: the drop comes much later")):
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("epoch (log scale)"); ax.set_title(t, fontsize=8.5)
        ax.axhline(CHANCE_LOSS, color=MUTED, lw=0.8, ls=":")
    a.set_ylabel("loss (log scale)"); b.legend(fontsize=7, loc="lower left")
    fig.suptitle(sentence, x=0.01, ha="left", fontweight="bold", fontsize=9.5)
    return fig


def plot_two_runs(R_main: dict, R_ctrl: dict, ctrl: str, right: str, sentence: str):
    """Left: train and test loss of the main run and the control. Right: 'weights' (sum of squared weights) or 'acc' (test accuracy)."""
    fig, (a, b) = new_fig("full", ncols=2)
    for R, n, st in ((R_main, "s0", 0), (R_ctrl, ctrl, 1)):
        c, g = R["curves"], R["prog"]
        a.plot(c.epoch + 1, c.test_loss, label=f"test, {RUN_LABEL[n]}", markevery=log_marks(len(c)), ms=4, **series_style(st))
        a.plot(c.epoch + 1, c.train_loss, alpha=0.45, label=f"train, {RUN_LABEL[n]}", **line_style(st))
        if right == "weights":
            b.plot(g.epoch, g.sq_weights, label=RUN_LABEL[n], markevery=12, ms=4, **series_style(st))
        else:
            b.plot(c.epoch + 1, c.test_acc, label=RUN_LABEL[n], markevery=250, ms=4, **series_style(st))
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("epoch (log scale)"); a.set_ylabel("loss (log scale)"); a.legend(fontsize=6.3, loc="lower left")
    a.axhline(CHANCE_LOSS, color=MUTED, lw=0.8, ls=":")
    b.set_xlabel("epoch"); b.legend(fontsize=7)
    if right == "weights":
        b.set_ylabel("sum of squared weights"); b.set_title("how big the weights are", fontsize=8.5)
    else:
        b.set_ylabel("test accuracy"); b.set_ylim(-0.02, 1.02); b.set_title("share of test pairs answered right", fontsize=8.5)
    a.set_title("loss", fontsize=8.5)
    fig.suptitle(sentence, x=0.01, ha="left", fontweight="bold", fontsize=9.5)
    return fig


def plot_shuffled(R: dict, sentence: str):
    c = R["curves"]
    fig, (a, b) = new_fig("full", ncols=2)
    a.plot(c.epoch + 1, c.train_loss, label="train loss (shuffled answers)", markevery=log_marks(len(c)), ms=4, **series_style(0))
    a.plot(c.epoch + 1, c.test_loss, label="test loss (true answers)", markevery=log_marks(len(c)), ms=4, **series_style(1))
    a.axhline(CHANCE_LOSS, color=MUTED, lw=0.8, ls=":"); a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("epoch (log scale)"); a.set_ylabel("loss (log scale)")
    a.legend(fontsize=6.8, loc="lower left"); a.set_title("loss", fontsize=8.5)
    b.plot(c.epoch + 1, c.train_acc, label="train accuracy", markevery=250, ms=4, **series_style(0)); b.plot(c.epoch + 1, c.test_acc, label="test accuracy", markevery=250, ms=4, **series_style(1))
    b.set_xlabel("epoch"); b.set_ylabel("accuracy"); b.set_ylim(-0.02, 1.02); b.legend(fontsize=7, loc="center right"); b.set_title("share of pairs answered right", fontsize=8.5)
    fig.suptitle(sentence, x=0.01, ha="left", fontweight="bold", fontsize=9.5)
    return fig


def at_or_before(g: pd.DataFrame, col: str, epoch: int):
    """Value of a progress column at the last checkpoint at or before the epoch."""
    return g[g.epoch <= epoch][col].iloc[-1]


def table_figure(header: list[str], rows: list[list[str]], title: str, widths: list[float], wrap: list[int]):
    """A table drawn as a picture. widths are the column widths as fractions of the figure; wrap is the characters per line in each column."""
    import textwrap
    cells = [[textwrap.wrap(str(c), w) or [""] for c, w in zip(r, wrap)] for r in [header] + rows]
    heights = [max(len(c) for c in r) for r in cells]
    fig, ax = new_fig("full")
    fig.set_size_inches(7.0, 0.55 + 0.19 * (sum(heights) + len(heights) * 0.6))
    ax.set_axis_off(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    xs = np.concatenate([[0.0], np.cumsum(widths)[:-1]])
    unit = 1 / (sum(heights) + len(heights) * 0.6 + 1.2)
    y = 1 - 1.2 * unit
    ax.text(0, 1, title, ha="left", va="top", fontweight="bold", fontsize=9.5)
    for k, (r, h) in enumerate(zip(cells, heights)):
        for x, c in zip(xs, r):
            ax.text(x + 0.005, y - 0.3 * unit, "\n".join(c), ha="left", va="top", fontsize=7, fontweight="bold" if k == 0 else "normal", linespacing=1.3)
        y -= (h + 0.6) * unit
        ax.plot([0, 1], [y + 0.15 * unit] * 2, color="#B9B4A8" if k else INK, lw=0.6 if k else 0.9, ls="-", marker="")
    return fig
