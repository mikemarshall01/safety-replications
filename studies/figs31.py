"""Drawing helpers for notebook 31. They only read the numbers passed in, which come from the saved tables.

Every chart title is built from the numbers it draws, so it states what the picture shows in the pilot build and in the full run alike.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from common.plots import ACCENT, INK, MUTED, SERIES, before_after, new_fig, save_fig, takeaway_title
from studies import analyse31 as A

__all__ = ["kl_by_layer", "loss_by_layer", "bias_by_layer", "depth_hist", "library_vs_mine", "controls_chart", "checkpoint_heatmap",
           "checkpoint_tuned", "example_grid", "grids_compare", "planted_chart", "architecture", "safety_map", "short"]
LOGIT_C, TUNED_C, LIB_C, SHUF_C = SERIES[1], SERIES[0], SERIES[2], SERIES[3]


def short(s: str, n: int = 5) -> str:
    s = "".join(c if (c.isprintable() and ord(c) < 0x250 and c != "\ufffd") else "?" for c in s.replace("\n", "\\n")).strip()   # broken bytes and rare glyphs the font lacks
    return (s[: n - 1] + "~") if len(s) > n else (s or "_")


def _two(models, draw, title_fn, sentence, name, alt, nb, stamp, ylabel, key=False):
    """Two panels, one per model, via the shared before_after layout. draw(ax, m) draws one model."""
    (la, ma), (lb, mb) = models
    def one(ax, m, first):
        draw(ax, m)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if first:
            ax.set_ylabel(ylabel)
    fig = before_after(lambda ax: one(ax, ma, True), lambda ax: one(ax, mb, False), la, lb, sentence)
    save_fig(fig, name, alt, nb, stamp=stamp, key=key)
    return fig


def _readings(a) -> np.ndarray:
    return np.arange(len(a))


def kl_by_layer(models, nb, stamp):
    """models: [(label, {"logit":..., "tuned": [...]})]. KL to the final answer at each reading below the last, both lenses, seed band."""
    def draw(ax, m):
        lg = A.layer_mean(m["logit"]["kl"])[:-1]
        mean, lo, hi = A.seed_band(m["tuned"], "kl")
        x = _readings(lg)
        ax.plot(x, lg, color=LOGIT_C, ls="--", marker="s", ms=3.5, label="logit lens")
        ax.fill_between(x, lo[:-1], hi[:-1], color=TUNED_C, alpha=0.25, lw=0)
        ax.plot(x, mean[:-1], color=TUNED_C, marker="o", ms=3.5, label="tuned lens")
        ax.set_xlabel("reading (0 = embeddings)")
        ax.legend(fontsize=6.5)
    counts = []
    for _, m in models:
        lg = A.layer_mean(m["logit"]["kl"])[:-1]
        counts.append((int((A.seed_band(m["tuned"], "kl")[0][:-1] < lg).sum()), len(lg)))
    sent = f"The tuned lens is closer to the final answer at {counts[0][0]} of {counts[0][1]} readings in one model and {counts[1][0]} of {counts[1][1]} in the other"
    a = [A.layer_mean(m["logit"]["kl"])[0] for _, m in models]
    b = [A.seed_band(m["tuned"], "kl")[0][0] for _, m in models]
    alt = (f"Two line charts of KL distance to the final answer at each reading below the last, one per model, for the logit lens (dashed orange) and the "
           f"tuned lens (solid blue, with a band over the seeds). At reading 0 the logit lens is at {a[0]:.2f} and {a[1]:.2f} nats and the tuned lens at "
           f"{b[0]:.2f} and {b[1]:.2f}. The tuned lens is lower at {counts[0][0]} of {counts[0][1]} and {counts[1][0]} of {counts[1][1]} readings.")
    return _two(models, draw, None, sent, "ch1_kl", alt, nb, stamp, "KL to final answer (nats)", key=True)


def loss_by_layer(models, nb, stamp):
    def draw(ax, m):
        lg = A.layer_mean(m["logit"]["loss"])
        mean, lo, hi = A.seed_band(m["tuned"], "loss")
        x = _readings(lg)
        ax.plot(x, lg, color=LOGIT_C, ls="--", marker="s", ms=3.5, label="logit lens")
        ax.fill_between(x, lo, hi, color=TUNED_C, alpha=0.25, lw=0)
        ax.plot(x, mean, color=TUNED_C, marker="o", ms=3.5, label="tuned lens")
        ax.set_xlabel("reading (last = the model)")
        ax.legend(fontsize=6.5)
    rises = [max(float(np.max(np.diff(A.layer_mean(t["loss"])))) for t in m["tuned"]) for _, m in models]
    ends = [A.layer_mean(m["tuned"][0]["loss"])[[0, -1]] for _, m in models]
    sent = (f"Under the tuned lens the loss falls at every step with depth, by at least {np.floor(-max(rises) * 100) / 100:.2f} nats" if max(rises) < 0 else
            f"Under the tuned lens the largest rise between neighbouring readings is {max(rises):.2f} nats")
    alt = (f"Two line charts of loss against the true next token at each reading, for the logit lens and the tuned lens with a seed band. Under the tuned "
           f"lens the first model goes from {ends[0][0]:.2f} at reading 0 to {ends[0][1]:.2f} at the model's own output, and the second from "
           f"{ends[1][0]:.2f} to {ends[1][1]:.2f}. The largest change between neighbouring readings in any seed is {max(rises):+.2f} nats.")
    return _two(models, draw, None, sent, "ch2_loss", alt, nb, stamp, "loss (nats)")


def bias_by_layer(models, nb, stamp):
    def draw(ax, m):
        lg = m["logit"]["bias"][:-1]
        t = np.mean([u["bias"][:-1] for u in m["tuned"]], 0)
        x = _readings(lg)
        ax.plot(x, lg, color=LOGIT_C, ls="--", marker="s", ms=3.5, label="logit lens")
        ax.plot(x, t, color=TUNED_C, marker="o", ms=3.5, label="tuned lens (seed mean)")
        ax.set_xlabel("reading (0 = embeddings)")
        ax.legend(fontsize=6.5)
    means = [(float(np.mean(m["logit"]["bias"][:-1])), float(np.mean([np.mean(u["bias"][:-1]) for u in m["tuned"]]))) for _, m in models]
    sent = f"Averaged over readings, the logit lens is more biased in {sum(a > b for a, b in means)} of 2 models"
    alt = (f"Two line charts of bias at each reading below the last, the KL from the mean final distribution to the mean lens distribution. Averaged over "
           f"readings the logit lens has {means[0][0]:.3f} and {means[1][0]:.3f} nats, and the tuned lens {means[0][1]:.3f} and {means[1][1]:.3f}.")
    return _two(models, draw, None, sent, "ch3_bias", alt, nb, stamp, "bias (nats)")


def depth_hist(models, nb, stamp):
    """Histogram of prediction depth (first reading whose top guess equals the final one and stays) for each lens."""
    def draw(ax, m):
        n = m["logit"]["kl"].shape[1]
        w = 0.4
        x = np.arange(n)
        ax.bar(x - w / 2, A.depth_counts(m["logit"]["depth"], n) / m["logit"]["depth"].size, w, color=LOGIT_C, label="logit lens")
        ax.bar(x + w / 2, A.depth_counts(m["tuned"][0]["depth"], n) / m["tuned"][0]["depth"].size, w, color=TUNED_C, label="tuned lens (seed 0)")
        ax.set_xlabel("first reading that settles on the final guess")
        ax.legend(fontsize=6.5)
    md = [(A.mean_depth(m["logit"]["depth"]), A.mean_depth(m["tuned"][0]["depth"])) for _, m in models]
    sent = f"The tuned lens settles on the final guess at an average reading of {md[0][1]:.1f} and {md[1][1]:.1f}, the logit lens at {md[0][0]:.1f} and {md[1][0]:.1f}"
    alt = (f"Two bar charts of the share of tokens whose top guess first matches the final guess and stays matched at each reading, for the logit lens and the tuned "
           f"lens. Mean depth is {md[0][0]:.2f} and {md[1][0]:.2f} under the logit lens and {md[0][1]:.2f} and {md[1][1]:.2f} under the tuned lens.")
    return _two(models, draw, None, sent, "ch4_depth", alt, nb, stamp, "share of tokens")


def library_vs_mine(label, mine, library, p4, nb, stamp):
    """GPT-2 small only: my three lenses and the library's published lens on the same passages."""
    fig, ax = new_fig("full")
    lg = A.layer_mean(mine["logit"]["kl"])[:-1]
    x = _readings(lg)
    ax.plot(x, lg, color=LOGIT_C, ls="--", marker="s", ms=3.5, label="logit lens")
    mean, lo, hi = A.seed_band(mine["tuned"], "kl")
    ax.fill_between(x, lo[:-1], hi[:-1], color=TUNED_C, alpha=0.25, lw=0)
    ax.plot(x, mean[:-1], color=TUNED_C, marker="o", ms=3.5, label="my lens")
    if library is not None:
        ax.plot(x, A.layer_mean(library["kl"])[:-1], color=LIB_C, ls="-.", marker="^", ms=3.5, label="library lens")
    ax.set_xlabel("reading (0 = embeddings)"); ax.set_ylabel("KL to final answer (nats)"); ax.legend(fontsize=6.5)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if "relative_gap" in p4:
        takeaway_title(ax, f"My lens and the library's differ by {p4['relative_gap']:.1%} on mean KL ({label})")
        alt = (f"Line chart of KL to the final answer by reading for {label}: the logit lens, my tuned lens with a seed band, and the library's published lens. "
               f"The mean over readings below the last is {p4['mine']:.3f} for mine and {p4['library']:.3f} for the library's, a gap of {p4['relative_gap']:.1%}.")
    else:
        takeaway_title(ax, f"The library lens could not be compared on {label}")
        alt = f"Line chart for {label} with the logit lens and my lens; the library's published lens is absent."
    save_fig(fig, "ch5_library", alt, nb, stamp=stamp)
    return fig


def controls_chart(models, steps0, nb, stamp):
    """Mean KL over the readings below the last: logit lens, trained lens, shuffled-target lens, per model, and the step-0 model."""
    fig, ax = new_fig("full")
    groups = [(label, m) for label, m in models] + ([("step-0 model", steps0)] if steps0 is not None else [])
    kinds = (("logit", "logit lens", LOGIT_C), ("tuned", "trained lens", TUNED_C), ("shuffled", "shuffled targets", SHUF_C))
    w = 0.26
    summary = []
    for g, (label, m) in enumerate(groups):
        for k, (key, lab, col) in enumerate(kinds):
            u = m[key][0] if key == "tuned" else m.get(key)
            if u is None:
                continue
            v = float(A.layer_mean(u["kl"])[:-1].mean())
            ax.bar(g + (k - 1) * w, v, w * 0.92, color=col, label=lab if g == 0 else None)
            ax.text(g + (k - 1) * w, v, f"{v:.2f}", ha="center", va="bottom", fontsize=5.5, color=INK)
            summary.append(f"{label} {lab} {v:.2f}")
    ax.set_xticks(range(len(groups)), [g[0] for g in groups], fontsize=7)
    ax.set_ylabel("mean KL, readings below the last (nats)")
    ax.margins(y=0.12)
    ax.legend(fontsize=6.5)
    vals = [[float(A.layer_mean((m[k][0] if k == "tuned" else m[k])["kl"])[:-1].mean()) for k in ("shuffled", "tuned")] for _, m in models if m.get("shuffled") is not None]
    takeaway_title(ax, "Mean distance in nats, shuffled-target lens against trained lens: " + " and ".join(f"{a:.2f} against {b:.2f}" for a, b in vals))
    alt = ("Grouped bar chart of mean KL over readings below the last, for the logit lens, the trained lens and the shuffled-target lens of each model, and "
           "for the logit and trained lens on the untrained step-0 model. Values in nats: " + "; ".join(summary) + ".")
    save_fig(fig, "ch6_controls", alt, nb, stamp=stamp)
    return fig


def checkpoint_heatmap(ext, nb, stamp):
    """Extension: the logit lens's loss at every reading, for every checkpoint of pythia-160m (one row per checkpoint)."""
    steps = sorted(ext)
    M = np.stack([A.layer_mean(ext[s]["loss"]) for s in steps])
    fig, ax = new_fig("full")
    im = ax.imshow(M, aspect="auto", cmap="cividis_r", origin="lower")
    ax.set_xticks(range(M.shape[1]), [str(i) for i in range(M.shape[1])], fontsize=6.5)
    ax.set_yticks(range(len(steps)), [f"{s:,}" for s in steps], fontsize=6.5)
    ax.set_xlabel("reading (last = the model)"); ax.set_ylabel("checkpoint (step)")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=5, color="white" if M[i, j] > np.median(M) else INK)
    fig.colorbar(im, ax=ax, shrink=0.8, label="loss (nats)")
    takeaway_title(ax, "Extension, not a replication: loss at each reading across training (logit lens)")
    alt = (f"Extension, not a replication. Heatmap of the logit lens's loss against the true next token, one row per checkpoint ({len(steps)} rows) and one column "
           f"per reading, with darker meaning lower loss. The last column is the model's own loss: {M[0, -1]:.2f} at step {steps[0]:,} and {M[-1, -1]:.2f} at step {steps[-1]:,}.")
    save_fig(fig, "ch7_checkpoints", alt, nb, stamp=stamp)
    return fig


def checkpoint_tuned(ckpts, nb, stamp):
    """Extension: KL to the final answer at the checkpoints where I trained a lens, logit lens dashed, tuned lens solid."""
    fig, ax = new_fig("full")
    for i, (step, m) in enumerate(ckpts):
        col = SERIES[i % 4]
        lg = A.layer_mean(m["logit"]["kl"])[:-1]
        tu = A.layer_mean(m["tuned"][0]["kl"])[:-1]
        x = _readings(lg)
        ax.plot(x, lg, color=col, ls="--", lw=1.0)
        ax.plot(x, tu, color=col, ls="-", marker="o", ms=3, label=f"step {step:,}")
    ax.set_xlabel("reading (0 = embeddings)"); ax.set_ylabel("KL to final answer (nats)")
    ax.legend(fontsize=6.5, title="solid: tuned, dashed: logit", title_fontsize=6)
    gaps = [float(np.mean(A.layer_mean(m["logit"]["kl"])[:-1] - A.layer_mean(m["tuned"][0]["kl"])[:-1])) for _, m in ckpts]
    takeaway_title(ax, "Extension, not a replication: the tuned lens helps by " + f"{min(gaps):.2f} to {max(gaps):.2f} nats on average across these checkpoints")
    alt = ("Extension, not a replication. Line chart of KL to the final answer by reading at the checkpoints where I trained a lens, one colour per checkpoint, "
           "dashed for the logit lens and solid for the tuned lens (one seed). Mean gap from logit to tuned over readings: "
           + "; ".join(f"step {s:,}, {g:.2f}" for (s, _), g in zip(ckpts, gaps)) + " nats.")
    save_fig(fig, "ch8_tuned_checkpoints", alt, nb, stamp=stamp)
    return fig


# ---------------------------------------------------------------- grids

def _grid(ax, ex, title, cmap="Blues"):
    top, p = ex["top1"], np.array(ex["p"])
    L1, T = p.shape
    ax.imshow(p, aspect="auto", origin="lower", cmap=cmap, vmin=0, vmax=1)
    for l in range(L1):
        for j in range(T):
            ax.text(j, l, short(top[l][j]), ha="center", va="center", fontsize=4.8, color="white" if p[l, j] > 0.55 else INK)
    for j, l in enumerate(A.first_settled(top)):
        ax.add_patch(plt.Rectangle((j - 0.5, l - 0.5), 1, 1, fill=False, ec=SERIES[1], lw=1.4))
    ax.set_xticks(range(T), [short(t, 6) for t in ex["tokens"]], fontsize=5.5)
    ax.set_yticks(range(L1), [str(i) for i in range(L1)], fontsize=5.5)
    ax.set_ylabel("reading", fontsize=7)
    ax.set_title(title, loc="left", fontsize=8)


def example_grid(ex, label, nb, stamp, name="an2_grid"):
    """One example as a reading-by-token grid of top guesses, shaded by probability, orange box = where the answer settles."""
    fig, ax = new_fig("full")
    _grid(ax, ex, label)
    settled = A.first_settled(ex["top1"])
    L = len(ex["top1"]) - 1
    alt = (f"Grid of top guesses, one row per reading from 0 to {L} and one column per token of the example. Each cell shows the top guess, shaded by "
           f"its probability. An orange box marks, in each column, the first reading from which the top guess equals the model's final guess. "
           f"Across {len(settled)} tokens the boxes sit at readings {', '.join(str(s) for s in settled)}.")
    save_fig(fig, name, alt, nb, stamp=stamp)
    return fig


def grids_compare(ex_logit, ex_tuned, nb, stamp):
    """The same example under the logit lens (top) and the tuned lens (bottom)."""
    fig, (a, b) = new_fig("page", nrows=2)
    _grid(a, ex_logit, "Logit lens")
    _grid(b, ex_tuned, "Tuned lens (seed 0)")
    sa, sb = A.first_settled(ex_logit["top1"]), A.first_settled(ex_tuned["top1"])
    fig.suptitle(f"pythia-160m, one sentence: the answer settles at an average reading of {np.mean(sb):.1f} under the tuned lens and {np.mean(sa):.1f} under the logit lens",
                 x=0.01, ha="left", fontweight="bold", fontsize=9.5, wrap=True)
    alt = (f"Two grids of top guesses for one example sentence, logit lens above and tuned lens below, with one row per reading and one column per token, "
           f"shaded by probability. Orange boxes mark where each column's top guess settles on the final guess. The average settling reading is "
           f"{np.mean(sa):.1f} under the logit lens and {np.mean(sb):.1f} under the tuned lens.")
    save_fig(fig, "ba1_grids", alt, nb, stamp=stamp)
    return fig


def planted_chart(chk, nb):
    """The planted rotation: distance to the final answer at each reading of the toy model, logit lens against the trained lens."""
    fig, ax = new_fig("half")
    lg, tu = np.array(chk["rotation_logit_by_reading"]), np.array(chk["rotation_tuned_by_reading"])
    x = np.arange(len(lg))
    ax.bar(x - 0.2, lg, 0.4, color=LOGIT_C, label="logit lens")
    ax.bar(x + 0.2, tu, 0.4, color=TUNED_C, label="trained lens")
    ax.set_yscale("log"); ax.set_ylim(top=float(lg.max()) * 12); ax.set_xticks(x); ax.set_xlabel("reading of the toy model"); ax.set_ylabel("KL (nats, log scale)")
    ax.legend(fontsize=6.5)
    takeaway_title(ax, f"The trained lens undoes the planted rotation: {chk['rotation_logit_kl']:.2f} to {chk['rotation_tuned_kl']:.3f} nats")
    alt = (f"Bar chart on a log axis of KL to the final answer at each of {len(lg)} readings of a toy model whose readings are known rotations of its final stream. "
           f"The logit lens averages {chk['rotation_logit_kl']:.2f} nats and the trained lens {chk['rotation_tuned_kl']:.3f}.")
    save_fig(fig, "planted_rotation", alt, nb)
    return fig


def architecture(n_layers, nb, stamp):
    """A transformer drawn as a stack with one tap at every reading, each going to the same final norm and unembedding."""
    fig, ax = new_fig("full")
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 44)
    h = 36 / (n_layers + 1)
    for l in range(n_layers + 1):
        y = 4 + l * h
        if l == 0:
            ax.add_patch(FancyBboxPatch((8, y), 28, h * 0.8, boxstyle="round,pad=0.1", fc="#F1EFE8", ec="#8A857B"))
            ax.text(22, y + h * 0.4, "embeddings", ha="center", va="center", fontsize=6.5)
        else:
            ax.add_patch(FancyBboxPatch((8, y), 28, h * 0.8, boxstyle="round,pad=0.1", fc="#F1EFE8", ec="#8A857B"))
            ax.text(22, y + h * 0.4, f"block {l}", ha="center", va="center", fontsize=6.5)
        ax.add_patch(FancyArrowPatch((36.5, y + h * 0.4), (58, y + h * 0.4), arrowstyle="-|>", mutation_scale=6, color=ACCENT if l < n_layers else MUTED, lw=0.9))
        ax.text(47, y + h * 0.4 + 0.9, f"reading {l}", ha="center", va="bottom", fontsize=5, color=MUTED)
    ax.add_patch(FancyBboxPatch((58, 4), 16, 36, boxstyle="round,pad=0.3,rounding_size=1.5", fc="#F1EFE8", ec="#8A857B"))
    ax.text(66, 22, "final norm,\nunembedding", ha="center", va="center", fontsize=7)
    ax.add_patch(FancyArrowPatch((74.8, 22), (84, 22), arrowstyle="-|>", mutation_scale=10, color=MUTED, lw=1.2))
    ax.text(92, 22, "a guess\nper layer", ha="center", va="center", fontsize=7)
    ax.text(8, 41.5, "The model runs once. The tap at every layer reads its running total.", fontsize=6.5, color=MUTED)
    takeaway_title(ax, "One tap at every layer reads the same final norm and unembedding")
    save_fig(fig, "an1_architecture", f"Sketch of a transformer as a stack of {n_layers} blocks above the embeddings. An arrow leaves each level, labelled reading 0 to {n_layers}, "
             "and all arrows go into one box, final norm and unembedding, which produces a guess for each layer.", nb, stamp=stamp)
    return fig


def safety_map(here: int, helps: int, label: str, nb: str, alt: str):
    """The fixed map of four safety approaches, with this notebook's place filled and an arrow to the approach it helps most."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    names = ["Understand the\nmodel's internals", "Measure its\nbehaviour", "Shape it in\ntraining", "Oversee and control\nit at run time"]
    fig, ax = new_fig("full")
    ax.set_axis_off(); ax.set_xlim(-1, 101); ax.set_ylim(0, 40)
    w, gap = 17.5, 3
    xs = [10.5 + i * (w + gap) for i in range(4)]
    for i, (x, n) in enumerate(zip(xs, names)):
        fc = ACCENT if i == here else "#F1EFE8"
        ax.add_patch(FancyBboxPatch((x, 18), w, 14, boxstyle="round,pad=0.3,rounding_size=1.5", fc=fc, ec="#8A857B"))
        ax.text(x + w / 2, 25, n, ha="center", va="center", fontsize=7.5, color="white" if i == here else INK)
    ax.text(xs[here] + w / 2, 35.5, label, ha="center", fontsize=7.5, fontweight="bold", color=ACCENT)
    ax.add_patch(FancyArrowPatch((xs[here] + w / 2, 17), (xs[helps] + w / 2, 17), connectionstyle="arc3,rad=0.45", arrowstyle="-|>",
                                 mutation_scale=14, color=ACCENT, lw=1.6))
    ax.text((xs[here] + xs[helps]) / 2 + w / 2, 6, "what this result helps most", ha="center", fontsize=7.5, color=ACCENT)
    ax.set_title("Where this notebook sits among approaches to AI safety", loc="left")
    save_fig(fig, "safety_map", alt, nb)
    return fig
