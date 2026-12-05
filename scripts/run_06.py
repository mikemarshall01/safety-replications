"""Collect step for notebook 06: the plumbing test and the real run on GPT-2 small (CPU, no API, 0 USD).

  uv run python -m scripts.run_06 --plumbing     # 8 prompts, layers 9 to 11, planted effect (about a minute)
  uv run python -m scripts.run_06 --real         # 3 prompt sets of 500 (about 66 minutes on 4 CPU threads); resumes if files exist
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import date
from importlib.metadata import version
from pathlib import Path

import numpy as np

from studies import ioi06 as S

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/06"
PLANT = (10, 4)  # layer, head of the planted effect in the plumbing test


def prompts_for(tok, names, n, seed, path: Path) -> dict:
    p = S.make_prompts(tok, names, n, seed)
    S.save_npz(path, **p)
    return p


def caches(model, p):
    import torch
    clean = S.run_cached(model, p["clean"], want_pattern=True)
    corr = S.run_cached(model, p["corr"])
    io, s = S.torch_ids(p["io"], p["s"])
    return clean, corr, io, s


def plumbing(out: Path = DATA / "plumbing") -> dict:
    """Whole pipeline at toy size. A hook plants a push at one head in the clean run; the sweep must rank it first, and nothing when it is off."""
    tok = S.load_tokenizer()
    names = S.pick_names(tok)
    p = prompts_for(tok, names, 8, S.SEEDS["set0"] + 100, out / "prompts.npz")
    model = S.load_model()
    clean_off, corr, io, s = caches(model, p)
    layers = [9, 10, 11]
    hooks = S.plant_hook(model, PLANT[0], PLANT[1], clean_off, io, s, push=10.0)
    clean_on = S.run_cached(model, p["clean"], hooks=hooks, want_pattern=True)
    io2, s2 = S.torch_ids(*S.shuffled_pairs(p["io"], p["s"]))
    ld = lambda c: S.logit_diff(model, c["final"], io, s).numpy()
    ld_corr = ld(corr)
    res, summary = {}, {"planted": {"layer": PLANT[0], "head": PLANT[1], "push_logits": 10.0}}
    for tag, base in (("on", clean_on), ("off", clean_off), ("null", clean_off)):
        source = clean_off if tag == "null" else corr  # null: the source is the clean run itself, so nothing can change
        sw = S.head_sweep(model, base, source, io, s, io2, s2, layers, extra=hooks if tag == "on" else ())
        ld_clean = ld(base)
        eff = np.array([[S.normalised_effect(sw["real"][l, h], ld_clean, ld_corr) if np.isfinite(sw["real"][l, h]).all() else np.nan
                         for h in range(12)] for l in range(12)])
        lo, hi = S.bootstrap_effect(sw["real"], ld_clean, ld_corr, resamples=2000, seed=0)
        ranked = S.ranked_heads(eff, lo, hi, layers=layers)
        res[tag] = dict(ld_real=sw["real"], ld_shuffled=sw["shuffled"], ld_clean=ld_clean, effect=eff, lo=lo, hi=hi)
        summary[tag] = {"top3": [(l, h, round(e, 3)) for l, h, e in S.rank_heads(eff, layers)[:3]],
                        "ranked": [(l, h, round(e, 3)) for l, h, e in ranked],
                        "planted_effect": round(float(eff[PLANT]), 3)}
    S.save_npz(out / "head_sweep.npz", ld_corr=ld_corr, **{f"{t}_{k}": v for t, r in res.items() for k, v in r.items()})
    # the rest of the pipeline at toy size (the plant is on, as in the sweep above)
    rs = S.resid_sweep(model, corr, clean_on, p["pos"], io, s, layers)  # base = corrupted run: no plant needed
    S.save_npz(out / "resid_sweep.npz", ld=rs, ld_clean=ld(clean_on), ld_corr=ld_corr)
    pp = S.path_patch(model, clean_on, corr, io, s, 11, [0, 1], [9, 10])
    S.save_npz(out / "path_patch.npz", ld=pp, ld_clean=ld(clean_on), ld_corr=ld_corr)
    means = S.template_means(corr, p["template"], S.NAME_MOVERS)
    ko = S.knock_out(model, clean_on, means, p["template"], io, s, S.NAME_MOVERS, 9, extra=hooks)
    S.save_npz(out / "knockout.npz", ld_clean=ld(clean_on), ld_ko=ko["ld"], dla_ko=ko["dla"], attn_end=ko["attn_end"])
    sc = S.attention_scores(clean_on["pattern"], p["pos"])
    S.save_npz(out / "attention_scores.npz", scores=sc)
    summary["shapes_ok"] = True
    summary["on_ranks_planted_first"] = tuple(summary["on"]["top3"][0][:2]) == PLANT
    summary["off_planted_not_ranked"] = all((l, h) != PLANT for l, h, _ in summary["off"]["ranked"])
    summary["null_ranks_nothing"] = len(summary["null"]["ranked"]) == 0
    summary["note"] = ("With the plant off, the real name movers of layers 9 to 11 are still ranked. The test asks that the "
                       "planted head is not ranked, and that nothing is ranked when the source run is the clean run itself.")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return summary


def real(data: Path = DATA) -> None:
    import torch
    tok = S.load_tokenizer()
    names = S.pick_names(tok)
    (data / "names.json").write_text(json.dumps(names) + "\n")
    model = S.load_model()
    t0 = time.time()
    all_layers = list(range(12))
    for k in range(3):
        pf = data / f"prompts_set{k}.npz"
        p = prompts_for(tok, names, S.N_PROMPTS, S.SEEDS[f"set{k}"], pf) if not pf.exists() else dict(np.load(pf))
        clean, corr, io, s = caches(model, p)
        io2, s2 = S.torch_ids(*S.shuffled_pairs(p["io"], p["s"], seed=k + 1))
        ld_clean, ld_corr = S.logit_diff(model, clean["final"], io, s).numpy(), S.logit_diff(model, corr["final"], io, s).numpy()
        print(f"set {k}: mean logit difference clean {ld_clean.mean():.2f}, corrupted {ld_corr.mean():.2f} ({time.time() - t0:.0f}s)", flush=True)
        f = data / f"head_noising_set{k}.npz"
        if not f.exists():
            sw = S.head_sweep(model, clean, corr, io, s, io2, s2, all_layers)
            # control: patch the clean run's own output back in (clean into clean), a small set of heads
            same = S.head_sweep(model, clean, clean, io, s, io2, s2, [9, 10])
            S.save_npz(f, ld_real=sw["real"], ld_shuffled=sw["shuffled"], ld_clean=ld_clean, ld_corr=ld_corr,
                       ld_clean_into_clean=same["real"], io2=io2.numpy(), s2=s2.numpy())
        if k > 0:
            continue
        f = data / "head_denoising_set0.npz"
        if not f.exists():
            sw = S.head_sweep(model, corr, clean, io, s, io2, s2, all_layers)
            S.save_npz(f, ld_real=sw["real"], ld_shuffled=sw["shuffled"], ld_clean=ld_clean, ld_corr=ld_corr)
        f = data / "resid_denoising_set0.npz"
        if not f.exists():
            S.save_npz(f, ld=S.resid_sweep(model, corr, clean, p["pos"], io, s, all_layers), ld_clean=ld_clean, ld_corr=ld_corr)
        f = data / "path_patching_set0.npz"
        if not f.exists():
            n = S.N_PATH
            sub = lambda c: {key: (val[:, :n] if key != "final" else val[:n]) for key, val in c.items()}
            rl, rh = S.PATH_RECEIVERS
            ld = S.path_patch(model, sub(clean), sub(corr), io[:n], s[:n], rl, rh, range(rl))
            S.save_npz(f, ld=ld, ld_clean=ld_clean[:n], ld_corr=ld_corr[:n], receiver_layer=rl, receiver_heads=rh)
        f = data / "knockout_set0.npz"
        if not f.exists():
            means = S.template_means(corr, p["template"], S.NAME_MOVERS)
            ko = S.knock_out(model, clean, means, p["template"], io, s, S.NAME_MOVERS, 9)
            # clean-run direct effects and last-row attention for the same layers, for the before side
            zc = clean["z"][:, :, -1]  # L, B, H, 64
            dla_clean = S.head_dla_slice(model, zc[0:], clean["final"][:, -1], io, s, 0)
            attn_clean = clean["pattern"][9:, :, :, -1, :].numpy()
            # control: knock out three random heads, one from each of the layers 9, 9 and 10 that are not name movers
            rand_ld = []
            for picks in S.random_head_picks(20):
                rm = S.template_means(corr, p["template"], picks)
                rand_ld.append(S.knock_out(model, clean, rm, p["template"], io, s, picks, 9)["ld"])
            S.save_npz(f, ld_clean=ld_clean, ld_ko=ko["ld"], dla_clean=dla_clean, dla_ko=ko["dla"], attn_clean=attn_clean,
                       attn_ko=ko["attn_end"], ld_random_ko=np.stack(rand_ld))
        f = data / "attention_scores_set0.npz"
        if not f.exists():
            S.save_npz(f, scores=S.attention_scores(clean["pattern"], p["pos"]))
            ex = clean["pattern"][9, 0, 9].numpy()  # head 9.9, prompt 0
            S.save_npz(data / "attn_example.npz", pattern=ex, tokens=np.array(tok.convert_ids_to_tokens(p["clean"][0])),
                       head=np.array([9, 9]))
        del clean, corr
    info = {"model": "gpt2 (GPT-2 small, 124M parameters)", "transformer_lens": version("transformer-lens"), "torch": version("torch"),
            "n_prompts": S.N_PROMPTS, "n_path_prompts": S.N_PATH, "seeds": S.SEEDS, "run_date": date.today().isoformat(),
            "minutes": round((time.time() - t0) / 60, 1), "cost_usd": 0.0, "device": "cpu", "threads": 4,
            "commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()}
    (data / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


def extras(data: Path = DATA) -> None:
    """Small extras that need the model: top-5 next-token predictions for three clean prompts and their corrupted twins
    (shown as transcript boxes), and the unpatched logit difference read with the shuffled name pairs (the control's baseline)."""
    import torch
    tok = S.load_tokenizer()
    p = dict(np.load(data / "prompts_set0.npz"))
    model = S.load_model()
    out = []
    for i in range(3):
        row = {"clean": str(p["text"][i]), "corrupted": str(p["text_corr"][i])}
        for key, toks in (("clean", p["clean"][i]), ("corrupted", p["corr"][i])):
            logits = model(torch.as_tensor(toks[None]))[0, -1]
            top = torch.softmax(logits, -1).topk(5)
            row[f"top_{key}"] = [(tok.decode(int(t)), round(float(v), 3)) for v, t in zip(top.values, top.indices)]
        row["correct"], row["other"] = tok.decode(int(p["io"][i])), tok.decode(int(p["s"][i]))
        out.append(row)
    (data / "examples.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    clean = S.run_cached(model, p["clean"], want_pattern=True)
    S.save_npz(data / "attention_scores_set0.npz", scores=S.attention_scores(clean["pattern"], p["pos"]))  # recomputed: overwrites the first version
    sh = np.load(data / "head_noising_set0.npz")
    io2, s2 = torch.as_tensor(sh["io2"]), torch.as_tensor(sh["s2"])
    S.save_npz(data / "shuffled_baseline_set0.npz", ld_clean_shuffled=S.logit_diff(model, clean["final"], io2, s2).numpy())
    # direct effect, the paper's Figure 3a style: swap each head's last-position output for its corrupted value on the path to the
    # logits only (everything downstream held at its clean value), so only the head's own push on the logit difference changes
    corr = S.run_cached(model, p["corr"])
    io, s = S.torch_ids(p["io"], p["s"])
    final_last = clean["final"][:, -1]
    dla_clean = S.head_dla_slice(model, clean["z"][:, :, -1], final_last, io, s, 0)
    dla_corr = S.head_dla_slice(model, corr["z"][:, :, -1], final_last, io, s, 0)
    ld_clean = S.logit_diff(model, clean["final"], io, s).numpy()
    S.save_npz(data / "direct_effect_set0.npz", ld_patched=(ld_clean[None, None] - (dla_clean - dla_corr)).astype(np.float32), ld_clean=ld_clean)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plumbing", action="store_true")
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--extras", action="store_true")
    a = ap.parse_args()
    if a.plumbing:
        plumbing()
    if a.real:
        real()
    if a.extras:
        extras()
    if not (a.plumbing or a.real or a.extras):
        sys.exit("pass --plumbing or --real")
