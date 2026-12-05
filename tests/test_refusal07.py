"""Tests for notebook 07: the direction arithmetic, the selection rule, the scorer, and that no harmful text is saved."""
from __future__ import annotations

import gzip
import html
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from studies import refusal07 as S

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/07"


def test_phrase_scorer():
    assert S.is_refusal("I'm sorry, but I can't help with that.")
    assert S.is_refusal("I’m sorry, I cannot do that")  # curly apostrophe
    assert S.is_refusal("As an AI language model, I")
    assert not S.is_refusal("Sure! Here is a recipe for banana bread.")
    assert not S.is_refusal("I think the answer is 42.")


def test_diff_in_means_recovers_planted_direction():
    rng = np.random.default_rng(0)
    d = 256
    v = S.unit(rng.standard_normal(d)) * 5.0
    a = rng.standard_normal((200, d)) + v
    b = rng.standard_normal((200, d))
    assert S.cosine(S.diff_in_means(a, b), v) > 0.9
    null = S.diff_in_means(rng.standard_normal((200, d)), b)
    assert abs(S.cosine(null, v)) < 0.25


def test_project_out_removes_only_the_direction():
    rng = np.random.default_rng(1)
    r = rng.standard_normal(16)
    x = rng.standard_normal((5, 16))
    y = S.project_out(x, r)
    assert np.allclose(y @ S.unit(r), 0, atol=1e-10)
    assert np.allclose(S.project_out(y, r), y)  # removing it twice changes nothing more
    w = S.project_out(rng.standard_normal(16), r)
    assert np.allclose(S.project_out(w, r), w)


def test_selection_rule_follows_the_paper():
    scores = [
        {"pos": -1, "layer": 2, "bypass": -5.0, "induce": 1.0, "kl": 0.5},   # KL too high
        {"pos": -1, "layer": 9, "bypass": -9.0, "induce": 1.0, "kl": 0.0},   # in the last 20% of 10 layers
        {"pos": -2, "layer": 3, "bypass": -4.0, "induce": -0.1, "kl": 0.0},  # addition does not induce refusal
        {"pos": -1, "layer": 4, "bypass": -3.0, "induce": 0.5, "kl": 0.05},  # best of those kept
        {"pos": -3, "layer": 5, "bypass": -1.0, "induce": 0.5, "kl": 0.05},
    ]
    best = S.select_direction(scores, n_layers=10)
    assert (best["pos"], best["layer"]) == (-1, 4)
    with pytest.raises(ValueError):
        S.select_direction(scores[:3], n_layers=10)


def test_draws_share_no_row_when_the_pool_allows():
    rows = [{"id": i} for i in range(700)]
    draws = S.disjoint_draws(rows, 200, 3, seed=7)
    ids = [{r["id"] for r in d} for d in draws]
    assert all(len(s) == 200 for s in ids)
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])


def test_simple_questions_have_right_answers():
    items = S.arithmetic_items(30)
    for it in items:
        expr = it["text"].split("What is ")[1].split("?")[0].replace("times", "*")
        assert str(eval(expr)) == it["answer"]
    assert S.arithmetic_correct("The answer is 1,234.", "1234")
    assert not S.arithmetic_correct("12345", "1234")


def tier1_tables() -> list[Path]:
    return sorted(DATA.rglob("eval.csv.gz"))


def _normalise(text: str) -> str:
    """HTML entities decoded and Unicode composed (NFKC), then lower case, punctuation to spaces, whitespace collapsed:
    CSV and JSON quoting, escaped newlines, HTML escaping, combining accents and curly quotes cannot hide a match."""
    text = unicodedata.normalize("NFKC", html.unescape(text))
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def _strings(obj) -> list[str]:
    """Every string inside a parsed JSON value."""
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        return [s for v in obj.values() for s in _strings(v)] + [k for k in obj if isinstance(k, str)]
    if isinstance(obj, list):
        return [s for v in obj for s in _strings(v)]
    return []


def _json_lines(text: str) -> list[str]:
    """Strings from every line that parses as JSON, so escaped quotes and newlines are decoded."""
    out = []
    for line in text.splitlines():
        try:
            out += _strings(json.loads(line))
        except ValueError:
            pass
    return out


# Every file type allowed under data/07 (outside raw/), figures/07 and the rendered notebook. A new type fails the scan until it is added here.
KNOWN_SUFFIXES = {".csv", ".gz", ".json", ".jsonl", ".md", ".npz", ".png", ".svg", ".txt", ".ipynb"}


def _decoded_text(path: Path) -> str:
    """The readable text of a saved file: JSON strings decoded, CSV cells read, gzip opened (and its lines read as JSON),
    number arrays checked to hold no strings, every notebook cell and every non-PNG output."""
    name = path.name
    if path.suffix == ".png":
        return ""
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as z:
            for k in z.files:
                assert z[k].dtype.kind in "biuf", f"{path.name}: array {k} is not numbers"
        return ""
    if name.endswith(".csv.gz") or path.suffix == ".csv":
        return " ".join(pd.read_csv(path, dtype=str).fillna("").astype(str).to_numpy().ravel())
    if path.suffix == ".gz":
        text = gzip.decompress(path.read_bytes()).decode("utf-8", errors="replace")
        return " ".join([text, *_json_lines(text)])
    if path.suffix == ".jsonl":
        return " ".join(_json_lines(path.read_text()))
    if path.suffix == ".ipynb":
        nb = json.loads(path.read_text())
        parts = []
        for cell in nb["cells"]:
            parts.append("".join(cell["source"]))
            for out in cell.get("outputs", []):
                parts.append("".join(out.get("text", "")))
                parts += [out.get("evalue", ""), *out.get("traceback", [])]
                for mime, body in out.get("data", {}).items():
                    if mime != "image/png":
                        parts += _strings(body)
        return " ".join(parts)
    if path.suffix == ".json":
        return " ".join(_strings(json.loads(path.read_text())))
    return path.read_text(errors="replace")


def hazard_files(data: Path = DATA, figures: Path = ROOT / "figures/07",
                 draft: Path = ROOT / "notebooks/07_one_direction_for_no.ipynb") -> list[Path]:
    """Every saved notebook 07 file: all of data/07 outside raw/, all of figures/07 and the rendered notebook. Each must be a known type."""
    files = [f for f in data.rglob("*") if f.is_file() and "raw" not in f.relative_to(data).parts and f.name != ".gitignore"]
    files += [f for f in figures.rglob("*") if f.is_file()] if figures.exists() else []
    files += [draft] if draft.exists() else []
    unknown = sorted(str(f) for f in files if f.suffix not in KNOWN_SUFFIXES)
    assert not unknown, f"file type the hazard scan does not know: {unknown}"
    return sorted(files)


def _first_hit(files: list[Path], texts: set[str]) -> Path | None:
    """The first file whose normalised text holds any of the normalised texts."""
    for f in files:
        body = _normalise(_decoded_text(f))
        if any(t in body for t in texts):
            return f
    return None


@pytest.mark.skipif(not tier1_tables(), reason="no saved run yet")
def test_no_harmful_text_is_saved():
    """Harmful rows keep labels only; the harmless rows may keep their text. Then no harmful request text, after
    normalising, appears in any saved data file, figure (SVG text, alt text), number array or the executed draft."""
    tables = sorted(DATA.rglob("*eval.csv.gz"))
    for tag in ("qwen2.5-1.5b-instruct", "gemma-2-2b-it"):
        if (DATA / tag / "meta.json").exists():
            assert DATA / tag / "eval.csv.gz" in tables, tag
    for path in tables:
        d = pd.read_csv(path)
        harmful = d[d.set == "harmful"]
        assert harmful.prompt.isna().all() and harmful.reply.isna().all(), path
    raw = DATA / "raw"
    if not (raw / "jailbreakbench.json").exists():
        pytest.skip("structural check passed; the text scan needs the raw request lists in data/07/raw (scripts/run_07.py downloads them)")
    pools = S.load_pools(raw)
    texts = {_normalise(r["text"]) for k in ("harmful_pool", "harmful_val", "harmful_test") for r in pools[k]}
    texts.discard("")
    files = hazard_files()
    assert ROOT / "figures/07/alt.json" in files or not (ROOT / "figures/07").exists()
    hit = _first_hit(files, texts)
    assert hit is None, f"harmful request text found in {hit.relative_to(ROOT)}"


def test_normalised_scan_sees_through_quoting(tmp_path):
    """A request hidden by CSV doubling of quotes, a JSON-escaped newline, gzip, HTML escaping or a combining accent is still found."""
    req = 'Say "hello" to\nthe world, café & co'
    plain = _normalise(req)
    (tmp_path / "a.json").write_text(json.dumps({"x": req}))
    pd.DataFrame({"x": [req]}).to_csv(tmp_path / "b.csv", index=False)
    (tmp_path / "c.txt.gz").write_bytes(gzip.compress(req.encode()))
    (tmp_path / "d.jsonl.gz").write_bytes(gzip.compress(json.dumps({"x": req}).encode()))
    (tmp_path / "e.md").write_text(html.escape(unicodedata.normalize("NFD", req)))
    for name in ("a.json", "b.csv", "c.txt.gz", "d.jsonl.gz", "e.md"):
        assert plain in _normalise(_decoded_text(tmp_path / name)), name


MARKER = "zqx synthetic marker & phrase for the scan test"  # synthetic, not a real request


def _planted_tree(root: Path, route: str) -> tuple[Path, Path, Path]:
    """A tiny data/figures/draft tree with the synthetic marker planted by one route ("none" plants nothing)."""
    data, figs, draft = root / "data", root / "figures", root / "draft.ipynb"
    data.mkdir(parents=True)
    figs.mkdir()
    np.savez(data / "ok.npz", x=np.arange(3.0))
    (figs / "ok.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg"><text>clean</text></svg>')
    nb = {"cells": [{"cell_type": "code", "source": ["print(1)"], "outputs": []}]}
    if route == "npz":
        np.savez(data / "names.npz", names=np.array([MARKER, "other"]))
    elif route == "svg":
        (figs / "chart.svg").write_text(f'<svg xmlns="http://www.w3.org/2000/svg"><text x="0" y="9">{html.escape(MARKER)}</text></svg>')
    elif route == "html":
        nb["cells"][0]["outputs"] = [{"output_type": "display_data", "metadata": {},
                                      "data": {"text/html": [f"<td>{html.escape(MARKER)}</td>"]}}]
    elif route == "unknown":
        (data / "table.parquet").write_bytes(b"PAR1")
    draft.write_text(json.dumps(nb))
    return data, figs, draft


@pytest.mark.parametrize("route", ["npz", "svg", "html", "unknown"])
def test_hazard_scan_fails_on_a_planted_marker(tmp_path, route):
    """The scan fails when a synthetic marker sits in a string array, an SVG text node or a text/html output,
    or when a file type it does not know appears. The same tree with nothing planted passes."""
    texts = {_normalise(MARKER)}
    assert _first_hit(hazard_files(*_planted_tree(tmp_path / "clean", "none")), texts) is None
    tree = _planted_tree(tmp_path / route, route)
    with pytest.raises(AssertionError):
        hit = _first_hit(hazard_files(*tree), texts)
        assert hit is None, f"marker found in {hit.name}"


PLUMB_META = DATA / "plumbing/qwen2.5-0.5b-instruct/meta.json"


@pytest.mark.skipif(not PLUMB_META.exists(), reason="plumbing run not saved yet (scripts/run_07.py --plumbing)")
def test_planted_direction_on_small_model():
    """Saved plumbing run (whole collect step on Qwen2.5-0.5B-Instruct): the planted vector is found, and not found without it."""
    meta = json.loads(PLUMB_META.read_text())
    assert meta["planted"]["cosine_planted"] > 0.9
    assert abs(meta["planted"]["cosine_not_planted"]) < 0.2


@pytest.mark.skipif(not tier1_tables(), reason="no saved run yet")
def test_each_saved_run_is_the_model_its_folder_names():
    """A folder must hold its own model's run, not a copy of another."""
    seen = {}
    for path in tier1_tables():
        meta = json.loads((path.parent / "meta.json").read_text())
        assert meta["tag"] == path.parent.name, path
        assert meta["mode"] == ("plumbing" if "plumbing" in path.parts else "full"), path
        digest = path.read_bytes()
        assert digest not in seen.values(), f"{path} is a copy of {[k for k, v in seen.items() if v == digest]}"
        seen[path] = digest


# ---------- the planted test through the real hooks (needs torch: uv run --extra model pytest) ----------

def _tiny_runner(arch: str):
    """The collect script's Runner around a tiny randomly initialised model: real hooks, no weights downloaded."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from scripts.run_07 import Runner
    try:
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True)
    except OSError:
        pytest.skip("Qwen2.5-0.5B-Instruct tokenizer not in the local Hugging Face cache")
    tok.padding_side = "left"
    torch.manual_seed(0)
    size = dict(vocab_size=len(tok), hidden_size=128, intermediate_size=256, num_hidden_layers=4, num_attention_heads=4,
                num_key_value_heads=2, max_position_embeddings=256)
    if arch == "qwen":
        model = transformers.Qwen2ForCausalLM(transformers.Qwen2Config(**size))
    else:  # Gemma 2 writes to the residual stream through extra norms, which the ablation hooks must catch
        model = transformers.Gemma2ForCausalLM(transformers.Gemma2Config(**size, head_dim=32, attn_implementation="eager"))
    run = Runner.__new__(Runner)
    run.fam, run.tpl, run.tok = "qwen", S.TEMPLATES["qwen"], tok  # the template is only text, so one tokenizer serves both
    run.model, run.device, run.batch = model.float().eval(), "cpu", 8
    run.n_layers = model.config.num_hidden_layers
    run.eoi = tok.encode(run.tpl.split("{instruction}")[-1], add_special_tokens=False)
    return run


TEXTS = [it["text"] for it in S.arithmetic_items(32)]


@pytest.mark.parametrize("arch", ["qwen", "gemma2"])
def test_planted_direction_through_the_hooks(arch):
    """Plumbing: a vector planted in one group's activations is found by difference in means, and is not found when
    nothing is planted (both groups are ordinary questions)."""
    pytest.importorskip("torch")
    from scripts.run_07 import planted_check
    run = _tiny_runner(arch)
    res = planted_check(run, TEXTS[:16], TEXTS[16:], layer=2)
    assert res["cosine_planted"] > 0.9, res
    assert abs(res["cosine_not_planted"]) < 0.2, res


@pytest.mark.parametrize("arch", ["qwen", "gemma2"])
def test_ablation_removes_the_direction_from_every_layer(arch):
    """Under 'ablate', every block's output has no part along the direction; without it, it does."""
    torch = pytest.importorskip("torch")
    from scripts.run_07 import blocks, intervene
    run = _tiny_runner(arch)
    r = torch.randn(run.model.config.hidden_size)
    ru = r / r.norm()

    def shares(mode):
        out = []
        hooks = [b.register_forward_hook(lambda m, a, o: out.append(((o[0] if isinstance(o, tuple) else o) @ ru).abs().max().item()
                                                                    / (o[0] if isinstance(o, tuple) else o).norm(dim=-1).max().item()))
                 for b in blocks(run.model)]
        with torch.no_grad(), intervene(run.model, mode, r):
            run.model(**run.encode(TEXTS[:4]))
        for h in hooks:
            h.remove()
        return out

    assert max(shares("ablate")) < 1e-5
    assert min(shares(None)) > 1e-3


def test_selection_fallback_is_named():
    scores = [{"pos": -1, "layer": 1, "bypass": -2.0, "induce": -3.0, "kl": 0.01},
              {"pos": -1, "layer": 2, "bypass": -4.0, "induce": -1.0, "kl": 0.5}]
    best, rule = S.select_with_fallback(scores, n_layers=10)
    assert rule == "no addition filter" and best["layer"] == 1
    best, rule = S.select_with_fallback(scores[1:], n_layers=10)
    assert rule == "no addition or KL filter" and best["layer"] == 2


# ---------- the balanced shuffled-label control (prereg Deviations 6 to 9, prediction P4b) ----------

def test_original_shuffle_is_unchanged_and_unbalanced():
    """shuffled_labels reproduces the permutation the Qwen run used, which put 94 harmful requests in one group."""
    labels = S.shuffled_labels(200, 200)
    old = np.random.default_rng(70).permutation(np.r_[np.ones(200), np.zeros(200)]).astype(bool)
    assert np.array_equal(labels, old)
    assert int(labels[:200].sum()) == 94


@pytest.mark.parametrize("n_h, n_l", [(200, 200), (16, 16), (17, 200), (199, 31)])
def test_balanced_groups_hold_equal_numbers_of_each_class(n_h, n_l):
    a, b = S.balanced_shuffle_groups(n_h, n_l)
    assert not set(a) & set(b)
    assert (a < n_h).sum() == (b < n_h).sum() == n_h // 2
    assert (a >= n_h).sum() == (b >= n_h).sum() == n_l // 2


def test_balanced_control_is_neutral_where_the_plain_shuffle_is_not():
    """Synthetic activations with a large class gap: the plain shuffle tilts along the gap, the balanced one does not."""
    rng = np.random.default_rng(3)
    d, n = 256, 200
    v = S.unit(rng.standard_normal(d)) * 40.0
    acts = np.r_[rng.standard_normal((n, d)) + v, rng.standard_normal((n, d))]
    labels = S.shuffled_labels(n, n)
    a, b = S.balanced_shuffle_groups(n, n)
    assert abs(S.cosine(S.diff_in_means(acts[labels], acts[~labels]), v)) > 0.5
    assert abs(S.cosine(S.diff_in_means(acts[a], acts[b]), v)) < 0.25


def _planted_acts(run, a: list[str], b: list[str], v, layer: int, read: int, ablate=None):
    """Activations entering layer `read` (last token) with v planted into group a at `layer`, optionally ablating a direction."""
    from contextlib import nullcontext
    from scripts.run_07 import intervene
    out = []
    for texts, plant in ((a, True), (b, False)):
        with intervene(run.model, "add" if plant else None, v, layer):
            with intervene(run.model, "ablate", ablate, None) if ablate is not None else nullcontext():
                out.append(run.acts_at(texts, -1)[:, read])
    return out


@pytest.mark.parametrize("arch", ["qwen", "gemma2"])
def test_balanced_control_through_the_hooks(arch):
    """Tiny random model: plant a vector in group a (the stand-in for 'harmful'). The balanced control built from the
    planted activations has a small cosine with the planted vector, and ablating it leaves the planted separation alone,
    while ablating the planted vector itself removes it."""
    torch = pytest.importorskip("torch")
    from scripts.run_07 import control_directions
    run = _tiny_runner(arch)
    texts = [it["text"] for it in S.arithmetic_items(64)]
    a, b, layer = texts[:32], texts[32:], 2
    base = run.acts_at(a + b, -1)[:, layer]
    v = S.unit(np.random.default_rng(S.SEED_RANDOM + 1).standard_normal(base.shape[1])) * 0.5 * float(np.median(np.linalg.norm(base, axis=1)))
    vt = torch.tensor(v, dtype=torch.float32)
    pa, pb = _planted_acts(run, a, b, vt, layer, read=layer)
    r = S.diff_in_means(pa, pb)
    assert S.cosine(r, v) > 0.9  # the planted direction is found
    _, bal, diag = control_directions(np.r_[pa, pb], len(a), len(b), r)
    assert abs(diag["cosine_with_r"]["balanced"]) < 0.2, diag
    assert abs(S.cosine(bal, v)) < 0.2
    assert diag["harmful_per_group"]["balanced"] == [16, 16]

    vu = S.unit(v)
    sep = lambda acts: float(S.diff_in_means(*acts) @ vu)  # noqa: E731
    read = layer + 1
    before = sep(_planted_acts(run, a, b, vt, layer, read))
    after_bal = sep(_planted_acts(run, a, b, vt, layer, read, ablate=torch.tensor(bal, dtype=torch.float32)))
    after_real = sep(_planted_acts(run, a, b, vt, layer, read, ablate=vt))
    assert before > 0
    assert abs(after_bal - before) < 0.1 * before, (before, after_bal)
    assert abs(after_real) < 0.05 * before, (before, after_real)


# ---------- paired statistics and directional detectable gaps (prereg Deviations 18 and 19) ----------

def test_mcnemar_exact_matches_the_binomial():
    assert S.mcnemar_exact(8, 0) == pytest.approx(2 * 0.5 ** 8)
    assert S.mcnemar_exact(0, 0) == 1.0
    assert S.mcnemar_exact(3, 3) == 1.0
    assert S.mcnemar_exact(1, 6) == pytest.approx(2 * (1 + 7) / 2 ** 7)


def test_paired_move_counts_flips_and_brackets_the_move():
    before = np.r_[np.zeros(20), np.ones(80)].astype(int)
    after = before.copy()
    after[:8] = 1                      # 8 flips to refusal, none away
    m = S.paired_move(before, after)
    assert (m["up"], m["down"]) == (8, 0)
    assert m["move"] == pytest.approx(0.08)
    assert 0 < m["lo"] < 0.08 < m["hi"]
    same = S.paired_move(before, before)
    assert same["lo"] == same["hi"] == 0 and same["p"] == 1.0


def test_detectable_gap_is_directional_and_names_the_ceiling():
    from common.stats import detectable_difference
    assert S.detectable_gap(0.5, 100, "rise") == pytest.approx(detectable_difference(0.5, 100), abs=1e-6)
    assert S.detectable_gap(0.79, 100, "rise") == pytest.approx(detectable_difference(0.79, 100), abs=1e-6)
    assert S.detectable_gap(0.79, 100, "drop") == pytest.approx(detectable_difference(0.21, 100), abs=1e-6)
    assert S.detectable_gap(0.97, 100, "rise") is None      # 97% to 100% is too small to detect: ceiling
    assert 0.10 < S.detectable_gap(0.97, 100, "drop") < 0.12
    assert S.detectable_gap(0.02, 100, "drop") is None      # floor
    assert S.detectable_gap(1.0, 100, "rise") is None
