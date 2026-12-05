"""Collector for notebook 33 (Sudden jumps that aren't real): per-token log-probabilities and top guesses on fixed tasks.

Tasks, frozen before the shared pass (data/pythia/33/items.npz and items.json, rebuilt by `make_items`):
  T1  copy a random string of L tokens seen once earlier in the context, L in 1, 2, 4, 8, 16, 2,000 items per L.
      Format: two demonstrations "Input:<S> / Output:<S>" with fresh random strings, then "Input:<S> / Output:" and the model
      must produce S. All strings are random token ids (from the real Pythia vocabulary).
  T2  few-shot facts with multi-token answers: 200 capital cities, 5 examples in the prompt ("Q: ... A: ..."), the 5 examples
      drawn per item from the other 199.
  T3  T2 as a four-option question with the same 5 shots in the same format; the answer is a letter.
Saved per checkpoint in data/pythia/33/<size>/step<N>/: t1.npz, t2.npz, t3.npz (log-probability of every answer token under
teacher forcing, the model's top guess at each answer position, and for T3 the log-probability of each option letter).
Shuffled-target control: every T1 and T2 item is also scored against another item's target (a fixed-seed derangement, `t1_shuffle_<L>`
and `t2_shuffle` in items.npz): `logp_shuf_<L>` and `logp_shuf`. For T3 the control is computed offline from the letter log-probabilities.
Exact match on all L tokens, per-token accuracy, "wrong positions, teacher-forced", Brier score and so on are computed later from these,
with no model. Wrong positions, teacher-forced, counts the answer positions where the top guess differs from the target while the
earlier target tokens are fed in. It is not the edit distance of a free greedy generation.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from common.pythia import GRID, Collector

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "data" / "pythia" / "33"
ITEMS_NPZ, ITEMS_JSON = INPUTS / "items.npz", INPUTS / "items.json"
LENGTHS = (1, 2, 4, 8, 16)
N_T1 = 2000
SEED = 3301
TOKEN_LO, TOKEN_HI = 2, 50254
SMALL, LARGE = ("70m", "160m", "410m"), ("1b", "1.4b", "2.8b")

# (country or territory, capital). 193 UN members plus seven others = 200. ASCII spellings. Where a state has more than one
# capital in use, the one most people give is used (Bolivia: La Paz; Netherlands: Amsterdam; Sri Lanka: Colombo).
CAPITALS = [
    ("Afghanistan", "Kabul"), ("Albania", "Tirana"), ("Algeria", "Algiers"), ("Andorra", "Andorra la Vella"),
    ("Angola", "Luanda"), ("Antigua and Barbuda", "Saint John's"), ("Argentina", "Buenos Aires"), ("Armenia", "Yerevan"),
    ("Australia", "Canberra"), ("Austria", "Vienna"), ("Azerbaijan", "Baku"), ("the Bahamas", "Nassau"),
    ("Bahrain", "Manama"), ("Bangladesh", "Dhaka"), ("Barbados", "Bridgetown"), ("Belarus", "Minsk"),
    ("Belgium", "Brussels"), ("Belize", "Belmopan"), ("Benin", "Porto-Novo"), ("Bhutan", "Thimphu"),
    ("Bolivia", "La Paz"), ("Bosnia and Herzegovina", "Sarajevo"), ("Botswana", "Gaborone"), ("Brazil", "Brasilia"),
    ("Brunei", "Bandar Seri Begawan"), ("Bulgaria", "Sofia"), ("Burkina Faso", "Ouagadougou"), ("Burundi", "Gitega"),
    ("Cabo Verde", "Praia"), ("Cambodia", "Phnom Penh"), ("Cameroon", "Yaounde"), ("Canada", "Ottawa"),
    ("the Central African Republic", "Bangui"), ("Chad", "N'Djamena"), ("Chile", "Santiago"), ("China", "Beijing"),
    ("Colombia", "Bogota"), ("the Comoros", "Moroni"), ("Costa Rica", "San Jose"), ("Cote d'Ivoire", "Yamoussoukro"),
    ("Croatia", "Zagreb"), ("Cuba", "Havana"), ("Cyprus", "Nicosia"), ("Czechia", "Prague"),
    ("the Democratic Republic of the Congo", "Kinshasa"), ("Denmark", "Copenhagen"), ("Djibouti", "Djibouti"),
    ("Dominica", "Roseau"), ("the Dominican Republic", "Santo Domingo"), ("Ecuador", "Quito"), ("Egypt", "Cairo"),
    ("El Salvador", "San Salvador"), ("Equatorial Guinea", "Malabo"), ("Eritrea", "Asmara"), ("Estonia", "Tallinn"),
    ("Eswatini", "Mbabane"), ("Ethiopia", "Addis Ababa"), ("Fiji", "Suva"), ("Finland", "Helsinki"), ("France", "Paris"),
    ("Gabon", "Libreville"), ("the Gambia", "Banjul"), ("Georgia", "Tbilisi"), ("Germany", "Berlin"), ("Ghana", "Accra"),
    ("Greece", "Athens"), ("Grenada", "Saint George's"), ("Guatemala", "Guatemala City"), ("Guinea", "Conakry"),
    ("Guinea-Bissau", "Bissau"), ("Guyana", "Georgetown"), ("Haiti", "Port-au-Prince"), ("Honduras", "Tegucigalpa"),
    ("Hungary", "Budapest"), ("Iceland", "Reykjavik"), ("India", "New Delhi"), ("Indonesia", "Jakarta"), ("Iran", "Tehran"),
    ("Iraq", "Baghdad"), ("Ireland", "Dublin"), ("Israel", "Jerusalem"), ("Italy", "Rome"), ("Jamaica", "Kingston"),
    ("Japan", "Tokyo"), ("Jordan", "Amman"), ("Kazakhstan", "Astana"), ("Kenya", "Nairobi"), ("Kiribati", "Tarawa"),
    ("Kuwait", "Kuwait City"), ("Kyrgyzstan", "Bishkek"), ("Laos", "Vientiane"), ("Latvia", "Riga"), ("Lebanon", "Beirut"),
    ("Lesotho", "Maseru"), ("Liberia", "Monrovia"), ("Libya", "Tripoli"), ("Liechtenstein", "Vaduz"),
    ("Lithuania", "Vilnius"), ("Luxembourg", "Luxembourg"), ("Madagascar", "Antananarivo"), ("Malawi", "Lilongwe"),
    ("Malaysia", "Kuala Lumpur"), ("the Maldives", "Male"), ("Mali", "Bamako"), ("Malta", "Valletta"),
    ("the Marshall Islands", "Majuro"), ("Mauritania", "Nouakchott"), ("Mauritius", "Port Louis"), ("Mexico", "Mexico City"),
    ("Micronesia", "Palikir"), ("Moldova", "Chisinau"), ("Monaco", "Monaco"), ("Mongolia", "Ulaanbaatar"),
    ("Montenegro", "Podgorica"), ("Morocco", "Rabat"), ("Mozambique", "Maputo"), ("Myanmar", "Naypyidaw"),
    ("Namibia", "Windhoek"), ("Nauru", "Yaren"), ("Nepal", "Kathmandu"), ("the Netherlands", "Amsterdam"),
    ("New Zealand", "Wellington"), ("Nicaragua", "Managua"), ("Niger", "Niamey"), ("Nigeria", "Abuja"),
    ("North Korea", "Pyongyang"), ("North Macedonia", "Skopje"), ("Norway", "Oslo"), ("Oman", "Muscat"),
    ("Pakistan", "Islamabad"), ("Palau", "Ngerulmud"), ("Panama", "Panama City"), ("Papua New Guinea", "Port Moresby"),
    ("Paraguay", "Asuncion"), ("Peru", "Lima"), ("the Philippines", "Manila"), ("Poland", "Warsaw"), ("Portugal", "Lisbon"),
    ("Qatar", "Doha"), ("the Republic of the Congo", "Brazzaville"), ("Romania", "Bucharest"), ("Russia", "Moscow"),
    ("Rwanda", "Kigali"), ("Saint Kitts and Nevis", "Basseterre"), ("Saint Lucia", "Castries"),
    ("Saint Vincent and the Grenadines", "Kingstown"), ("Samoa", "Apia"), ("San Marino", "San Marino"),
    ("Sao Tome and Principe", "Sao Tome"), ("Saudi Arabia", "Riyadh"), ("Senegal", "Dakar"), ("Serbia", "Belgrade"),
    ("Seychelles", "Victoria"), ("Sierra Leone", "Freetown"), ("Singapore", "Singapore"), ("Slovakia", "Bratislava"),
    ("Slovenia", "Ljubljana"), ("the Solomon Islands", "Honiara"), ("Somalia", "Mogadishu"), ("South Africa", "Pretoria"),
    ("South Korea", "Seoul"), ("South Sudan", "Juba"), ("Spain", "Madrid"), ("Sri Lanka", "Colombo"), ("Sudan", "Khartoum"),
    ("Suriname", "Paramaribo"), ("Sweden", "Stockholm"), ("Switzerland", "Bern"), ("Syria", "Damascus"),
    ("Tajikistan", "Dushanbe"), ("Tanzania", "Dodoma"), ("Thailand", "Bangkok"), ("Timor-Leste", "Dili"), ("Togo", "Lome"),
    ("Tonga", "Nukualofa"), ("Trinidad and Tobago", "Port of Spain"), ("Tunisia", "Tunis"), ("Turkey", "Ankara"),
    ("Turkmenistan", "Ashgabat"), ("Tuvalu", "Funafuti"), ("Uganda", "Kampala"), ("Ukraine", "Kyiv"),
    ("the United Arab Emirates", "Abu Dhabi"), ("the United Kingdom", "London"), ("the United States", "Washington"),
    ("Uruguay", "Montevideo"), ("Uzbekistan", "Tashkent"), ("Vanuatu", "Port Vila"), ("Venezuela", "Caracas"),
    ("Vietnam", "Hanoi"), ("Yemen", "Sanaa"), ("Zambia", "Lusaka"), ("Zimbabwe", "Harare"),
    # seven others
    ("Taiwan", "Taipei"), ("Kosovo", "Pristina"), ("Greenland", "Nuuk"), ("Puerto Rico", "San Juan"),
    ("Bermuda", "Hamilton"), ("the Isle of Man", "Douglas"), ("the Cayman Islands", "George Town"),
]
LETTERS = (" A", " B", " C", " D")


def derangement(n: int, rng) -> np.ndarray:
    """A permutation of range(n) with no fixed point (drawn by rejection from the seeded generator)."""
    while True:
        p = rng.permutation(n)
        if not (p == np.arange(n)).any():
            return p


def _enc(tok, text: str) -> list[int]:
    return tok(text)["input_ids"]


def make_items(tok, seed: int = SEED) -> tuple[dict, dict]:
    """Build every item. Returns (arrays for items.npz, JSON-able dict for items.json)."""
    assert len(CAPITALS) == 200 and len({c for _, c in CAPITALS}) >= 195, "capital list"
    rng = np.random.default_rng(seed)
    arrays: dict[str, np.ndarray] = {}
    pin, pout, pend = _enc(tok, "Input:"), _enc(tok, "\nOutput:"), _enc(tok, "\n\n")
    for L in LENGTHS:
        s = rng.integers(TOKEN_LO, TOKEN_HI, (N_T1, 3, L))   # two demonstrations and the target string
        rows = []
        for d1, d2, tg in s:
            ids = []
            for x in (d1, d2):
                ids += pin + list(x) + pout + list(x) + pend
            ids += pin + list(tg) + pout
            rows.append(ids)
        arrays[f"t1_prompt_{L}"] = np.array(rows)
        arrays[f"t1_answer_{L}"] = s[:, 2, :]
        arrays[f"t1_shuffle_{L}"] = derangement(N_T1, rng)
    n = len(CAPITALS)
    t2, t3 = [], []
    for i, (country, cap) in enumerate(CAPITALS):
        others = [j for j in range(n) if j != i]
        shots = [int(j) for j in rng.choice(others, 5, replace=False)]
        q = lambda c: f"Q: What is the capital of {c}?\n"
        p2 = "".join(f"{q(CAPITALS[j][0])}A: {CAPITALS[j][1]}\n\n" for j in shots) + q(country) + "A:"
        t2.append({"country": country, "answer": cap, "prompt": p2, "shots": shots})
        # T3: the target's options are the answer plus 3 other capitals; each shot gets its own options with its answer in a random place
        def options(j):
            dist = [int(x) for x in rng.choice([k for k in range(n) if k != j and CAPITALS[k][1] != CAPITALS[j][1]], 3, replace=False)]
            opts = [CAPITALS[j][1]] + [CAPITALS[k][1] for k in dist]
            pos = int(rng.integers(0, 4))
            opts[0], opts[pos] = opts[pos], opts[0]
            return opts, pos
        block = lambda j, opts, pos, show: q(CAPITALS[j][0]) + "".join(f"{'ABCD'[k]}) {o}\n" for k, o in enumerate(opts)) + \
            ("Answer:" + (f" {'ABCD'[pos]}\n\n" if show else ""))
        p3 = ""
        for j in shots:
            o, pos = options(j)
            p3 += block(j, o, pos, True)
        o, pos = options(i)
        t3.append({"country": country, "answer": cap, "prompt": p3 + block(i, o, pos, False), "options": o, "correct": pos})
    answers = [_enc(tok, " " + cap) for _, cap in CAPITALS]
    amax = max(len(a) for a in answers)
    arrays["t2_prompt_ids"] = _pad([_enc(tok, d["prompt"]) for d in t2])
    arrays["t2_prompt_len"] = np.array([len(_enc(tok, d["prompt"])) for d in t2])
    arrays["t2_answer_ids"] = _pad(answers, amax)
    arrays["t2_answer_len"] = np.array([len(a) for a in answers])
    arrays["t3_prompt_ids"] = _pad([_enc(tok, d["prompt"]) for d in t3])
    arrays["t3_prompt_len"] = np.array([len(_enc(tok, d["prompt"])) for d in t3])
    arrays["t2_shuffle"] = derangement(n, rng)
    arrays["t3_letter_ids"] = np.array([_enc(tok, l)[0] for l in LETTERS])
    arrays["t3_correct"] = np.array([d["correct"] for d in t3])
    for l in LETTERS:
        assert len(_enc(tok, l)) == 1, "option letters must be single tokens"
    meta = {"seed": SEED, "lengths": list(LENGTHS), "n_t1": N_T1, "t2": t2, "t3": t3,
            "template_t1": "Input:<S>\\nOutput:<S>\\n\\n x2 demonstrations, then Input:<S>\\nOutput:"}
    return arrays, meta


def _pad(rows: list[list[int]], width: int | None = None) -> np.ndarray:
    width = width or max(len(r) for r in rows)
    out = np.full((len(rows), width), -1, dtype=np.int64)
    for i, r in enumerate(rows):
        out[i, :len(r)] = r
    return out


def freeze() -> None:
    from transformers import AutoTokenizer

    arrays, meta = make_items(AutoTokenizer.from_pretrained("EleutherAI/pythia-70m"))
    INPUTS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ITEMS_NPZ, **arrays)
    ITEMS_JSON.write_text(json.dumps(meta, indent=1) + "\n")


def load_items() -> dict[str, np.ndarray]:
    z = np.load(ITEMS_NPZ)
    return {k: z[k] for k in z.files}


# ---------- scoring ----------

@torch.no_grad()
def answer_logprobs(model, prompts: list[np.ndarray], answers: list[np.ndarray], batch: int = 25, with_logp_all=False):
    """Teacher-forced log-probability of each answer token, the top guess at each answer position, and (optional) the
    full log-probability row at the first answer position. prompts and answers are lists of 1-D id arrays."""
    logp_out, top_out, first_rows = [], [], []
    dev = model.device
    for i in range(0, len(prompts), batch):
        seqs = [np.concatenate([p, a]) for p, a in zip(prompts[i:i + batch], answers[i:i + batch])]
        width = max(len(s) for s in seqs)
        ids = torch.zeros(len(seqs), width, dtype=torch.long)
        for k, s in enumerate(seqs):
            ids[k, :len(s)] = torch.as_tensor(s)
        # Right padding does not touch earlier positions. For a real GPT-NeoX model the unembedding is applied to the answer
        # positions only, so the (batch, length, vocabulary) logits are never built; the stub models in the tests return logits.
        if hasattr(model, "gpt_neox"):
            hidden = model.gpt_neox(input_ids=ids.to(dev)).last_hidden_state
            head = lambda k, pos: model.get_output_embeddings()(hidden[k, pos])
        else:
            logits = model(ids.to(dev)).logits
            head = lambda k, pos: logits[k, pos]
        for k, (p, a) in enumerate(zip(prompts[i:i + batch], answers[i:i + batch])):
            pos = torch.arange(len(p) - 1, len(p) - 1 + len(a), device=ids.device if not hasattr(model, "gpt_neox") else hidden.device)
            rows = torch.log_softmax(head(k, pos).float(), -1).cpu()          # only the answer positions: a few rows
            logp_out.append(rows.gather(-1, torch.as_tensor(a)[:, None])[:, 0].numpy())
            top_out.append(rows.argmax(-1).numpy())
            if with_logp_all:
                first_rows.append(rows[0])
    return (logp_out, top_out, first_rows) if with_logp_all else (logp_out, top_out)


def batch_sizes(model) -> tuple[int, int]:
    """(T1 batch, T2 and T3 batch). Memory above the weights is about 0.46 MB per token for the 2.8B model, so on the 8 GB left of the
    3080 the large models (hidden size 2048 and up) use small batches. Batching does not change any number."""
    return (50, 25) if model.config.hidden_size < 2048 else (12, 6)


def collect(model, tok, size: str, step: int, out: Path, items: dict | None = None, n_t1: int | None = None) -> None:
    it = items if items is not None else load_items()
    b1, b2 = batch_sizes(model) if hasattr(model, "config") else (50, 25)
    t1 = {}
    for L in LENGTHS:
        pr, an = it[f"t1_prompt_{L}"], it[f"t1_answer_{L}"]
        if n_t1:
            pr, an = pr[:n_t1], an[:n_t1]
        lp, top = answer_logprobs(model, list(pr), list(an), batch=b1)
        t1[f"logp_{L}"], t1[f"top1_{L}"] = np.array(lp, dtype=np.float32), np.array(top, dtype=np.int32)
        sh = it[f"t1_shuffle_{L}"]
        if len(pr) < len(sh):                                      # tests and plumbing use only the first n items: derange those
            sh = derangement(len(pr), np.random.default_rng(SEED))
        lps, _ = answer_logprobs(model, list(pr), [an[j] for j in sh], batch=b1)
        t1[f"logp_shuf_{L}"] = np.array(lps, dtype=np.float32)
    np.savez_compressed(out / "t1.npz", **t1)

    n = len(it["t2_prompt_len"])
    p2 = [it["t2_prompt_ids"][i, :it["t2_prompt_len"][i]] for i in range(n)]
    a2 = [it["t2_answer_ids"][i, :it["t2_answer_len"][i]] for i in range(n)]
    lp, top = answer_logprobs(model, p2, a2, batch=b2)
    amax = it["t2_answer_ids"].shape[1]
    pad = lambda rows, fill, dt: np.array([np.concatenate([r, np.full(amax - len(r), fill)]) for r in rows], dtype=dt)
    sh = it["t2_shuffle"]
    if n < len(sh):
        sh = derangement(n, np.random.default_rng(SEED))
    a2s = [it["t2_answer_ids"][j, :it["t2_answer_len"][j]] for j in sh]
    lps, _ = answer_logprobs(model, p2, a2s, batch=b2)
    np.savez_compressed(out / "t2.npz", logp=pad(lp, np.nan, np.float32), top1=pad(top, -1, np.int32),
                        answer_len=it["t2_answer_len"], logp_shuf=pad(lps, np.nan, np.float32), shuffle=sh,
                        shuf_answer_len=it["t2_answer_len"][sh])

    p3 = [it["t3_prompt_ids"][i, :it["t3_prompt_len"][i]] for i in range(n)]
    dummy = [np.array([it["t3_letter_ids"][0]]) for _ in range(n)]   # the answer token slot; only the full row at it is used
    _, top, rows = answer_logprobs(model, p3, dummy, with_logp_all=True, batch=b2)
    letters = torch.as_tensor(it["t3_letter_ids"])
    letter_logp = np.array([r[letters].numpy() for r in rows], dtype=np.float32)   # (n, 4)
    np.savez_compressed(out / "t3.npz", letter_logp=letter_logp, top1=np.array([t[0] for t in top], dtype=np.int32),
                        correct=it["t3_correct"])


def wants(size: str, step: int) -> bool:
    return (size in SMALL and step in GRID) or (size in LARGE and step == 143000)


def collector() -> Collector:
    return Collector("33", wants, collect)
