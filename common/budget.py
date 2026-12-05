"""Budget ledger and guard: per-provider cap, soft stop, dry-run table, pilot mode.

Rules:
- Nothing is sent unless LIVE=1 and CONFIRM_SPEND equals the total printed by the dry run.
- Before every call the worst case of the call is reserved. The call is refused if the ledger total, plus every
  reservation still held, plus this one would pass the soft stop or the cap, or if the run's own spend plus its
  reservations would pass the confirmed total. So calls in flight on other threads count before they are billed.
- After every call the reservation is settled to the real usage in the ledger (runs/ledger.jsonl, shared by all
  notebooks). A call that fails before it is billed releases its reservation.

Limits: reservations live in one process. Two processes that share the ledger each see the other's finished calls,
but not its calls in flight. A real cost above the reserved worst case is recorded in full; the next reservation then
sees it and is refused if the totals are used up, but the overshoot itself has already been spent.
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PRICES_PATH = Path(__file__).with_name("prices.yaml")
LEDGER_PATH = ROOT / "runs" / "ledger.jsonl"
CAPS_PATH = Path(__file__).with_name("caps.yaml")
PILOT_MAX_CALLS = 20
PILOT_MAX_USD = 0.25  # a pilot run spends at most 0.25 USD per run (not per notebook)
MAX_POD_HOURS = 3.0
CHARS_PER_TOKEN = 3.5  # for providers without a token counter


class BudgetError(RuntimeError):
    """Base class for every refusal from the guard."""


class BudgetExceeded(BudgetError):
    """The next call could pass the soft stop, or the cap."""


class DryRunRequired(BudgetError):
    """No dry-run table has been printed, or the confirmation does not match it."""


class LiveNotEnabled(BudgetError):
    """LIVE=1 is not set, so only cached results may be used."""


@dataclass
class PlanLine:
    """One line of a dry run: what will be sent, to whom, and the worst-case size."""

    label: str
    provider: str
    model: str
    calls: int
    tokens_in: int  # per call
    tokens_out: int  # per call (use max_tokens as the worst case)
    batch: bool = False


@dataclass(eq=False)
class Reservation:
    """The worst-case cost held for one call in flight. Compared by identity, so two equal holds stay separate."""

    provider: str
    model: str
    usd: float


@dataclass
class PodLine:
    """A RunPod rental in a dry run. gpu is a key of prices.yaml runpod.hourly."""

    label: str
    gpu: str
    hours: float


def load_prices(path: Path = PRICES_PATH) -> dict:
    return yaml.safe_load(path.read_text())


def load_caps(path: Path = CAPS_PATH) -> dict:
    return yaml.safe_load(path.read_text())


def caps_for(provider: str, caps: dict) -> tuple[float, float]:
    """(cap, soft_stop) for a provider, falling back to the default."""
    c = caps.get(provider, caps["default"])
    return c["cap"], c["soft_stop"]


def tokens_from_chars(text: str) -> int:
    """Rough token count for providers where no counter is used."""
    return max(1, round(len(text) / CHARS_PER_TOKEN))


def call_cost(prices: dict, provider: str, model: str, tokens_in: int, tokens_out: int,
              batch: bool = False, cached_in: int = 0) -> float:
    """USD cost of one call. cached_in tokens are billed at the cached rate and are part of tokens_in."""
    p = prices[provider]["models"][model]
    rate_in = p["batch_in"] if batch and "batch_in" in p else p["in"]
    rate_out = p["batch_out"] if batch and "batch_out" in p else p["out"]
    if cached_in and "cached_in" not in p:
        raise BudgetError(f"{model} has no cached price")
    cached_rate = p.get("cached_in", rate_in)
    return ((tokens_in - cached_in) * rate_in + cached_in * cached_rate + tokens_out * rate_out) / 1e6


def read_ledger(path: Path = LEDGER_PATH) -> list[dict]:
    if not path.exists():
        return []
    text = path.read_text()
    text = text[: text.rfind("\n") + 1]  # drop a row that another process is still writing
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def spent(provider: str, path: Path = LEDGER_PATH) -> float:
    """Total USD recorded for a provider across every notebook."""
    return sum(r["usd"] for r in read_ledger(path) if r["provider"] == provider)


def round_up_to_cent(usd: float) -> float:
    """Round up to the next cent, so the printed total is never below the plan. Float noise is removed first, so a total
    that is a whole number of cents (0.03 summed as 0.030000000000000002) is kept as it is."""
    return math.ceil(round(usd * 100, 6)) / 100


def dry_run_table(plan: list[PlanLine | PodLine], prices: dict, ledger_path: Path | None = LEDGER_PATH,
                  caps: dict | None = None) -> tuple[str, dict[str, float]]:
    """Return the printable dry-run table and the planned USD per provider.

    ledger_path=None means an empty ledger, so the table is the same on every machine (used inside notebooks).
    """
    caps = caps or load_caps()
    ledger_path = Path(ledger_path) if ledger_path else Path("/nonexistent/ledger.jsonl")
    lines = [f"{'step':<28}{'provider':<11}{'model':<20}{'calls':>7}{'tok in':>11}{'tok out':>11}{'USD':>8}"]
    per_provider: dict[str, float] = {}
    for ln in plan:
        if isinstance(ln, PodLine):
            usd = ln.hours * prices["runpod"]["hourly"][ln.gpu]
            per_provider["runpod"] = per_provider.get("runpod", 0.0) + usd
            lines.append(f"{ln.label:<28}{'runpod':<11}{ln.gpu:<20}{ln.hours:>5.1f} h{'':>10}{'':>11}{usd:>8.3f}")
            continue
        usd = ln.calls * call_cost(prices, ln.provider, ln.model, ln.tokens_in, ln.tokens_out, ln.batch)
        per_provider[ln.provider] = per_provider.get(ln.provider, 0.0) + usd
        lines.append(f"{ln.label:<28}{ln.provider:<11}{ln.model:<20}{ln.calls:>7,}"
                     f"{ln.calls * ln.tokens_in:>11,}{ln.calls * ln.tokens_out:>11,}{usd:>8.3f}")
    lines.append("")
    lines.append(f"{'provider':<11}{'this plan':>10}{'in ledger':>11}{'total':>8}{'soft stop':>11}{'cap':>6}{'left to cap':>13}")
    for prov, usd in per_provider.items():
        before = spent(prov, ledger_path)
        cap, soft = caps_for(prov, caps)
        lines.append(f"{prov:<11}{usd:>10.3f}{before:>11.3f}{before + usd:>8.3f}{soft:>11.1f}{cap:>6.1f}"
                     f"{cap - before - usd:>13.3f}")
    return "\n".join(lines), per_provider


class BudgetGuard:
    """Gate every paid call. Build one per run, print the dry run, then call check() and record().

    Rules on top of the per-provider caps in caps.yaml:
    - a full run needs a recorded pilot for the same notebook in the ledger (pilot=True rows);
    - the run's own spend may not pass the total printed by its dry run (CONFIRM_SPEND is the run-level cap);
    - a pod launch is gated by check_pod() before it starts.
    """

    def __init__(self, ledger_path: Path = LEDGER_PATH, prices: dict | None = None, caps: dict | None = None,
                 pilot: bool = False, notebook: str = "", environ: dict | None = None):
        self.ledger_path = Path(ledger_path)
        self.prices = prices or load_prices()
        self.caps = caps or load_caps()
        self.pilot, self.notebook = pilot, notebook
        self.env = os.environ if environ is None else environ
        self.planned_total: float | None = None
        self.calls = 0
        self.run_usd = 0.0
        self._held: list[Reservation] = []  # worst cases of calls in flight
        self._lock = threading.RLock()  # threads share the holds, the run totals and the ledger file

    @property
    def live(self) -> bool:
        return self.env.get("LIVE") == "1"

    def dry_run(self, plan: list[PlanLine | PodLine], print_fn=print, ignore_ledger: bool = False) -> float:
        """Print the cost table. Always allowed, never sends anything. Returns the planned total."""
        table, per_provider = dry_run_table(plan, self.prices, None if ignore_ledger else self.ledger_path, self.caps)
        print_fn(table)
        self.planned_total = round_up_to_cent(sum(per_provider.values()))
        print_fn(f"\nTo send this for real: LIVE=1 CONFIRM_SPEND={self.planned_total:.2f}"
                 + ("  (pilot mode: capped at "
                    f"{PILOT_MAX_CALLS} calls and {PILOT_MAX_USD:.2f} USD)" if self.pilot else ""))
        return self.planned_total

    def has_pilot(self) -> bool:
        """True if the ledger holds a pilot row for this notebook."""
        return any(r.get("pilot") and r.get("notebook") == self.notebook for r in read_ledger(self.ledger_path))

    def authorise(self) -> None:
        """Raise unless LIVE=1, a dry run was printed, CONFIRM_SPEND matches it, and (for a full run) a pilot is recorded."""
        if not self.live:
            raise LiveNotEnabled("LIVE=1 is not set: cache only.")
        if self.planned_total is None:
            raise DryRunRequired("Print the dry-run table first (guard.dry_run(plan)).")
        if self.env.get("CONFIRM_SPEND") != f"{self.planned_total:.2f}":
            raise DryRunRequired(f"CONFIRM_SPEND must equal the printed total {self.planned_total:.2f}.")
        if not self.pilot and not self.has_pilot():
            raise DryRunRequired(f"No recorded pilot for notebook '{self.notebook}': run the pilot first.")

    def _limits(self, provider: str) -> tuple[float, float]:
        return caps_for(provider, self.caps)

    def _check_ledger_ends_in_newline(self) -> None:
        """Stop if the ledger ends mid-row. Another process may still be writing, so look again after 0.2 s."""
        def torn() -> bool:
            raw = Path(self.ledger_path).read_bytes() if Path(self.ledger_path).exists() else b""
            return bool(raw) and not raw.endswith(b"\n")
        if torn():
            time.sleep(0.2)
            if torn():
                raise BudgetError("ledger ends mid-row: fix it by hand")

    def reserve(self, provider: str, model: str, tokens_in: int, max_tokens: int, batch: bool = False) -> Reservation:
        """Hold the worst case of one call (tokens_in estimate, max_tokens out) before it is sent. Thread-safe.

        Raise BudgetExceeded if the hold would pass the provider's soft stop or cap (ledger plus holds), the run's
        confirmed total (run spend plus holds), or the pilot limits. Settle the hold with record(), or give it back
        with release() if the call failed before it could be billed.
        """
        if not (tokens_in >= 0) or not (max_tokens >= 1):
            raise ValueError(f"tokens_in must be 0 or more and max_tokens 1 or more, not {tokens_in!r} and {max_tokens!r}")
        with self._lock:
            self.authorise()
            self._check_ledger_ends_in_newline()
            worst = call_cost(self.prices, provider, model, tokens_in, max_tokens, batch)
            cap, soft = self._limits(provider)
            so_far = spent(provider, self.ledger_path)
            held_here = sum(r.usd for r in self._held if r.provider == provider)
            if so_far + held_here + worst > min(soft, cap):
                raise BudgetExceeded(f"{provider}: spent {so_far:.2f} + in flight {held_here:.4f} + worst case {worst:.4f} "
                                     f"would pass the soft stop of {soft:.2f} USD.")
            run_cap = max(self.planned_total, 0.01)  # the printed total is rounded to a penny
            in_run = self.run_usd + sum(r.usd for r in self._held)
            if in_run + worst > run_cap:
                raise BudgetExceeded(f"This run has spent or holds {in_run:.4f} USD; worst case {worst:.4f} would pass "
                                     f"its confirmed total of {run_cap:.2f} USD.")
            if self.pilot and (self.calls + len(self._held) + 1 > PILOT_MAX_CALLS or in_run + worst > PILOT_MAX_USD):
                raise BudgetExceeded(f"Pilot limit reached ({PILOT_MAX_CALLS} calls or {PILOT_MAX_USD:.2f} USD).")
            held = Reservation(provider, model, worst)
            self._held.append(held)
            return held

    def release(self, held: Reservation) -> None:
        """Give back a hold whose call was not billed (for example HTTP 429). Releasing twice does nothing."""
        with self._lock:
            if any(r is held for r in self._held):
                self._held = [r for r in self._held if r is not held]

    def check(self, provider: str, model: str, tokens_in: int, max_tokens: int, batch: bool = False) -> float:
        """Older name kept for existing callers: reserve the worst case and return it. record() settles the hold."""
        return self.reserve(provider, model, tokens_in, max_tokens, batch).usd

    def check_pod(self, gpu: str, hours: float) -> float:
        """Gate a pod launch: hours at the hourly rate must fit under the RunPod soft stop. Call before starting a pod,
        and again with the hours still to run while it is up. Returns the cost of those hours."""
        self.authorise()
        self._check_ledger_ends_in_newline()
        cost = hours * self.prices["runpod"]["hourly"][gpu]
        cap, soft = self._limits("runpod")
        so_far = spent("runpod", self.ledger_path)
        if so_far + cost > soft:
            raise BudgetExceeded(f"runpod: spent {so_far:.2f} + {hours:.2f} h on {gpu} ({cost:.2f}) would pass the soft stop of {soft:.2f} USD.")
        if hours > MAX_POD_HOURS:
            raise BudgetExceeded(f"A pod may run at most {MAX_POD_HOURS} hours.")
        return cost

    def record(self, provider: str, model: str, tokens_in: int, tokens_out: int, batch: bool = False,
               cached_in: int = 0, notebook: str = "", note: str = "", reservation: Reservation | None = None,
               usd: float | None = None) -> float:
        """Add the actual usage of a finished call to the ledger and settle its hold. Returns USD.

        usd: the provider's own charge, when it gives one; otherwise the price table is used.
        reservation: the hold from reserve(). Without it (callers that use check()), the smallest hold for the same
        provider and model is settled, so the holds left are never smaller than the calls still in flight.
        """
        with self._lock:
            if usd is None:
                usd = call_cost(self.prices, provider, model, tokens_in, tokens_out, batch, cached_in)
            if not math.isfinite(usd):  # a NaN row would make every later total NaN, and NaN passes every limit check
                raise ValueError(f"record(): the cost {usd!r} is not a finite number; nothing is written and the hold is kept")
            if reservation is None:
                same = [r for r in self._held if r.provider == provider and r.model == model]
                reservation = min(same, key=lambda r: r.usd) if same else None
            if reservation is not None:
                self._held = [r for r in self._held if r is not reservation]
            self._append({"provider": provider, "model": model, "tokens_in": tokens_in, "tokens_out": tokens_out,
                          "batch": batch, "usd": usd, "pilot": self.pilot, "notebook": notebook or self.notebook,
                          "note": note})
            self.calls += 1
            self.run_usd += usd
            cap, _ = self._limits(provider)
            if spent(provider, self.ledger_path) > cap:
                raise BudgetExceeded(f"{provider} is over the {cap:.2f} USD cap.")
            return usd

    def record_pod(self, hours: float, rate_per_hour: float, notebook: str = "", note: str = "") -> float:
        """Add RunPod time (pod start to stop) to the ledger."""
        usd = hours * rate_per_hour
        if not math.isfinite(usd):
            raise ValueError(f"record_pod(): the cost {usd!r} is not a finite number; nothing is written")
        with self._lock:
            self._append({"provider": "runpod", "model": "pod", "hours": hours, "usd": usd, "pilot": self.pilot,
                          "notebook": notebook or self.notebook, "note": note})
            self.run_usd += usd
        return usd

    def _append(self, row: dict) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self.ledger_path.open("a") as f:
            f.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), **row}) + "\n")
