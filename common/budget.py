"""Budget ledger and guard: per-provider cap, soft stop, dry-run table, pilot mode.

Rules:
- Nothing is sent unless LIVE=1 and CONFIRM_SPEND equals the total printed by the dry run.
- Before every call: spent so far + worst case of this call must stay under the soft stop.
- After every call: the real usage is added to the ledger (runs/ledger.jsonl, shared by all notebooks).
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PRICES_PATH = Path(__file__).with_name("prices.yaml")
LEDGER_PATH = ROOT / "runs" / "ledger.jsonl"
CAPS_PATH = Path(__file__).with_name("caps.yaml")
PILOT_MAX_CALLS = 20
PILOT_MAX_USD = 1.0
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
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def spent(provider: str, path: Path = LEDGER_PATH) -> float:
    """Total USD recorded for a provider across every notebook."""
    return sum(r["usd"] for r in read_ledger(path) if r["provider"] == provider)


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

    @property
    def live(self) -> bool:
        return self.env.get("LIVE") == "1"

    def dry_run(self, plan: list[PlanLine | PodLine], print_fn=print, ignore_ledger: bool = False) -> float:
        """Print the cost table. Always allowed, never sends anything. Returns the planned total."""
        table, per_provider = dry_run_table(plan, self.prices, None if ignore_ledger else self.ledger_path, self.caps)
        print_fn(table)
        self.planned_total = round(sum(per_provider.values()), 2)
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

    def check(self, provider: str, model: str, tokens_in: int, max_tokens: int, batch: bool = False) -> float:
        """Raise unless the worst case of this call stays under the soft stop and the run has not used its total."""
        self.authorise()
        _, soft = self._limits(provider)
        worst = call_cost(self.prices, provider, model, tokens_in, max_tokens, batch)
        so_far = spent(provider, self.ledger_path)
        if so_far + worst > soft:
            raise BudgetExceeded(f"{provider}: spent {so_far:.2f} + worst case {worst:.4f} would pass the soft stop of {soft:.2f} USD.")
        run_cap = max(self.planned_total, 0.01)  # the printed total is rounded to a penny
        if self.run_usd >= run_cap:
            raise BudgetExceeded(f"This run has spent its confirmed total of {run_cap:.2f} USD.")
        if self.pilot and (self.calls + 1 > PILOT_MAX_CALLS or self.run_usd + worst > PILOT_MAX_USD):
            raise BudgetExceeded(f"Pilot limit reached ({PILOT_MAX_CALLS} calls or {PILOT_MAX_USD:.2f} USD).")
        return worst

    def check_pod(self, gpu: str, hours: float) -> float:
        """Gate a pod launch: hours at the hourly rate must fit under the RunPod soft stop. Call before starting a pod,
        and again with the hours still to run while it is up. Returns the cost of those hours."""
        self.authorise()
        cost = hours * self.prices["runpod"]["hourly"][gpu]
        cap, soft = self._limits("runpod")
        so_far = spent("runpod", self.ledger_path)
        if so_far + cost > soft:
            raise BudgetExceeded(f"runpod: spent {so_far:.2f} + {hours:.2f} h on {gpu} ({cost:.2f}) would pass the soft stop of {soft:.2f} USD.")
        if hours > MAX_POD_HOURS:
            raise BudgetExceeded(f"A pod may run at most {MAX_POD_HOURS} hours.")
        return cost

    def record(self, provider: str, model: str, tokens_in: int, tokens_out: int, batch: bool = False,
               cached_in: int = 0, notebook: str = "", note: str = "") -> float:
        """Add the actual usage of a finished call to the ledger. Returns USD."""
        usd = call_cost(self.prices, provider, model, tokens_in, tokens_out, batch, cached_in)
        self._append({"provider": provider, "model": model, "tokens_in": tokens_in, "tokens_out": tokens_out,
                      "batch": batch, "usd": usd, "pilot": self.pilot, "notebook": notebook or self.notebook, "note": note})
        self.calls += 1
        self.run_usd += usd
        cap, _ = self._limits(provider)
        if spent(provider, self.ledger_path) > cap:
            raise BudgetExceeded(f"{provider} is over the {cap:.2f} USD cap.")
        return usd

    def record_pod(self, hours: float, rate_per_hour: float, notebook: str = "", note: str = "") -> float:
        """Add RunPod time (pod start to stop) to the ledger."""
        usd = hours * rate_per_hour
        self._append({"provider": "runpod", "model": "pod", "hours": hours, "usd": usd, "pilot": self.pilot,
                      "notebook": notebook or self.notebook, "note": note})
        self.run_usd += usd
        return usd

    def _append(self, row: dict) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self.ledger_path.open("a") as f:
            f.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), **row}) + "\n")
