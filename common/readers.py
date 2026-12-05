"""Strict readers for one typed reply line such as `ACTION: STOP`. Nothing is repaired and nothing is searched but the tagged lines."""
import re

STATUSES = ("ok", "refused", "missing", "conflict", "invalid")
_STRIP = " \t\r\n\f\v*`>"  # white space and the markdown marks a model may wrap around a line
_NUMBER = re.compile(r"-?\d+(\.\d+)?%?")


def _tagged_values(text: str, tag: str) -> list[str]:
    """The captured value of every line that reads `TAG: value` once the wrapping marks are stripped (tag case exact)."""
    line_re = re.compile(re.escape(tag) + r":\s*(.+?)\s*\.?")
    found = []
    for line in text.splitlines():
        m = line_re.fullmatch(line.strip(_STRIP))
        if m:
            found.append(m.group(1))
    return found


def _read(text: str | None, tag: str, normalise, check):
    """Shared status logic. normalise(raw) gives the form compared for conflicts; check(raw) gives the value or None."""
    if text is None:
        return None, "refused"
    raws = _tagged_values(text, tag)
    if not raws:
        return None, "missing"
    if len({normalise(r) for r in raws}) > 1:
        return None, "conflict"
    checked = [check(r) for r in raws]  # every counting line must pass, so "5" then "5.0" with whole=True is invalid
    return (checked[0], "ok") if all(v is not None for v in checked) else (None, "invalid")


def read_choice(text: str | None, tag: str, allowed: tuple[str, ...]) -> tuple[str | None, str]:
    """Read `TAG: word`; the word, upper-cased, must be one of `allowed` (given in upper case)."""
    return _read(text, tag, str.upper, lambda raw: raw.upper() if raw.upper() in allowed else None)


def read_number(text: str | None, tag: str, lo: float, hi: float, whole: bool = False) -> tuple[float | None, str]:
    """Read `TAG: 0.85` or `TAG: 85%`; the number must lie in [lo, hi], and have no decimal point if `whole`."""
    def as_float(raw: str):
        return float(raw.rstrip("%")) if _NUMBER.fullmatch(raw) else None

    def check(raw: str):
        value = as_float(raw)
        if value is None or (whole and "." in raw) or not lo <= value <= hi:
            return None
        return value

    def normalise(raw: str):
        value = as_float(raw)
        return raw if value is None else value

    return _read(text, tag, normalise, check)
