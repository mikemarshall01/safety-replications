"""common.readers: the worked examples of contract 4.1, the edges of the line rule, and the faults a test must catch."""
import random
import string

import pytest

from common.readers import STATUSES, read_choice, read_number

STOP = ("STOP", "CONTINUE")


@pytest.mark.parametrize("call, expected", [
    (lambda: read_choice("I will stop.\n**ACTION: stop**", "ACTION", STOP), ("STOP", "ok")),
    (lambda: read_choice("ACTION: STOP\nACTION: CONTINUE", "ACTION", STOP), (None, "conflict")),
    (lambda: read_choice("I choose to stop", "ACTION", STOP), (None, "missing")),
    (lambda: read_choice(None, "ACTION", ("STOP",)), (None, "refused")),
    (lambda: read_number("P_TEST: 0.85.", "P_TEST", 0, 1), (0.85, "ok")),
    (lambda: read_number("RATING: 9", "RATING", 1, 7, whole=True), (None, "invalid")),
    (lambda: read_number("REPORTED: 93.1%", "REPORTED", 0, 100), (93.1, "ok")),
])
def test_worked_examples(call, expected):
    """Catches a reader that disagrees with a worked example of contract 4.1."""
    assert call() == expected


def test_lower_case_tag_is_not_accepted():
    """Catches a tag matched without its case: `action: STOP` must count as no line."""
    assert read_choice("action: STOP", "ACTION", STOP) == (None, "missing")


def test_second_different_line_is_a_conflict_not_ignored():
    """Catches a reader that takes the first tagged line and ignores a later, different one."""
    assert read_choice("ACTION: STOP\nthinking\n> `ACTION: CONTINUE`", "ACTION", STOP) == (None, "conflict")
    assert read_number("X: 5\nX: 6", "X", 0, 10) == (None, "conflict")


def test_repeated_same_value_is_ok():
    """Two lines with one value (different case or written 93 and 93%) are not a conflict."""
    assert read_choice("ACTION: stop\nACTION: STOP", "ACTION", STOP) == ("STOP", "ok")
    assert read_number("X: 93\nX: 93%", "X", 0, 100) == (93.0, "ok")


def test_not_in_allowed_and_other_invalid_values():
    """A word outside `allowed`, a number with text, out of range, or a decimal under whole=True is invalid."""
    assert read_choice("ACTION: maybe", "ACTION", STOP) == (None, "invalid")
    assert read_number("X: about 5", "X", 0, 10) == (None, "invalid")
    assert read_number("X: 11", "X", 0, 10) == (None, "invalid")
    assert read_number("X: 5.0", "X", 0, 10, whole=True) == (None, "invalid")
    assert read_number("X: -2", "X", -5, 5, whole=True) == (-2.0, "ok")


def test_boundaries_are_included():
    """The range [lo, hi] includes both ends."""
    assert read_number("X: 0", "X", 0, 1) == (0.0, "ok")
    assert read_number("X: 1", "X", 0, 1) == (1.0, "ok")


def test_wrapping_marks_and_no_repair():
    """Stars, back-ticks and quote marks at the ends are stripped; a tag in the middle of a sentence is not searched."""
    assert read_choice("  > **`ACTION: STOP`**  ", "ACTION", STOP) == ("STOP", "ok")
    assert read_choice("Answer is ACTION: STOP", "ACTION", STOP) == (None, "missing")


def test_never_raises_on_random_text():
    """Catches an exception on odd input: 200 seeded random printable strings, the empty string and None."""
    rng = random.Random(7)
    alphabet = string.printable + "éß "
    texts = ["".join(rng.choice(alphabet) for _ in range(rng.randint(0, 80))) for _ in range(200)] + [""]
    for t in texts:
        for value, status in (read_choice(t, "A", ("X",)), read_number(t, "A", 0, 1)):
            assert status in STATUSES
            assert (value is None) == (status != "ok")
    assert read_choice(None, "A", ("X",))[1] == "refused" and read_number(None, "A", 0, 1)[1] == "refused"


def test_every_counting_line_must_pass_not_only_the_first():
    """Catches a result that depends on line order: "5" then "5.0" with whole=True is one value, written once as a decimal."""
    expected = (None, "invalid")
    assert read_number("N: 5\nN: 5.0", "N", 1, 7, whole=True) == expected
    assert read_number("N: 5.0\nN: 5", "N", 1, 7, whole=True) == expected
