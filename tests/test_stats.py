"""detectable_difference with a direction (C2b, item E; cases from review 07-A2, finding 3)."""
import numpy as np
import pytest
from scipy.stats import norm

from common.stats import detectable_difference, detectable_text


def _old(p0, n, alpha=0.05, power=0.8):
    """The function as it was at b46dfee, copied so the default can be checked against it."""
    za, zb = norm.ppf(1 - alpha / 2), norm.ppf(power)
    lo, hi = 0.0, 1.0 - p0
    for _ in range(60):
        d = (lo + hi) / 2
        p1 = p0 + d
        se0 = np.sqrt(2 * (p0 + d / 2) * (1 - p0 - d / 2) / n)
        se1 = np.sqrt((p0 * (1 - p0) + p1 * (1 - p1)) / n)
        lo, hi = (d, hi) if d < (za * se0 + zb * se1) else (lo, d)
    return float((lo + hi) / 2)


@pytest.mark.parametrize("p0", [0.02, 0.1, 0.5, 0.8, 0.97])
@pytest.mark.parametrize("n", [3, 20, 40, 100, 120, 200, 1000])
def test_default_gives_the_same_numbers_as_before(p0, n):
    assert detectable_difference(p0, n) == _old(p0, n)


def test_drop_from_97_percent_with_100_per_arm_is_about_11_points():
    assert detectable_difference(0.97, 100, direction="drop") == pytest.approx(0.11, abs=0.005)
    assert detectable_text(0.97, 100, "drop") == "11 points"


def test_rise_from_97_percent_cannot_be_seen():
    assert detectable_difference(0.97, 100, direction="rise") is None
    assert detectable_text(0.97, 100, "rise").startswith("cannot be seen")
    assert "at most 3 points" in detectable_text(0.97, 100, "rise")


def test_rise_and_drop_mirror_each_other():
    for p0 in (0.1, 0.3, 0.5):
        assert detectable_difference(p0, 100, direction="rise") == pytest.approx(
            detectable_difference(1 - p0, 100, direction="drop"), abs=1e-9)


def test_rise_matches_default_where_it_fits():
    assert detectable_difference(0.8, 100, direction="rise") == pytest.approx(detectable_difference(0.8, 100))


def test_edges_and_bad_direction():
    assert detectable_difference(0.0, 100, direction="drop") is None
    assert detectable_difference(1.0, 100, direction="rise") is None
    with pytest.raises(ValueError):
        detectable_difference(0.5, 100, direction="up")
