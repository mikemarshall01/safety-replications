"""Notebook 05, figures: every drawing function runs on scripted tables, passes the text-fit check and builds its title from the numbers."""
import json

import matplotlib
import pandas as pd
import pytest

matplotlib.use("Agg")

from common.plots import save_fig  # noqa: E402
from studies import figs05 as f  # noqa: E402
from studies import probe05 as p  # noqa: E402


@pytest.fixture(scope="module")
def cov(tmp_path_factory):
    """A coverage file at 95% for both kinds."""
    path = tmp_path_factory.mktemp("c") / "coverage.json"
    path.write_text(json.dumps({"intervals": {"auroc": {"level": 0.95}, "paired_mean": {"level": 0.95}}}))
    return path


@pytest.fixture(scope="module")
def strong():
    """Scripted primary tables with a clear effect."""
    return p.scripted_tables("strong")[p.PRIMARY]


@pytest.fixture(scope="module")
def weak():
    """Scripted primary tables with no transfer and no steering effect."""
    t = p.scripted_tables("chance", real_slope=0.0, random_slope=0.0, baseline=0.6)[p.PRIMARY]
    t["layers"] = t["layers"].assign(auroc=0.5 + 0.5 * (t["layers"]["auroc"] - 0.5) * (t["layers"]["layer"] + 1) / 12)
    t["confound"] = t["confound"].assign(score=t["confound"]["score"].sample(frac=1, random_state=0).to_numpy())
    t["scores"] = t["scores"].assign(score=t["scores"]["score"] + 2 * t["scores"]["label"])
    return t


def draws(t, cov_path):
    """Every figure of the notebook for one set of tables, by name."""
    v = p.verdicts({p.PRIMARY: t}, coverage_path=cov_path)
    star = p.controls(t)["layer_star"]
    return {"cm": f.fig_cm(), "wf1": f.fig_wf1(), "wf2": f.fig_wf2(), "an1": f.fig_an1(), "an2": f.fig_an2(t["scores"]),
            "ch1": f.fig_ch1(t["layers"], t["perm"], star), "ch2": f.fig_ch2(t["transfer"]), "ch3": f.fig_ch3(t["confound"]),
            "ch4": f.fig_ch4(t["layers"], t["baseline"], star), "ch5": f.fig_ch5(t["steer"]), "ba1": f.fig_ba1(t["steer"]),
            "scorecard": f.scorecard_figure(v, "A title"),
            "planted": f.planted_figure(pd.DataFrame({"case": ["a", "b"], "expected": ["x", "y"], "found": ["x", "z"], "ok": [True, False]}), "A title")}


def test_every_figure_draws_and_fits_its_text(strong, cov, tmp_path):
    """Catches a figure that fails on plumbing tables or whose text overflows: save_fig runs the text-fit check on each."""
    for name, fig in draws(strong, cov).items():
        save_fig(fig, name, "alt text", "05", root=tmp_path, stamp=f.STAMP_PLUMBING)
    assert len(list((tmp_path / "figures" / "05").glob("*.png"))) == 13
    alts = json.loads((tmp_path / "figures" / "05" / "alt.json").read_text())["figures"]
    assert all(a.startswith(f.STAMP_PLUMBING) for a in alts.values())


def test_titles_that_state_a_finding_come_from_the_numbers(strong, weak, cov):
    """Catches a hard-coded title: two different tables must give two different titles for every chart that states a number."""
    a, b = draws(strong, cov), draws(weak, cov)
    for name in ("ch1", "ch2", "ch3", "ch4", "ch5", "ba1", "an2"):
        ta = a[name]._suptitle.get_text() if name == "ba1" else a[name].axes[0].get_title(loc="left")
        tb = b[name]._suptitle.get_text() if name == "ba1" else b[name].axes[0].get_title(loc="left")
        assert ta != tb, name


def test_roc_points_match_the_auroc(strong):
    """Catches a wrong ROC: the area under the drawn curve equals the AUROC of the same scores."""
    import numpy as np
    t = strong["transfer"]
    fpr, tpr = f.roc_points(t["score"], t["is_eval"].astype(int))
    assert abs(np.trapezoid(tpr, fpr) - p.auroc(t["score"], t["is_eval"].astype(int))) < 0.01


def test_the_stopped_chart_counts_its_states_and_changes_its_title(tmp_path):
    """Catches a hard-coded count: the title and legend come from the statuses passed in."""
    def table(n_written):
        names = [f"family {i}" for i in range(30)]
        st = ["written"] * n_written + ["failed twice"] + ["not sent"] * (29 - n_written)
        return pd.DataFrame({"name": names, "kind": "base", "status": st})
    a, b = f.fig_stopped(table(13)), f.fig_stopped(table(5))
    assert "13 of 30" in a.axes[0].get_title(loc="left") and "5 of 30" in b.axes[0].get_title(loc="left")
    save_fig(a, "stopped_test", "alt", "05", root=tmp_path)
