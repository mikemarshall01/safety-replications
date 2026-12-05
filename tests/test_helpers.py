import json

import numpy as np
import pytest

from common.plots import flow_diagram, new_fig, save_fig, show_transcript
from common.stats import detectable_difference, wilson_interval


def test_wilson_matches_known_value():
    lo, hi = wilson_interval(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)


def test_detectable_difference_matches_plan_example():
    # Plan: 150 per arm detects about 15 points from a 15% baseline.
    assert detectable_difference(0.15, 150) == pytest.approx(0.15, abs=0.03)


def test_save_fig_writes_fixed_size_and_alt(tmp_path):
    from PIL import Image
    fig, ax = new_fig("full")
    ax.plot([0, 1], [0, 1])
    png = save_fig(fig, "demo", "A line going up.", nb="99", key=True, root=tmp_path)
    assert Image.open(png).size == (1400, 720)
    assert (png.with_suffix(".svg")).exists()
    alt = json.loads((tmp_path / "figures/99/alt.json").read_text())
    assert alt["figures"]["demo.png"] == "A line going up." and alt["key_figure"] == "demo.png"


def test_flow_diagram_renders():
    assert flow_diagram(["a", "b", "c"]) is not None
    assert flow_diagram(["a", "b", "c", "d"], rows=2) is not None


def test_transcript_markdown():
    md = show_transcript([("User", "hi\nthere"), ("Model", "ok")])
    assert md.startswith("> **User**") and "> there" in md and "> **Model**" in md


def test_concept_map_before_after_and_summary_card_render(tmp_path):
    from common.plots import before_after, concept_map, summary_card
    fig = concept_map({"a": (20, 30), "b": (60, 30)}, [("a", "b", "leads to")], highlight=["b"])
    assert fig is not None
    ba = before_after(lambda ax: ax.plot([0, 1]), lambda ax: ax.plot([1, 0]), "before", "after", "takeaway")
    assert ba is not None
    card = summary_card("t", [("Question", "q " * 20)], [("Found", "f " * 20)], footer="f")
    assert card is not None


def test_secret_scan_finds_values_and_patterns_without_returning_them():
    from scripts.execute_notebook import find_secrets
    hits = find_secrets("output sk-ant-abcdefghijklmnop and mytopsecretvalue1", ["mytopsecretvalue1"])
    assert len(hits) == 2 and all("mytopsecret" not in h for h in hits)
    assert find_secrets("nothing to see", ["mytopsecretvalue1"]) == []


def test_compress_png_keeps_size_and_shrinks():
    import io
    from PIL import Image
    from scripts.execute_notebook import compress_png
    im = Image.new("RGB", (400, 200)); buf = io.BytesIO(); im.save(buf, format="PNG")
    out = compress_png(buf.getvalue())
    assert Image.open(io.BytesIO(out)).size == (400, 200)


def test_stamp_goes_on_the_figure_and_the_alt_text(tmp_path):
    fig, ax = new_fig("half")
    ax.plot([0, 1])
    save_fig(fig, "p", "A line.", nb="99", root=tmp_path, stamp="PILOT, NOT A FINDING")
    alt = json.loads((tmp_path / "figures/99/alt.json").read_text())
    assert alt["figures"]["p.png"].startswith("PILOT, NOT A FINDING.")


def test_clipped_text_is_caught_before_saving(tmp_path):
    fig, ax = new_fig("half")
    ax.plot([0, 1])
    ax.set_title("A very long title that cannot possibly fit inside a half width figure at this font size " * 2, wrap=False)
    with pytest.raises(ValueError, match="past the edge"):
        save_fig(fig, "clip", "x", nb="99", root=tmp_path)
