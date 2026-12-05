"""The executor: the secret scan reads text and source but not picture data, the host name fails the run, PNGs keep
their exact colours, and saved figures in figures/NN/ are left alone."""
import base64
import io
import sys

import matplotlib.pyplot as plt
import nbformat
import numpy as np
from PIL import Image

import common.plots as plots
import scripts.execute_notebook as ex

KEY = "AIza" + "B" * 35  # a planted key in the Google format, made up for this test


def notebook(source: str = "x = 1", text: str = "", png: bytes | None = None):
    cell = nbformat.v4.new_code_cell(source)
    if text:
        cell.outputs.append(nbformat.v4.new_output("stream", name="stdout", text=text))
    if png:
        cell.outputs.append(nbformat.v4.new_output("display_data", data={"image/png": base64.b64encode(png).decode()}))
    return nbformat.v4.new_notebook(cells=[cell])


def test_planted_key_is_found_in_a_text_output_and_in_source():
    assert ex.find_secrets(ex.text_to_scan(notebook(text=f"key {KEY}\n")), [])
    assert ex.find_secrets(ex.text_to_scan(notebook(source=f"k = '{KEY}'")), [])


def test_picture_data_is_not_scanned_and_is_kept():
    nb = notebook(png=b"not really a png " + KEY.encode())  # its base64 holds no key, so plant the key in the data field
    nb.cells[0].outputs[0]["data"]["image/png"] = KEY
    assert ex.find_secrets(ex.text_to_scan(nb), []) == []
    assert nb.cells[0].outputs[0]["data"]["image/png"] == KEY  # the scan works on a copy


def test_host_name_in_outputs_is_found_as_a_word_only():
    assert ex.host_name_found("| Machine | ExampleHost (Linux) |", host="ExampleHost")
    assert ex.host_name_found("collected on examplehost.local", host="ExampleHost.local")
    assert not ex.host_name_found("| Machine | my PC (RTX 3080) |", host="ExampleHost")
    assert not ex.host_name_found("a pc ran it", host="pc")  # too short to tell from ordinary words


def test_compression_keeps_every_pixel_and_colour():
    fig, ax = plots.new_fig("half")
    for i in range(4):
        ax.plot(np.arange(5), np.arange(5) * i, **plots.series_style(i))
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200)
    plt.close(fig)
    before = buf.getvalue()
    after = ex.compress_png(before)
    a, b = (np.asarray(Image.open(io.BytesIO(x)).convert("RGBA")) for x in (before, after))
    assert a.shape == b.shape and (a == b).all()
    assert len(after) <= len(before)


def test_run_fails_on_a_planted_key_and_leaves_saved_figures_alone(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ex, "ROOT", tmp_path)
    figs = tmp_path / "figures" / "98"
    figs.mkdir(parents=True)
    saved = figs / "chart.png"
    Image.new("RGB", (40, 20), "#0072B2").save(saved)
    before = saved.read_bytes()
    clean = tmp_path / "98_clean.py"
    clean.write_text("# %%\nprint('hello')\n")
    leaky = tmp_path / "98_leaky.py"
    leaky.write_text(f"# %%\nprint('{KEY}')\n")
    monkeypatch.setattr(sys, "argv", ["x", str(clean), "--out", str(tmp_path / "clean.ipynb")])
    assert ex.main() == 0
    monkeypatch.setattr(sys, "argv", ["x", str(leaky), "--out", str(tmp_path / "leaky.ipynb")])
    assert ex.main() == 1
    assert "secret in source or outputs" in capsys.readouterr().out
    assert saved.read_bytes() == before
