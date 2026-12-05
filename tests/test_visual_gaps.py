"""Wiring that had no test (review K10). Each test fails if the line it names is taken out."""
import socket
import sys

import nbformat
from matplotlib.text import Text

import common.plots as plots
import scripts.execute_notebook as ex

KEY = "AIza" + "B" * 35  # a planted key in the Google format, made up for this test
LONG = "Seed s0 had every training pair right by epoch 160, and the new pairs right only by the very late epoch 11,600"


def test_a_key_in_an_html_svg_or_markdown_output_is_found():
    for kind in ("text/html", "image/svg+xml", "text/markdown"):
        cell = nbformat.v4.new_code_cell("x = 1")
        cell.outputs.append(nbformat.v4.new_output("display_data", data={kind: f"<p>{KEY}</p>"}))
        assert ex.find_secrets(ex.text_to_scan(nbformat.v4.new_notebook(cells=[cell])), []), kind


def test_run_fails_when_an_output_holds_the_host_name(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ex, "ROOT", tmp_path)
    monkeypatch.setattr(socket, "gethostname", lambda: "ExampleHost")
    src = tmp_path / "98_host.py"
    src.write_text("# %%\nprint('collected on examplehost (Linux)')\n")  # lower case on purpose
    monkeypatch.setattr(sys, "argv", ["x", str(src), "--out", str(tmp_path / "host.ipynb")])
    assert ex.main() == 1
    assert "host name" in capsys.readouterr().out
    assert not (tmp_path / "host.ipynb").exists()


def test_host_name_inside_a_longer_word_is_not_a_hit():
    assert not ex.host_name_found("examplehosting is a word", host="ExampleHost")


def test_save_fig_puts_even_fixed_breaks_into_a_long_title(tmp_path):
    fig, ax = plots.new_fig("half")
    plots.takeaway_title(ax, LONG)
    ax.plot([0, 1], [0, 1])
    plots.save_fig(fig, "t", "a line", "99", root=tmp_path)
    title = next(t for t in ax.findobj(Text) if t.get_text().replace("\n", " ") == LONG)
    lines = title.get_text().split("\n")
    assert len(lines) >= 2 and not title.get_wrap()  # save_fig fixed the breaks; nothing re-wraps at another dpi
    assert max(map(len, lines)) - min(map(len, lines)) <= 12  # even lines, no short last line
