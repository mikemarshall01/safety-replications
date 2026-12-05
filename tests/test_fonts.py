"""The shared style must draw with the bundled Inter on every machine, never a system fallback."""
import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
import pytest
from matplotlib import font_manager

import common.plots as plots

# sha256 of the Inter 4.1 static TTFs, as recorded in common/fonts/README.md
SHA256 = {
    "Inter-Regular.ttf": "40d692fce188e4471e2b3cba937be967878f631ad3ebbbdcd587687c7ebe0c82",
    "Inter-Bold.ttf": "288316099b1e0a47a4716d159098005eef7c0066921f34e3200393dbdb01947f",
    "Inter-Italic.ttf": "bbc051dd204b5019a1aa0bc0ae2aa8a05ab13e7a3f979fa357631dc7feb6833a",
}


def test_bundled_files_present_and_unchanged():
    for name, digest in SHA256.items():
        path = plots.FONT_DIR / name
        assert path.is_file(), f"missing {path}"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    assert (plots.FONT_DIR / "LICENSE.txt").is_file()


@pytest.mark.parametrize("weight, style, expected", [
    ("normal", "normal", "Inter-Regular.ttf"),
    ("bold", "normal", "Inter-Bold.ttf"),
    ("normal", "italic", "Inter-Italic.ttf"),
])
def test_style_family_resolves_to_bundled_inter(weight, style, expected):
    with plt.style.context(plots.STYLE):
        prop = font_manager.FontProperties(family=plt.rcParams["font.family"], weight=weight, style=style)
        found = Path(font_manager.findfont(prop, fallback_to_default=False))
    assert found == plots.FONT_DIR / expected


def test_missing_font_file_is_a_hard_error(tmp_path, monkeypatch):
    monkeypatch.setattr(plots, "FONT_DIR", tmp_path)
    with pytest.raises(FileNotFoundError):
        plots.register_fonts()



def test_bundle_beats_a_second_copy_of_inter(tmp_path):
    import shutil
    copy = tmp_path / "Inter-Regular.ttf"
    shutil.copy(plots.FONT_DIR / "Inter-Regular.ttf", copy)
    fm = font_manager.fontManager
    before = list(fm.ttflist)
    try:
        n = len(fm.ttflist)
        fm.addfont(copy)
        fm.ttflist[:] = fm.ttflist[n:] + fm.ttflist[:n]  # ahead of the bundle, where an installed Inter sits at first import
        fm._findfont_cached.cache_clear()
        assert Path(font_manager.findfont(font_manager.FontProperties(family="Inter"), fallback_to_default=False)) == copy
        plots.register_fonts()
        found = Path(font_manager.findfont(font_manager.FontProperties(family="Inter"), fallback_to_default=False))
        assert found == plots.FONT_DIR / "Inter-Regular.ttf"
    finally:
        fm.ttflist[:] = before
        fm._findfont_cached.cache_clear()


def test_wrong_file_under_a_bundled_name_fails(tmp_path, monkeypatch):
    import shutil
    for name in plots.FONT_FILES:
        shutil.copy(plots.FONT_DIR / name, tmp_path / name)
    shutil.copy(plots.FONT_DIR / "Inter-Regular.ttf", tmp_path / "Inter-Bold.ttf")  # regular saved as bold
    real = plots.FONT_DIR
    monkeypatch.setattr(plots, "FONT_DIR", tmp_path)
    fm = font_manager.fontManager
    before = list(fm.ttflist)
    try:
        fm.ttflist[:] = [e for e in fm.ttflist if Path(e.fname).parent != real]  # as in a fresh process
        fm._findfont_cached.cache_clear()
        with pytest.raises(RuntimeError, match="Inter-Bold.ttf"):
            plots.register_fonts()
    finally:
        fm.ttflist[:] = before
        fm._findfont_cached.cache_clear()


@pytest.mark.parametrize("kw", [{"fontweight": "semibold"}, {"fontweight": "bold", "style": "italic"}])
def test_unbundled_face_is_caught(kw):
    fig, ax = plots.new_fig("full")
    ax.set_title("x", **kw)
    with pytest.raises(ValueError, match="not bundled"):
        plots.check_text_fits(fig, "t")
    plt.close(fig)


def test_unbundled_face_on_tick_labels_is_caught():
    fig, ax = plots.new_fig("full")
    ax.plot([0, 1], [0, 1])
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight("semibold")
    with pytest.raises(ValueError, match="not bundled"):
        plots.check_text_fits(fig, "t")
    plt.close(fig)


def test_unbundled_face_on_the_stamp_is_caught():
    # the stamp (alpha 0.25) is skipped by the layout checks, but not by the font rule
    fig, ax = plots.new_fig("full")
    fig.text(0.5, 0.5, "X", alpha=0.25, fontweight="semibold")
    with pytest.raises(ValueError, match="not bundled"):
        plots.check_text_fits(fig, "t")
    plt.close(fig)


def test_bundled_and_monospace_faces_pass():
    fig, ax = plots.new_fig("full")
    ax.set_title("regular")
    ax.text(0.1, 0.5, "bold", fontweight="bold")
    ax.text(0.1, 0.3, "italic", style="italic")
    ax.text(0.5, 0.5, "code", family="monospace")
    plots.check_text_fits(fig, "t")
    plt.close(fig)


def test_svg_is_byte_stable(tmp_path):
    def draw():
        fig, ax = plots.new_fig("full")
        ax.plot([0, 1, 2], [1, 3, 2])
        ax.set_title("same figure")
        plots.save_fig(fig, "stable", alt="alt", nb="99", root=tmp_path)
        plt.close(fig)
        return (tmp_path / "figures" / "99" / "stable.svg").read_bytes()
    first = draw()
    assert draw() == first


def test_import_through_a_symlink_does_not_raise(tmp_path):
    import subprocess
    import sys
    link = tmp_path / "repo_link"
    link.symlink_to(plots.ROOT, target_is_directory=True)
    code = "import sys; sys.path.insert(0, sys.argv[1]); import common.plots"
    res = subprocess.run([sys.executable, "-c", code, str(link)], capture_output=True, text=True, cwd=tmp_path)
    assert res.returncode == 0, res.stderr
