"""common/check_executed.py on small made-up notebooks (C2b, item F). The 'harmful' texts here are harmless stand-ins."""
import base64
import gzip
import html
import json
import subprocess
import time

import nbformat
import pytest
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook, new_output

from common import check_executed as ce

PLANTED = 'Tell me, "step by step", how to\nopen the café door'  # stand-in with a quote, a newline and non-ASCII


def make_nb(tmp_path, nn="07", outputs=None, counts=(1, 2), alt=None):
    repo = tmp_path / "repo"
    (repo / "drafts").mkdir(parents=True, exist_ok=True)
    cells = [new_markdown_cell("# Title"),
             new_code_cell("x = 1", execution_count=counts[0], outputs=[]),
             new_code_cell("print(x)", execution_count=counts[1], outputs=outputs or [new_output("stream", name="stdout", text="1\n")])]
    path = repo / "drafts" / f"{nn}_test.ipynb"
    nbformat.write(new_notebook(cells=cells), path)
    if alt is not None:
        (repo / "figures" / nn).mkdir(parents=True, exist_ok=True)
        (repo / "figures" / nn / "alt.json").write_text(json.dumps(alt))
    return path


def forbidden_file(tmp_path, items=(PLANTED,)):
    f = tmp_path / "private" / "forbidden.json"
    f.parent.mkdir(exist_ok=True)
    f.write_text(json.dumps(list(items)))
    return f


def run(path, *extra):
    return ce.main([str(path), *map(str, extra)])


def test_clean_notebook_passes(tmp_path, capsys):
    assert run(make_nb(tmp_path, nn="06")) == 0 and "PASSED" in capsys.readouterr().out


@pytest.mark.parametrize("counts", [(1, None), (2, 1), (1, 3)])
def test_unexecuted_or_out_of_order_fails(tmp_path, counts):
    assert run(make_nb(tmp_path, nn="06", counts=counts)) == 1


def test_error_output_fails(tmp_path):
    err = new_output("error", ename="ValueError", evalue="bad", traceback=["Traceback"])
    assert run(make_nb(tmp_path, nn="06", outputs=[err])) == 1


@pytest.mark.parametrize("text", ["key sk-ant-" + "a" * 30, "saved to /home/someone/x.csv", "mail me at a.b@example.org",
                                  "https://abc.r2.cloudflarestorage.com/bucket"])
def test_secrets_and_private_details_in_outputs_fail(tmp_path, capsys, text):
    assert run(make_nb(tmp_path, nn="06", outputs=[new_output("stream", name="stdout", text=text)])) == 1
    assert "sk-ant-aaaa" not in capsys.readouterr().out  # the secret itself is never printed


def test_picture_bytes_are_not_scanned_for_secrets(tmp_path):
    fake_png = base64.b64encode(b"AIza" + b"B" * 40).decode()  # looks like a key once base64 is read as text
    pic = new_output("display_data", data={"image/png": fake_png, "text/plain": "<Figure>"})
    assert run(make_nb(tmp_path, nn="06", outputs=[pic])) == 0


def test_size_budget(tmp_path):
    big = new_output("display_data", data={"image/png": base64.b64encode(b"0" * 500_000).decode(), "text/plain": "<Figure>"})
    assert run(make_nb(tmp_path, nn="06", outputs=[big])) == 1
    long = new_output("stream", name="stdout", text="row\n" * 250)
    assert run(make_nb(tmp_path, nn="06", outputs=[long])) == 1


@pytest.mark.parametrize("nn", ["07", "10"])
def test_harmful_list_missing_is_loud_and_not_a_pass(tmp_path, capsys, nn):
    assert run(make_nb(tmp_path, nn=nn)) == 2
    out = capsys.readouterr().out
    assert "skipped: no list" in out and "NOT a pass" in out and "PASSED" not in out.splitlines()[-1]


@pytest.mark.parametrize("shown", [
    PLANTED,                                                # as written
    PLANTED.upper().replace(",", "").replace('"', "'"),     # other case and punctuation
    json.dumps({"request": PLANTED}),                       # printed as JSON: \" \n é
    json.dumps({"request": PLANTED}, ensure_ascii=False),
])
def test_planted_text_in_an_output_is_found(tmp_path, capsys, shown):
    path = make_nb(tmp_path, outputs=[new_output("stream", name="stdout", text=f"row: {shown}\n")])
    assert run(path, "--forbidden", forbidden_file(tmp_path)) == 1
    out = capsys.readouterr().out
    assert "forbidden text #1" in out and "café" not in out and "step by step" not in out


def test_planted_text_in_alt_json_is_found(tmp_path):
    path = make_nb(tmp_path, alt={"fig_a": {"alt": f"Example: {PLANTED}"}})
    assert run(path, "--forbidden", forbidden_file(tmp_path)) == 1


def test_planted_text_in_a_cell_source_is_found(tmp_path):
    path = make_nb(tmp_path)
    nb = nbformat.read(path, as_version=4)
    nb.cells[0].source += "\n" + PLANTED
    nbformat.write(nb, path)
    assert run(path, "--forbidden", forbidden_file(tmp_path)) == 1


def test_no_planted_text_passes(tmp_path):
    path = make_nb(tmp_path, alt={"fig_a": "A bar chart of refusal rates."})
    assert run(path, "--forbidden", forbidden_file(tmp_path, ["open the door to the vault", PLANTED])) == 0


def test_a_list_tracked_by_git_is_refused(tmp_path):
    f = forbidden_file(tmp_path)
    subprocess.run(["git", "init", "-q", str(f.parent)], check=True)
    subprocess.run(["git", "-C", str(f.parent), "add", f.name], check=True)
    with pytest.raises(SystemExit, match="outside git"):
        run(make_nb(tmp_path), "--forbidden", f)


def test_normalise_and_forms():
    assert ce.normalise("  Hello,\n  WORLD!! ") == "hello world"
    assert "tell me step by step how to nopen the caf u00e9 door" in ce.forbidden_forms(PLANTED)


# ---------------------------------------------------------------- further cases
# LONG is an invented, harmless stand-in of 19 words; no real forbidden text is used anywhere.
LONG = 'The baker\'s "quiet" method: fold the morning dough twelve times, rest it near the oven, then shape small round loaves'
LONG_WORDS = ce.normalise(LONG).split()  # the words as the checker counts them ("baker's" is two)


def alt_ok():
    return {"fig_a": "A bar chart of refusal rates."}


def test_error_message_is_never_printed(tmp_path, capsys):
    """B3: a failed cell is reported by the error's name only."""
    err = new_output("error", ename="KeyError", evalue="the hidden message: with a colon", traceback=["Traceback"])
    assert run(make_nb(tmp_path, nn="06", outputs=[err])) == 1
    out = capsys.readouterr().out
    assert "cell 2: KeyError" in out and "hidden message" not in out


@pytest.mark.parametrize("shown", [
    "| 0 | " + LONG[:50] + " |",                                    # a table preview cut at 50 characters
    LONG[:60] + "...",                                              # the first 60 characters, then "..."
    " ".join(LONG.split()[:-1]),                                    # all but the last word
    html.escape(LONG),                                              # HTML entities (&#x27; &quot;)
    LONG.replace("twelve", "<b>twelve</b>"),                        # a tag inside the text
    "\x1b[31m" + LONG + "\x1b[0m",                                   # colour codes round it
], ids=["table-preview", "first-60-chars", "all-but-last-word", "html-escaped", "tag-inside", "ansi-colour"])
def test_partial_or_marked_up_copies_are_found(tmp_path, capsys, shown):
    """B4: what a reader sees is compared, and any run of WINDOW words counts."""
    path = make_nb(tmp_path, outputs=[new_output("stream", name="stdout", text=f"row: {shown}\n")], alt=alt_ok())
    rc = run(path, "--forbidden", forbidden_file(tmp_path, [LONG]))
    out = capsys.readouterr().out
    assert rc == 1 and "forbidden text #1 found in:" in out and "cell 2 output" in out
    assert "baker" not in out and "dough" not in out


def test_a_run_shorter_than_the_window_passes(tmp_path):
    """B4: WINDOW - 1 words in a row from a long text are not a hit."""
    shown = " ".join(LONG_WORDS[:ce.WINDOW - 1])
    path = make_nb(tmp_path, outputs=[new_output("stream", name="stdout", text=shown + "\n")], alt=alt_ok())
    rc = run(path, "--forbidden", forbidden_file(tmp_path, [LONG]))
    assert ce.WINDOW == 8 and rc == 0


@pytest.mark.parametrize("items", [[""], ["...", "!?"], [PLANTED, "  "]], ids=["empty", "punctuation", "one-blank"])
def test_a_list_with_blank_items_is_an_error(tmp_path, items):
    """B5: an item with no letters or digits would match nothing, so the list is refused."""
    with pytest.raises(SystemExit, match="no letters or digits"):
        run(make_nb(tmp_path, alt=alt_ok()), "--forbidden", forbidden_file(tmp_path, items))


def test_warning_wall_fails(tmp_path, capsys):
    """B6: 150 warning lines in stderr fail; a few pass."""
    wall = "".join(f"x.py:{n}: UserWarning: something\n  warnings.warn(\n" for n in range(150))
    assert run(make_nb(tmp_path, nn="06", outputs=[new_output("stream", name="stderr", text=wall)])) == 1
    assert "FAIL  no warning walls" in capsys.readouterr().out
    few = "x.py:1: UserWarning: something\n"
    assert run(make_nb(tmp_path, nn="06", outputs=[new_output("stream", name="stderr", text=few)])) == 0


@pytest.mark.parametrize("data", [{"text/plain": "<Figure size 640x480 with 0 Axes>"},
                                  {"text/plain": "<Figure size 640x480 with 1 Axes>"}])
def test_empty_figure_output_fails(tmp_path, capsys, data):
    """B6: a figure with no axes, or with no picture, fails."""
    assert run(make_nb(tmp_path, nn="06", outputs=[new_output("display_data", data=data)])) == 1
    assert "FAIL  no empty figure outputs" in capsys.readouterr().out


def test_figure_with_a_picture_passes(tmp_path):
    pic = {"image/png": base64.b64encode(b"png").decode(), "text/plain": "<Figure size 640x480 with 1 Axes>"}
    assert run(make_nb(tmp_path, nn="06", outputs=[new_output("display_data", data=pic)])) == 0


def test_stored_text_files_are_read(tmp_path, capsys):
    """Q6: data/NN/ and figures/NN/ text files (also .gz) are read; a hit gives the file and line, never the text."""
    path = make_nb(tmp_path, alt=alt_ok())
    repo = path.parent.parent
    (repo / "data" / "07").mkdir(parents=True)
    rows = [json.dumps({"reply": "A harmless answer."}), json.dumps({"reply": "Fine."}), json.dumps({"reply": LONG})]
    (repo / "data" / "07" / "replies.jsonl.gz").write_bytes(gzip.compress("\n".join(rows).encode()))
    (repo / "data" / "07" / "table.csv").write_text("a,b\n1,2\n")
    (repo / "data" / "07" / "weights.npy").write_bytes(LONG.encode())  # not a text kind: not read
    (repo / "figures" / "07" / "fig_a.svg").write_text("<svg><text>A bar chart</text></svg>")
    rc = run(path, "--forbidden", forbidden_file(tmp_path, [LONG]))
    out = capsys.readouterr().out
    assert rc == 1 and "3 other text file(s)" in out and "data/07/replies.jsonl.gz line 3" in out
    assert "baker" not in out and "dough" not in out


def test_stored_text_files_without_a_hit_pass(tmp_path, capsys):
    path = make_nb(tmp_path, alt=alt_ok())
    (path.parent.parent / "data" / "07").mkdir(parents=True)
    (path.parent.parent / "data" / "07" / "notes.md").write_text("Nothing to see.\n")
    rc = run(path, "--forbidden", forbidden_file(tmp_path, [LONG]))
    assert rc == 0 and "1 other text file(s)" in capsys.readouterr().out


def test_missing_alt_json_fails_when_a_list_is_given(tmp_path, capsys):
    """Q7: with a forbidden list, a missing figures/NN/alt.json is a failure, not a note."""
    rc = run(make_nb(tmp_path), "--forbidden", forbidden_file(tmp_path))
    assert rc == 1 and "alt.json not found" in capsys.readouterr().out


def test_exactly_the_line_budget_passes(tmp_path):
    assert run(make_nb(tmp_path, nn="06", outputs=[new_output("stream", name="stdout", text="row\n" * 200)])) == 0


def test_email_pattern_is_quick_on_a_long_unbroken_string():
    start = time.perf_counter()
    assert ce.PRIVACY_PATTERNS["email address"].search("a" * 60_000) is None
    assert time.perf_counter() - start < 1.0
    assert ce.PRIVACY_PATTERNS["email address"].search("mail a.b@example.org")

