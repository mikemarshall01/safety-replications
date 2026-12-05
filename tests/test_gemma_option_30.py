"""The shared pass script's --gemma-model option reaches collect_gemma, and the default is the paper's model."""
import runpy
import sys

from studies import collect30


def run(monkeypatch, argv):
    calls = []
    monkeypatch.setattr(collect30, "collect_gemma", lambda out, token=None, model=None, **kw: calls.append((out.name, model)))
    monkeypatch.setattr(sys, "argv", ["pythia_pass_28_30_31_33"] + argv)
    runpy.run_module("scripts.pythia_pass_28_30_31_33", run_name="__main__")
    return calls


def test_default_is_the_papers_model(monkeypatch):
    assert run(monkeypatch, ["--gemma"]) == [("gemma-2b", "google/gemma-2b")]


def test_option_picks_the_cached_model_and_its_own_folder(monkeypatch):
    assert run(monkeypatch, ["--gemma", "--gemma-model", "google/gemma-2-2b"]) == [("gemma-2-2b", "google/gemma-2-2b")]
