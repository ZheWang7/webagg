"""Run All of the Experiment 2-D notebook, headless and offline."""
import json
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

from tests.test_exp2d import SMALL

REPO = Path(__file__).resolve().parents[1]
NB = REPO / "notebooks" / "exp2d_bulk_oracle_evaluation.ipynb"


def _run_all(tmp_path, monkeypatch, live="1", keys=True) -> str:
    monkeypatch.setenv("WEBAGG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("WEBAGG_EXP2D_FAKES", "tests.fake_exp2d")
    monkeypatch.setenv("WEBAGG_FAKE_WORLD", json.dumps({"papers": 6}))
    monkeypatch.setenv("WEBAGG_EXP2D_OVERRIDES", json.dumps(SMALL))
    monkeypatch.setenv("WEBAGG_EXP2D_LIVE", live)
    monkeypatch.setenv("PYTHONPATH", str(REPO))
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.delenv("NTFY_TOPIC", raising=False)
    for k in ("OPENAI_API_KEY", "SERPER_API_KEY", "OPENALEX_API_KEY"):
        # empty, not absent: a developer's real .env must not leak in
        monkeypatch.setenv(k, "test-key" if keys else "")
    nb = nbformat.read(NB, as_version=4)
    NotebookClient(nb, timeout=300, kernel_name="python3", resources={
        "metadata": {"path": str(NB.parent)}}).execute()
    out = []
    for c in nb.cells:
        for o in c.get("outputs", []) if c.cell_type == "code" else []:
            out.append(o.get("text", "") or
                       o.get("data", {}).get("text/markdown", ""))
    return "\n".join(map(str, out))


@pytest.mark.slow
def test_run_all_from_nothing_to_figures(tmp_path, monkeypatch):
    """One Run All: machine check, selection, dump, runs, tables, figures.
    A second one repeats no run."""
    text = _run_all(tmp_path, monkeypatch)
    assert "Ready." in text and "complete: True" in text
    assert "with too few runs" in text            # computed: only a few runs
    assert "| **this cohort (primary)** |" in text
    assert "Caption draft." in text and "test-key" not in text
    final = tmp_path / "experiments" / "exp2d" / "final"
    for f in ("fig_main.pdf", "fig_main.png", "fig_support.pdf", "runs.csv",
              "steps.csv", "stops.csv", "summary.json"):
        assert (final / f).stat().st_size > 300, f
    index = tmp_path / "experiments" / "exp2d" / "runs_index.json"
    before = index.read_text()
    assert "started 1/" not in _run_all(tmp_path, monkeypatch)
    assert index.read_text() == before


@pytest.mark.slow
def test_run_all_stops_politely_when_a_key_is_missing(tmp_path, monkeypatch):
    text = _run_all(tmp_path, monkeypatch, keys=False)
    assert "FIX   OpenAI" in text and "to fix first" in text
    assert "RESULTS LOCKED" in text and "complete: False" in text
    assert not (tmp_path / "experiments" / "exp2d" / "candidates.json").exists()


@pytest.mark.slow
def test_run_all_for_a_reader_without_keys(tmp_path, monkeypatch):
    text = _run_all(tmp_path, monkeypatch, live="0", keys=False)
    assert "RESULTS LOCKED" in text and "Checking this machine" not in text
