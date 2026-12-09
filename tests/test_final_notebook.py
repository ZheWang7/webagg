"""Execute the FINAL evaluation notebook headlessly (Run All), offline:
once on a finished synthetic experiment (every table and figure must
appear) and once on an unfinished one (the analysis must stay LOCKED and
no truth table may be opened). The online stages are switched off through
WEBAGG_FINAL_LIVE=0, exactly as a reader without keys would run it."""
import json
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

from tests.test_final_exp2c import OVERRIDES, _build, _live, _world
from tests.conftest import seed_selftest_cohort

REPO = Path(__file__).resolve().parents[1]
NB_PATH = REPO / "notebooks" / "exp2c_final_evaluation.ipynb"


def _run_all(tmp_path, monkeypatch) -> str:
    monkeypatch.setenv("WEBAGG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("WEBAGG_FINAL_LIVE", "0")
    monkeypatch.setenv("WEBAGG_FINAL_OVERRIDES", json.dumps(OVERRIDES))
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.delenv("RUN_LIVE", raising=False)
    monkeypatch.delenv("RUN_ONLINE", raising=False)
    nb = nbformat.read(NB_PATH, as_version=4)
    NotebookClient(nb, timeout=300, kernel_name="python3",
                   resources={"metadata": {"path": str(REPO)}}).execute()
    return "\n".join(
        "".join(out.get("text", "") for out in cell.get("outputs", [])
                if out.get("output_type") == "stream")
        for cell in nb.cells if cell.cell_type == "code")


def _prepare(tmp_path, monkeypatch, gate, finish: bool):
    import sys
    sys.path.insert(0, str(REPO / "scripts"))
    from webaggs import config
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    seed_selftest_cohort(tmp_path)
    import final_exp2c as fin
    P, world = fin.protocol(**OVERRIDES), _world()
    _build(fin, P, world)
    _live(fin, P, world, gate, max_new_runs=None if finish else 1)
    return fin


@pytest.mark.slow
def test_final_notebook_runs_all_on_a_finished_experiment(tmp_path,
                                                         monkeypatch, gate):
    _prepare(tmp_path, monkeypatch, gate, finish=True)
    text = _run_all(tmp_path, monkeypatch)
    assert "Cohort frozen: 4 papers." in text
    assert "complete: True" in text
    assert "Self-tests S1/S2/S3 passed over 7 runs" in text
    assert "Both cohorts pooled:" in text
    assert "Calibration: 0 of" in text
    out = tmp_path / "experiments" / "exp2c" / "final"
    for stem in ("fig_calibration", "fig_coverage", "fig_anatomy",
                 "fig_recall_by_size", "fig_shortfall"):
        for ext in ("pdf", "png"):
            assert (out / f"{stem}.{ext}").stat().st_size > 1000, stem
    for f in ("stops.csv", "runs.csv", "summary.json"):
        assert (out / f).exists()


@pytest.mark.slow
def test_final_notebook_keeps_results_locked_until_complete(tmp_path,
                                                           monkeypatch, gate):
    _prepare(tmp_path, monkeypatch, gate, finish=False)
    text = _run_all(tmp_path, monkeypatch)
    assert "ANALYSIS LOCKED" in text
    assert "complete: False" in text
    assert "Both cohorts pooled:" not in text
    # nothing was analysed: no table, no figure, truth never opened
    assert not (tmp_path / "experiments" / "exp2c" / "final").exists()


@pytest.mark.slow
def test_final_notebook_without_a_cohort_explains_itself(tmp_path, monkeypatch):
    """Fresh machine, online stages off: every cell still runs, and the
    notebook says what is missing instead of failing."""
    seed_selftest_cohort(tmp_path)
    text = _run_all(tmp_path, monkeypatch)
    assert "STAGE 1 STOPPED" in text and "RUN_ONLINE" in text
    assert "ANALYSIS LOCKED" in text
