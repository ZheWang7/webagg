"""Experiment 2-D end to end, offline: a simulated outside world
(tests/fake_exp2d.py), the real agent in real worker processes."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import requests

from tests import fake_exp2d
from tests.conftest import BIG_TRUTH, BIGPAPER, seed_selftest_cohort

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import exp2d                                      # noqa: E402
import exp2d_figures as figs                      # noqa: E402
from webaggs import config, watch                 # noqa: E402
from webaggs.storage import Ledger                # noqa: E402

SMALL = dict(eps=0.7, arms=[0.9, 0.8, 0.7], tau_max=420, reserve=14,
             page_min=1, page_max=50, strata=[[300, 500], [500, 900]],
             min_truth=50, cohort_size=10, screen_per_stratum=7,
             target_certified=99, elig_margin=0.02, rows_published=1,
             exclude_dois=[], prior_cohorts=["cite_selftest"])


@pytest.fixture
def world(tmp_path, monkeypatch):
    """-> make(chaos=..., **protocol overrides) -> Experiment"""
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setenv("WEBAGG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("WEBAGG_EXP2D_FAKES", "tests.fake_exp2d")
    monkeypatch.setenv("PYTHONPATH", str(REPO))
    monkeypatch.delenv("NTFY_TOPIC", raising=False)
    monkeypatch.delenv("WEBAGG_DUMP_DIR", raising=False)

    def make(chaos=False, papers=8, workers=2, split_every=0, **over):
        monkeypatch.setenv("WEBAGG_FAKE_WORLD", json.dumps(
            {"chaos": chaos, "papers": papers, "split_every": split_every}))
        P = {**SMALL, **over}
        monkeypatch.setenv("WEBAGG_EXP2D_OVERRIDES", json.dumps(P))
        ck = fake_exp2d.FastClock()
        said = []
        e = exp2d.Experiment(workers=workers, sleep=ck.sleep, clock=ck,
                             note=watch.Notifier(tmp_path / "log.txt",
                                                 topic="", desktop=False,
                                                 echo=said.append))
        e.said = said
        return e
    make.dir = tmp_path
    return make


def _pilot(tmp_path, drop=0):
    """A finished earlier cohort with a targets file, for the cross-check.
    `drop`: share of its citers missing from the simulated dump."""
    seed_selftest_cohort(tmp_path)
    t = tmp_path / "truth" / "cite_selftest" / "targets.json"
    name = exp2d.normalize_name(BIGPAPER)
    t.write_text(json.dumps({"targets": {name: {
        "title": BIGPAPER, "doi": "10.5555/bigpaper", "pmid": "1"}}}))


# ---- the whole experiment ---------------------------------------------------------
def test_unattended_run_survives_everything(world):
    """Blips while screening, a bot check and dropped connections while
    downloading, no OpenAI credit, usage spent, a worker process that dies,
    an index that cannot be walked: one call, no help, a complete cohort."""
    _pilot(world.dir)
    e = world(chaos=True)
    st = e.everything()
    assert st["complete"] and st["run"] == st["listed"] >= 4
    assert st["failures"] == 2 and st["set_aside"] == 0
    log = "\n".join(e.said)
    for sign in ("trying again", "no credit", "usage is spent",
                 "run failed (crash", "run failed (index",
                 "agree on at least 100.0%", "All runs are finished"):
        assert sign in log, sign
    # the answer key is exactly the simulated truth
    w = fake_exp2d.World()
    t = json.loads(e.targets_path.read_text())
    for name, v in t["targets"].items():
        p = next(p for p in w.papers if p["doi"] == v["doi"])
        assert len(e.paper_truth(name)) == p["m"]
    # nothing about recall leaked into the log before the end
    assert "recall" not in log
    A = e.analyze()
    s = A["summary"]
    assert s["simulated"] and not s["interim"]
    assert s["theorem"]["runs"] == st["run"]
    assert s["theorem"]["runs_crossed"] == 0
    assert len(A["prior"]) == 1                   # the earlier run is reported
    assert s["all_cohorts"]["runs"] == st["run"] + 1
    # calling everything again does nothing
    before = e.index_path.read_text()
    e.everything()
    assert e.index_path.read_text() == before


def test_stop_and_continue_gives_the_same_experiment(world):
    e = world(papers=6)
    st = e.everything(max_new_runs=1)
    assert st["run"] == 1 and not st["complete"]
    assert e.analyze() is None                    # locked
    assert "RESULTS LOCKED" in e.said[-1]
    assert not (e.out_dir / "runs.csv").exists()
    frozen = e.targets_path.read_text()
    e2 = world(papers=6)
    assert e2.everything()["complete"]
    assert e2.targets_path.read_text() == frozen
    assert e2.analyze()["summary"]["theorem"]["runs"] == e2.status()["run"]


def test_an_interrupt_during_the_scan_loses_nothing(world, monkeypatch):
    e = world(papers=6)
    real, n = e._download, []

    def flaky(spec, label, **k):
        n.append(label)
        if len(n) == 3:                           # index, file 1, then Ctrl-C
            raise KeyboardInterrupt
        return real(spec, label, **k)
    monkeypatch.setattr(e, "_download", flaky)
    with pytest.raises(KeyboardInterrupt):
        e.everything()
    e2 = world(papers=6)
    names = []
    real2 = e2._download
    monkeypatch.setattr(e2, "_download", lambda s, label, **k: (
        names.append(label), real2(s, label, **k))[1])
    e2.candidates()
    e2.truth()
    assert e2.frozen() and len(names) <= 3        # finished parts not redone


def test_the_cohort_stops_at_the_certified_target(world):
    e = world(target_certified=2, workers=1)
    st = e.everything()
    assert st["complete"] and st["certified"] == 2 and st["run"] < st["listed"]


@pytest.mark.parametrize("seen", [False, True])
def test_a_larger_cohort_continues_the_running_one(world, seen):
    """Addendum 1: frozen papers, answer keys and finished runs stay as they
    are; new papers are added behind them; seen results are on record."""
    e = world(papers=12, cohort_size=3, screen_per_stratum=2)
    st = e.everything(max_new_runs=None if seen else 1)
    assert st["complete"] is seen
    if seen:
        assert e.analyze() is not None
    old = json.loads(e.targets_path.read_text())
    keys = {k: e.paper_truth(k) for k in old["order"]}
    runs = json.loads(e.index_path.read_text())["runs"]

    e = world(papers=12, cohort_size=7, screen_per_stratum=5)
    assert e.extension_due() and not e.status()["complete"]
    assert e.analyze() is None                    # locked again
    st = e.everything()
    new = json.loads(e.targets_path.read_text())
    assert st["complete"] and st["run"] == st["listed"] == 7
    assert new["order"][:3] == old["order"]
    assert all(new["meta"][k] == old["meta"][k] for k in old["order"])
    assert all(e.paper_truth(k) == v for k, v in keys.items())
    after = json.loads(e.index_path.read_text())["runs"]
    assert all(after[k] == v for k, v in runs.items())     # nothing re-run
    (rec,) = new["extensions"]
    assert rec["results_seen"] is seen and rec["runs_finished"] == len(runs)
    assert (e.dir / "final_first_3" / "summary.json").exists() is seen
    text = figs.verdict(e.analyze())
    assert ("enlarged from 3 papers after results" in text) is seen
    assert not e.extension_due()


def test_the_larger_list_begins_with_the_smaller_one(world):
    """The extension is no new choice of papers: a cohort frozen at the
    larger size from the start would begin with the same papers."""
    e = world(papers=12, cohort_size=3, screen_per_stratum=2)
    e.candidates()
    e.truth()
    small = json.loads(e.targets_path.read_text())["order"]
    exp2d.shutil.rmtree(e.dir)
    exp2d.shutil.rmtree(e.truth_dir)
    e = world(papers=12, cohort_size=7, screen_per_stratum=5)
    e.candidates()
    e.truth()
    assert json.loads(e.targets_path.read_text())["order"][:3] == small


def test_disagreeing_indexes_end_without_a_certificate(world):
    e = world(papers=6, split_every=6)            # paper 2 is a split one
    e.everything()
    A = e.analyze()
    bad = [r for r in A["runs"] if not r["certified"]]
    assert len(bad) == 1
    # a run without a certificate still tests Theorem 1
    assert A["summary"]["theorem"]["runs"] == len(A["runs"])
    assert A["summary"]["stops"][-1]["certified"] == len(A["runs"]) - 1


def test_a_dump_that_contradicts_the_api_stops_before_any_run(world, monkeypatch):
    _pilot(world.dir)
    e = world(papers=4)
    real = fake_exp2d.build_dump
    monkeypatch.setattr(fake_exp2d, "build_dump", lambda w, extra=(): real(
        w, [(d, c[: int(len(c) * .8)]) for d, c in extra]))
    with pytest.raises(exp2d.NeedsUser, match="does not reproduce"):
        e.everything()
    assert not e.frozen()
    assert any("needs you" in x for x in e.said)
    assert len(BIG_TRUTH) > 0


def test_a_changed_answer_key_is_refused(world):
    e = world(papers=4)
    e.candidates()
    e.truth()
    f = next((e.truth_dir / "papers").glob("*.gz"))
    exp2d.fin._write_keys(f, ["doi:10.1234/forged"])
    with pytest.raises(RuntimeError, match="changed after it was frozen"):
        e.run()


def test_a_paper_that_never_works_is_set_aside(world, monkeypatch):
    e = world(papers=4, max_attempts=2)
    real = e.sv.launch
    first = []

    class Dead:
        def poll(self):
            return 1

        def kill(self):
            pass

    def launch(exp, name):
        first.append(name)
        return Dead() if name == first[0] else real(exp, name)
    monkeypatch.setattr(e.sv, "launch", launch)
    st = e.everything()
    assert st["complete"] and st["set_aside"] == 1
    assert st["run"] == st["listed"] - 1
    assert e.analyze()["summary"]["set_aside"]    # reported, not hidden


def test_a_silent_worker_is_restarted_and_a_blocked_one_is_announced(world):
    e = world(papers=4)
    e.candidates()
    e.truth()
    name = json.loads(e.targets_path.read_text())["order"][0]
    killed = []

    class H:
        def kill(self):
            killed.append(1)
    p = e._result_path(name)
    exp2d._write_json(p, {"state": "running", "at": time.time() - 6000})
    e._check_pulse(name, H())
    assert killed
    exp2d._write_json(p, {"state": "blocked", "why": "No credit.",
                          "at": time.time() - 6000})
    e._check_pulse(name, H())
    assert len(killed) == 1 and "No credit." in e.said[-1]


def test_deleting_the_dump_leaves_other_files_alone(world, monkeypatch, tmp_path):
    drive = tmp_path / "my drive"
    drive.mkdir()
    (drive / "thesis.docx").write_text("precious")
    monkeypatch.setenv("WEBAGG_DUMP_DIR", str(drive))
    e = world(papers=4)
    e.keep_dump = False
    e.candidates()
    e.truth()
    assert (drive / "thesis.docx").read_text() == "precious"
    assert not list(drive.glob("*.zip"))


# ---- selection --------------------------------------------------------------------------
def test_research_fields_take_turns():
    c = [{"doi": f"10.1/{f}{i}", "field": f} for f, n in
         (("Medicine", 50), ("Physics", 3), ("Nursing", 9)) for i in range(n)]
    out = exp2d.field_rotation(c, "s")
    assert len(out) == len(c) and len({x["doi"] for x in out}) == len(c)
    assert {x["field"] for x in out[:3]} == {"Medicine", "Physics", "Nursing"}
    assert sum(x["field"] == "Physics" for x in out[:9]) == 3
    assert out == exp2d.field_rotation(list(reversed(c)), "s")   # input order
    assert out != exp2d.field_rotation(c, "t")


def test_the_protocol_keeps_every_parameter_of_exp2c():
    old = exp2d.fin.PROTOCOL
    for k in ("eps", "arms", "tau_max", "delta_m", "cutoff", "indexes",
              "reserve", "page_min", "page_max", "strata", "year_max",
              "elig_margin", "min_truth", "budget_usd"):
        assert exp2d.PROTOCOL[k] == old[k], k


# ---- grading ------------------------------------------------------------------------------
def _ledger(path, claims, found_at, live="certified", eps=0.6):
    led = Ledger(path)
    for i, (u, psi, hot) in enumerate(claims, start=1):
        led.log_measurement("r", i, "g", "U_hat", u, extra={
            "N": 10, "f1": 1, "f2": 1, "psi": psi, "hot": hot,
            "claimed_count": None, "certified": "", "T": i})
    for k, s in found_at.items():
        led.log_coverage("r", s, f"g|doi:{k}", "f")
    led.log_stop("r", len(claims), live, extra={"eps_g": eps})
    led.close()
    return path


def test_grading_catches_a_bound_that_is_too_low(tmp_path):
    """The experiment must be able to FAIL: an agent that claims too much
    is caught at the step, in the run count and at the stop."""
    works = [[f"doi:{i}"] for i in range(10)]
    p = _ledger(tmp_path / "bad.sqlite",
                [(1.0, 0.5, True), (0.3, 0.2, True), (0.1, 0.1, False)],
                {"0": 1, "1": 2, "junk": 2})
    P = {"arms": [0.6], "eps": 0.6}
    r, steps = exp2d.grade_run(p, "r", works, P)
    assert [s["unseen"] for s in steps] == [0.9, 0.8, 0.8]
    assert r["crossed"] == 1 and r["steps_crossed"] == 2
    assert r["allowance_used"] == pytest.approx(4.0)
    assert r["stops"][0]["violated"] == 1 and r["n_extra"] == 1
    assert exp2d.theorem_table([r])["rate_upper95"] == 1.0


def test_a_work_with_two_dois_counts_once_and_either_finds_it(tmp_path):
    works = [["doi:a", "doi:a2"], ["doi:b"]]
    p = _ledger(tmp_path / "x.sqlite", [(0.9, 0.3, True), (0.2, 0.3, False)],
                {"a2": 1, "a": 2})
    r, steps = exp2d.grade_run(p, "r", works, {"arms": [0.6], "eps": 0.6})
    assert r["n_found"] == 1 and r["n_extra"] == 0
    assert [s["unseen"] for s in steps] == [0.5, 0.5]


def test_grading_refuses_a_key_mismatch(tmp_path):
    p = _ledger(tmp_path / "x.sqlite", [(0.2, 0.3, False)], {"zzz": 1})
    with pytest.raises(AssertionError, match="S3 failed"):
        exp2d.grade_run(p, "r", [["doi:a"]], {"arms": [0.6], "eps": 0.6})


# ---- figures and words follow the data -----------------------------------------------------
def _analysis(n=60, bad=0, interim=False):
    runs, steps = [], []
    for i in range(n):
        broken = i < bad
        for t in range(1, 41):
            unseen = (1 - t / 42) ** 2
            claimed = min(1.0, unseen * .6 if broken and t > 20
                          else 1.4 - t / 48)
            steps.append({"run": i, "step": t, "claimed": claimed,
                          "unseen": unseen})
        rec = .2 if broken else .95
        runs.append({"run": i, "crossed": int(broken), "steps_crossed": broken,
                     "certified": 1, "bound_end": .5 + i / 1000,
                     "allowance_used": 1.6 if broken else .2, "n_truth":
                     3000 + 400 * i, "recall": rec, "title": f"Paper {i}",
                     "doi": f"10.1/{i}", "field": ["Medicine", "Physics"][i % 2],
                     "stops": [{"eps": .6, "certified": 1, "recall": rec,
                                "violated": int(broken), "stop_step": 40}]})
    P = {"eps": .6, "arms": [.6], "delta_m": .05}
    return {"P": P, "runs": runs, "steps": steps, "prior": [], "summary": {
        "interim": interim, "simulated": True,
        "theorem": exp2d.theorem_table(runs),
        "stops": [exp2d.stop_table(runs, .6)]}}


def test_the_verdict_is_computed_not_assumed():
    assert figs.verdict(_analysis(60)).startswith("SUPPORTED. In all 60 runs")
    assert "too few runs" in figs.verdict(_analysis(20))
    # the theorem allows failures: 2 in 200 is well within 5%, and is said
    some = figs.verdict(_analysis(200, bad=2))
    assert some.startswith("SUPPORTED. ") and "2 of 200 runs" in some
    assert figs.verdict(_analysis(200, bad=5)).startswith("NOT CLEARLY")
    bad = figs.verdict(_analysis(60, bad=4))
    assert bad.startswith("NOT CLEARLY SUPPORTED") and "4 of 60" in bad
    assert "4 of them broke it" in bad
    assert "no conclusion" in figs.verdict(_analysis(60, interim=True))
    assert "failed in 4 of 60 runs" in figs.caption_main(_analysis(60, bad=4))


def test_figures_draw_success_and_failure(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    figs.style()
    for A in (_analysis(60), _analysis(12, bad=3)):
        fig = figs.fig_main(A)
        figs.save(fig, A, tmp_path, "m")
        figs.save(figs.fig_support(A), A, tmp_path, "s")
        red = sum(ln.get_color() == figs.RED for ln in fig.axes[1].lines)
        assert red == A["summary"]["theorem"]["runs_crossed"]
        assert any("SIMULATED" in t.get_text() for t in fig.texts)
    for ext in ("pdf", "png"):
        assert (tmp_path / f"m.{ext}").stat().st_size > 5000


# ---- patience and messages --------------------------------------------------------------------
class _Pulse:
    def __init__(self):
        self.beats, self.count = [], {"search": 0, "llm": 0}

    def beat(self, state="running", why="", force=False):
        self.beats.append((state, why))


def _http_error(code, text=""):
    r = requests.Response()
    r.status_code, r._content = code, text.encode()
    return requests.HTTPError(f"{code}", response=r)


def test_llm_waits_for_credit_and_gives_up_only_on_hopeless_calls():
    script = [_http_error(429, '{"code":"insufficient_quota"}')] * 2 + \
        [_http_error(500), {"ok": 1}]

    def inner(system, user, **k):
        x = script.pop(0)
        if isinstance(x, Exception):
            raise x
        return x
    p, naps = _Pulse(), []
    llm = exp2d.PatientLLM(inner, p, naps.append)
    assert llm("s", "u", purpose="extract") == {"ok": 1}
    assert [b for b in p.beats if b[0] == "blocked"][0][1].startswith("OpenAI")
    script[:] = [_http_error(400)] * 3
    assert llm("s", "u", purpose="followups") == {} and p.count["llm"] == 1
    script[:] = [_http_error(400)] * 3
    with pytest.raises(requests.HTTPError):       # no run without seeds
        llm("s", "u", purpose="seed")


def test_the_followup_prompt_is_shortened_but_keeps_its_end():
    got = []
    llm = exp2d.PatientLLM(lambda s, u, **k: got.append(u) or {}, _Pulse())
    user = "Player: X\nSeasons found so far: [" + "'doi:10.1/x', " * 20000 \
        + "]\nPending queries: ['q1', 'q2']"
    llm("s", user, purpose="followups")
    assert len(got[0]) < 61_000
    assert got[0].endswith("\nPending queries: ['q1', 'q2']")
    llm("s", "short", purpose="followups")
    llm("s", user, purpose="extract")             # only this prompt is cut
    assert got[1] == "short" and got[2] == user


def test_search_waits_for_credits_and_skips_a_rejected_query():
    script = [_http_error(400, "Not enough credits"), [{"url": "u"}]]

    class Inner:
        def search(self, q, k=10):
            x = script.pop(0)
            if isinstance(x, Exception):
                raise x
            return x
    p = _Pulse()
    s = exp2d.PatientSearch(Inner(), p, lambda x: None)
    assert s.search("q") == [{"url": "u"}] and p.beats[0][0] == "blocked"
    script[:] = [_http_error(400, "bad query")] * 3
    assert s.search("q") == [] and p.count["search"] == 1


def test_messages_are_not_repeated_and_never_stop_a_run(tmp_path):
    class Net:
        def __init__(self):
            self.sent = []

        def post(self, url, data=None, headers=None, timeout=None):
            self.sent.append((url, data.decode(), headers["Priority"]))
            raise requests.ConnectionError
    net = Net()
    n = watch.Notifier(tmp_path / "no" / "log.txt", topic="secret-topic",
                       desktop=False, echo=None, client=net)
    assert n.tell("Disk full", level="alert", key="disk") is False
    n.tell("Disk full again", level="alert", key="disk")
    assert len(net.sent) == 1 and net.sent[0][2] == "high"
    n.cleared("disk")
    n.tell("Disk full", level="alert", key="disk")
    assert len(net.sent) == 2
    assert "Disk full" in (tmp_path / "no" / "log.txt").read_text()


def test_keys_never_reach_a_message(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-verysecret")
    t = exp2d._no_keys("url?api_key=abc123&x=1 with sk-verysecret inside")
    assert "abc123" not in t and "verysecret" not in t


def test_only_one_copy_can_run(tmp_path):
    with watch.single_instance(tmp_path / "l"):
        with pytest.raises(watch.AlreadyRunning):
            with watch.single_instance(tmp_path / "l"):
                pass
    with watch.single_instance(tmp_path / "l"):   # free again
        pass


def test_a_worker_ends_when_its_notebook_dies():
    code = ("import sys,time;sys.path.insert(0,%r);from webaggs.watch import "
            "exit_with_parent as e;e();time.sleep(60)" % str(REPO))
    p = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE)
    time.sleep(1.0)
    assert p.poll() is None
    p.stdin.close()                               # what a dead parent does
    assert p.wait(timeout=10) == 3


def test_usage_reset_is_after_midnight_utc():
    t = exp2d.next_usage_reset(1_800_000_000.0)
    assert t > 1_800_000_000 and time.gmtime(t)[3:5] == (0, 10)


def test_the_machine_check_finds_problems(world, monkeypatch):
    import check_machine
    e = world(papers=4)
    for k in ("OPENAI_API_KEY", "SERPER_API_KEY", "OPENALEX_API_KEY"):
        monkeypatch.setenv(k, "test-key")
    out = []
    monkeypatch.setattr(exp2d, "free_gb", lambda p: 500.0)
    assert check_machine.check(e, out.append) is True
    text = "\n".join(out)
    assert "Ready." in text and "test-key" not in text
    out.clear()
    monkeypatch.setattr(exp2d, "free_gb", lambda p: 5.0)
    monkeypatch.delenv("SERPER_API_KEY")
    assert check_machine.check(e, out.append) is False
    text = "\n".join(out)
    assert "FIX   Disk" in text and "SERPER_API_KEY is missing" in text
    assert os.environ["OPENAI_API_KEY"] == "test-key"


# ---- files another program has open (Windows, 2026-12-26) -----------------
def _busy(real, every=3):
    """Every third call is refused twice, as while a scanner reads the file."""
    state = {"n": 0, "refuse": 0, "refused": 0}

    def op(*a, **k):
        if state["refuse"]:
            state["refuse"] -= 1
            state["refused"] += 1
            raise PermissionError(13, "access denied", str(a[0]), 5)
        state["n"] += 1
        if state["n"] % every == 0:
            state["refuse"] = 2
        return real(*a, **k)
    return op, state


def test_briefly_locked_files_do_not_stop_the_experiment(world, monkeypatch):
    from webaggs import files
    monkeypatch.setattr(files.time, "sleep", lambda s: None)
    swap_op, swaps = _busy(os.replace)
    del_op, dels = _busy(Path.unlink, every=2)
    monkeypatch.setattr(files.os, "replace", swap_op)
    monkeypatch.setattr(Path, "unlink", lambda self, **k: del_op(self, **k))
    e = world(papers=12, cohort_size=4, screen_per_stratum=3, keep=False)
    st = e.everything()
    assert st["complete"] and st["run"] == 4
    assert swaps["refused"] > 10 and dels["refused"] > 2
    assert e.analyze() is not None


def test_a_file_that_stays_locked_is_named_to_the_user(world, monkeypatch):
    from webaggs import files
    slept = []
    monkeypatch.setattr(files.time, "sleep", slept.append)

    def locked(a, b):
        raise PermissionError(13, "access denied", str(a), 5, str(b))
    monkeypatch.setattr(files.os, "replace", locked)
    e = world(papers=12, cohort_size=3)
    with pytest.raises(PermissionError):
        e.everything()
    assert 170 <= sum(slept) <= 190               # three minutes of patience
    log = "\n".join(e.said)
    assert "locked by another program" in log and ".json" in log


def test_an_interrupted_screening_goes_on_where_it_was(world, monkeypatch):
    """The papers already looked up are not asked for again."""
    e = world(papers=12, cohort_size=4, screen_per_stratum=3)
    real, asked = e._screen, []

    def screen(c, *a):
        if len(asked) == 3:
            raise PermissionError(13, "access denied")
        asked.append(c["doi"])
        return real(c, *a)
    monkeypatch.setattr(e, "_screen", screen)
    with pytest.raises(PermissionError):
        e.candidates()
    e = world(papers=12, cohort_size=4, screen_per_stratum=3)
    real2, again = e._screen, []
    monkeypatch.setattr(e, "_screen",
                        lambda c, *a: again.append(c["doi"]) or real2(c, *a))
    e.candidates()
    assert len(asked) == 3 and not set(asked) & set(again)


def test_figures_redraw_from_the_saved_tables(world):
    """load() gives the figures what analyze() gave them, and a failed run
    is drawn as a thin line, not as a row of markers (a heavy bar)."""
    e = world(papers=12, cohort_size=3)
    e.everything()
    A = e.analyze()
    B = figs.load(e.out_dir)
    assert B["steps"] == A["steps"]
    for a, b in zip(A["runs"], B["runs"], strict=True):
        assert all(b[k] == a[k] for k in ("title", "field", "recall",
                                          "bound_end", "crossed", "stops"))
    for s in B["steps"][-5:]:                     # make the last run fail
        s["unseen"] = s["claimed"] + 0.05
    figs.style()
    fig = figs.fig_single(B, figs.panel_all_runs)
    red = [x for x in fig.axes[0].lines if x.get_color() == figs.RED]
    assert len(red) == 1 and red[0].get_linewidth() < 2
    assert red[0].get_marker() in ("None", "", None)
