"""The FINAL evaluation flow (scripts/final_exp2c.py) end to end, offline:
selection by rule -> truth freeze -> resumable live runs -> locked analysis
-> figures. Every network collaborator is a fake; the pipeline is real."""
import json
import math
import sys
from pathlib import Path

import pytest

from tests.conftest import FakeIndex, make_fake_llm, make_fetch, \
    seed_selftest_cohort
from webaggs.indexes import IndexPage
from webaggs.types import Source

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

# a small protocol with the same SHAPE as the real one (tau 420, eps 0.7)
OVERRIDES = dict(
    cohort="cite_fin", pilot_cohort="cite_selftest", eps=0.7,
    arms=[0.9, 0.8, 0.7], tau_max=420, reserve=12, page_min=1, page_max=50,
    strata=[[300, 500], [500, 900]], per_stratum=3, min_truth=50,
    seed=11, target_certified=99, exclude_dois=["10.7000/pilot"],
    elig_margin=0.05)


# ---- the synthetic world ---------------------------------------------------
def _dois(tag, n, start=0):
    return [f"10.7000/{tag}.c{i}" for i in range(start, start + n)]


def _paper(tag, est, oa, ep, truth=None, oracle_fails=False):
    # a unique numeric PMID per tag: 'a1' -> '9701', 'b3' -> '9803'
    pmid = "".join(str(ord(ch)) if ch.isalpha() else f"0{ch}" for ch in tag)
    return dict(tag=tag, doi=f"10.7000/{tag}", pmid=pmid,
                title=f"Synthetic Landmark Study {tag} On Sample Methods",
                est=est, oa=oa, ep=ep,
                truth=truth if truth is not None else oa, fail=oracle_fails)


def _world():
    a1 = _dois("a1", 400)
    a5 = _dois("a5", 400)
    b1 = _dois("b1", 600)
    b3 = _dois("b3", 600)
    return [
        # certifies: full overlap; the oracle misses 20 and has 20 of its own
        _paper("a1", 400, a1, a1, truth=a1[:380] + _dois("a1x", 20)),
        # rejected: Europe PMC lists a quarter -> certificate impossible
        _paper("a2", 410, _dois("a2", 400), _dois("a2", 100)),
        # eligible by totals, but the indexes disagree -> honest abandon
        _paper("a5", 420, a5, a5[:300] + _dois("a5y", 100)),
        # rejected: the oracle lists too few citers
        _paper("a6", 430, _dois("a6", 400), _dois("a6", 400),
               truth=_dois("a6", 10)),
        _paper("b1", 600, b1, b1),
        _paper("b2", 610, _dois("b2", 600), _dois("b2", 600),
               oracle_fails=True),
        _paper("b3", 620, b3, b3, truth=b3[:590]),
        # the pilot paper: in the pool, must never be selected
        dict(_paper("pp", 450, _dois("pp", 400), _dois("pp", 400)),
             doi="10.7000/pilot"),
    ]


class _SelIndex:
    """Selection-time fake of an index: pool pages + per-paper totals."""
    BASE, first_cursor = "https://fake.test/works", "*"

    def __init__(self, name, world, side, refuse=False):
        self.name, self.world, self.side, self.refuse = name, world, side, refuse
        self.pool_calls = 0

    def _key(self):
        return {}

    def _get(self, url, params):
        self.pool_calls += 1
        if self.refuse:
            return 429, None
        works = [{"id": f"https://openalex.org/W{w['tag']}",
                  "doi": f"https://doi.org/{w['doi']}",
                  "display_name": w["title"], "publication_year": 2015,
                  "cited_by_count": w["est"] + 30,
                  "counts_by_year": [{"year": 2025, "cited_by_count": 30}],
                  "ids": {"pmid": f"https://pubmed.ncbi.nlm.nih.gov/{w['pmid']}"}}
                 for w in self.world]
        half = max(len(works) // 2, 1)            # two pages: exercises the cursor
        first = params["cursor"] == "*"
        return 200, {"results": works[:half] if first else works[half:],
                     "meta": {"next_cursor": "c2" if first else None}}

    def fetch_page(self, tgt, handle, cursor, size, cutoff, fid):
        src = Source(source_id="s", url="u", domain="d", fetch_time="",
                     formulation_id=fid, status="ok")
        if self.refuse:
            src.status = "paywall"
            return src, None
        w = next(w for w in self.world
                 if handle in (f"W{w['tag']}", w["pmid"]))
        return src, IndexPage(rows=[], total=len(w[self.side]))


class _Oracle:
    def __init__(self, world):
        self.world, self.calls = world, 0

    def citers(self, doi, cutoff):
        from webaggs.oracle_opencitations import OracleError
        self.calls += 1
        w = next(w for w in self.world if w["doi"] == doi)
        if w["fail"]:
            raise OracleError("SELF-VALIDATION FAILED (synthetic)")
        rows = [{"key": f"doi:{d}", "doi": d, "year": 2020} for d in w["truth"]]
        return rows, {"raw_rows": len(rows)}


class _NoSearch:
    def search(self, query, k=10):
        return []


def _factory(world, broken=None):
    def make(meta):
        w = next(w for w in world if f"W{w['tag']}" == meta["oa_id"])
        ixs = [FakeIndex("idx-a", w["oa"]), FakeIndex("idx-b", w["ep"])]
        if broken:
            broken(ixs)
        return ixs
    return make


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Isolated data dir holding the finished 'first cohort' (synthetic)."""
    from webaggs import config
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.delenv("WEBAGG_FINAL_OVERRIDES", raising=False)
    seed_selftest_cohort(tmp_path)
    import final_exp2c as fin
    return fin, fin.protocol(**OVERRIDES), _world(), tmp_path


def _build(fin, P, world, **kw):
    return fin.build_cohort(P, oa=_SelIndex("openalex", world, "oa"),
                            ep=_SelIndex("europepmc", world, "ep"),
                            oracle=_Oracle(world), log=lambda *_: None, **kw)


def _live(fin, P, world, gate, **kw):
    kw.setdefault("index_factory", _factory(world))
    return fin.run_live(P, search=_NoSearch(), gate=gate,
                        llm=make_fake_llm({}, "x"), fetch=make_fetch("x", {}),
                        log=lambda *_: None, **kw)


# ---- design arithmetic -------------------------------------------------------
def test_page_size_rule_is_the_smallest_page_that_fits(env):
    fin, P, _w, _d = env
    y = fin.page_size_rule(400, 400, P)
    assert y == 2                                   # 200 + 200 + 12 <= 420
    assert math.ceil(400 / y) + math.ceil(400 / y) + P["reserve"] <= P["tau_max"]
    assert fin.page_size_rule(420, 400, P) == 3     # page 2 no longer fits
    assert fin.page_size_rule(10 ** 7, 10 ** 7, P) is None   # beyond page_max
    # the real protocol on the first cohort's totals (edgeR: 28,421 / 25,183)
    real = fin.protocol()
    y = fin.page_size_rule(28421, 25183, real)
    assert y == 50
    assert math.ceil(28421 / 49) + math.ceil(25183 / 49) + 60 > 1150


def test_eligibility_uses_public_totals_only(env):
    fin, P, _w, _d = env
    ok, why, y = fin.eligibility(400, 400, P)
    assert ok and y == 2
    ok, why, _y = fin.eligibility(400, 100, P)      # u_min = 0.75
    assert not ok and "out of reach" in why
    ok, why, _y = fin.eligibility(400, 0, P)
    assert not ok and "no citers" in why
    # the first cohort's abandoned COVID paper would have been excluded
    ok, why, _y = fin.eligibility(24945, 16622, fin.protocol())
    assert not ok


def test_exact_binomial_upper_bound():
    import final_exp2c as fin
    assert fin.cp_upper(0, 59) == pytest.approx(1 - 0.05 ** (1 / 59), abs=1e-6)
    assert fin.cp_upper(0, 59) < 0.05 < fin.cp_upper(0, 58)   # the 59 rule
    assert fin.cp_upper(1, 59) > fin.cp_upper(0, 59)
    assert fin.cp_upper(0, 0) == 1.0 and fin.cp_upper(3, 3) == 1.0
    # textbook value: 1 event in 20 -> 95% one-sided upper bound 0.2161
    assert fin.cp_upper(1, 20) == pytest.approx(0.2161, abs=5e-4)


# ---- stage 1 -------------------------------------------------------------------
def test_selection_follows_the_rule_and_freezes(env):
    fin, P, world, data = env
    info = _build(fin, P, world)
    assert info == {"frozen": True, "n_papers": 4}
    t = json.loads(fin.targets_path(P).read_text())
    picked = {v["doi"] for v in t["targets"].values()}
    assert picked == {"10.7000/a1", "10.7000/a5", "10.7000/b1", "10.7000/b3"}
    assert "10.7000/pilot" not in picked            # the pilot is excluded
    # run order interleaves the strata
    strata = [t["meta"][k]["stratum"] for k in t["order"]]
    assert strata == [0, 1, 0, 1]
    # page size fixed BEFORE any run, by the rule
    for k in t["order"]:
        m = t["meta"][k]
        assert m["page_size"] == fin.page_size_rule(m["n_oa"], m["n_ep"], P)
    # the audit trail names every examined candidate with its reason
    import csv
    rep = {r["doi"]: r for r in csv.DictReader(
        open(fin.truth_dir(P) / "selection_report.csv"))}
    assert rep["10.7000/a2"]["decision"] == "reject"
    assert "oracle" in rep["10.7000/b2"]["why"]
    assert "only 10" in rep["10.7000/a6"]["why"]
    # frozen truth carries the oracle's own records, one file per paper
    a1 = next(k for k, v in t["targets"].items() if v["doi"] == "10.7000/a1")
    truth = fin.load_paper_truth(P, a1)
    assert len(truth) == 400 and "doi:10.7000/a1x.c0" in truth
    assert fin.verify_freeze(P) == 4


def test_a_tampered_truth_file_is_refused(env, gate):
    fin, P, world, _d = env
    _build(fin, P, world)
    man = json.loads((fin.truth_dir(P) / "manifest.json").read_text())
    name, entry = next(iter(man["papers"].items()))
    fin._write_keys(fin.truth_dir(P) / entry["file"], ["doi:10.1/forged"])
    with pytest.raises(RuntimeError, match="changed after freezing"):
        fin.load_paper_truth(P, name)
    with pytest.raises(RuntimeError, match="changed after freezing"):
        _live(fin, P, world, gate)                  # no run on a broken key


def test_truth_files_are_byte_stable(tmp_path):
    import final_exp2c as fin
    fin._write_keys(tmp_path / "a.gz", ["doi:b", "doi:a"])
    fin._write_keys(tmp_path / "b.gz", ["doi:a", "doi:b"])
    assert (tmp_path / "a.gz").read_bytes() == (tmp_path / "b.gz").read_bytes()
    assert fin._read_keys(tmp_path / "a.gz") == {"doi:a", "doi:b"}


def test_selection_is_idempotent_and_resumable(env):
    fin, P, world, data = env
    oa = _SelIndex("openalex", world, "oa", refuse=True)
    with pytest.raises(fin.StageBlocked, match="refused"):
        fin.build_cohort(P, oa=oa, ep=_SelIndex("europepmc", world, "ep"),
                         oracle=_Oracle(world), log=lambda *_: None)
    assert not fin.cohort_frozen(P)                 # nothing half-frozen
    _build(fin, P, world)
    first = fin.targets_path(P).read_text()
    oracle = _Oracle(world)
    again = fin.build_cohort(P, oa=_SelIndex("openalex", world, "oa"),
                             ep=_SelIndex("europepmc", world, "ep"),
                             oracle=oracle, log=lambda *_: None)
    assert again["frozen"] and oracle.calls == 0    # frozen: nothing re-asked
    assert fin.targets_path(P).read_text() == first


# ---- stage 2 -------------------------------------------------------------------
def test_live_runs_use_the_fixed_page_size_and_lock_the_analysis(env, gate):
    fin, P, world, data = env
    _build(fin, P, world)
    assert fin.analyze(P, log=lambda *_: None) is None      # locked: nothing run
    st = _live(fin, P, world, gate, max_new_runs=1)
    assert st["done_new"] == 1 and not st["complete"]
    assert fin.analyze(P, log=lambda *_: None) is None      # still locked
    assert not (fin.final_dir() / "stops.csv").exists()     # truth not opened
    st = _live(fin, P, world, gate)
    assert st["done_new"] == 4 and st["complete"]           # list exhausted
    assert st["certified_new"] == 3 and st["certified_pilot"] == 1
    idx = json.loads(fin.index_path(P).read_text())
    t = json.loads(fin.targets_path(P).read_text())
    from webaggs.storage import Ledger
    for key, run in idx["runs"].items():
        led = Ledger(fin.runs_dir() / f"{run['run_id']}.sqlite")
        news = [e["new"] for *_x, e in led.measurements(run["run_id"], "U_hat")]
        led.close()
        assert max(news) <= t["meta"][key]["page_size"]     # Y_CAP held
    a5 = next(k for k, v in t["targets"].items() if v["doi"] == "10.7000/a5")
    assert idx["runs"][a5]["certificate"] == "abandoned"    # honest miss


def test_cohort_stops_at_the_certified_target(env, gate):
    fin, P, world, _d = env
    P = dict(P, target_certified=3)                 # pilot gives 1 -> 2 more
    _build(fin, P, world)
    st = _live(fin, P, world, gate)
    assert st["certified"] == 3 and st["complete"]
    assert st["done_new"] < st["listed"]            # stopped before the end
    assert _live(fin, P, world, gate)["done_new"] == st["done_new"]  # no-op


def test_refused_or_broken_index_aborts_the_run_and_it_restarts_clean(env, gate):
    fin, P, world, _d = env
    _build(fin, P, world)

    def refuse(ixs):                                # usage budget spent mid-walk
        real_get = ixs[0]._get
        ixs[0]._get = lambda url, params: (
            (429, None) if int(params["cursor"]) >= 20 else real_get(url, params))

    with pytest.raises(fin.StageBlocked, match="NOT a result"):
        _live(fin, P, world, gate, index_factory=_factory(world, refuse))
    idx = json.loads(fin.index_path(P).read_text())
    assert idx["runs"] == {} and len(idx["failures"]) == 1
    assert "refused" in idx["failures"][0]["why"]

    def dead(ixs):                                  # a page that never loads
        real_get = ixs[1]._get
        ixs[1]._get = lambda url, params: (
            (503, None) if int(params["cursor"]) == 10 else real_get(url, params))

    with pytest.raises(fin.StageBlocked, match="NOT a result"):
        _live(fin, P, world, gate, index_factory=_factory(world, dead))
    assert len(json.loads(fin.index_path(P).read_text())["failures"]) == 2

    st = _live(fin, P, world, gate)                 # healthy again
    assert st["done_new"] == 4 and st["failures"] == 2
    crashed = sorted(p.name for p in fin.runs_dir().glob("*cite_fin*crashed*"))
    assert len(crashed) == 2                        # both partial ledgers kept


def test_budget_preflight_blocks_before_anything_starts(env, gate):
    fin, P, world, _d = env
    _build(fin, P, world)
    with pytest.raises(fin.StageBlocked, match="usage left today"):
        _live(fin, P, world, gate, budget_probe=lambda: 0.0)
    assert not list(fin.runs_dir().glob("*cite_fin*"))      # no ledger opened
    assert _live(fin, P, world, gate, budget_probe=lambda: None,
                 max_new_runs=1)["done_new"] == 1   # unknown budget: proceed


def test_live_stage_refuses_without_the_gate(env, monkeypatch):
    fin, P, world, _d = env
    _build(fin, P, world)
    monkeypatch.delenv("RUN_LIVE", raising=False)
    with pytest.raises(fin.StageBlocked, match="RUN_LIVE"):
        fin.run_live(P, log=lambda *_: None)


# ---- stage 3 -------------------------------------------------------------------
def test_analysis_pools_both_cohorts_and_draws_every_figure(env, gate):
    fin, P, world, data = env
    _build(fin, P, world)
    _live(fin, P, world, gate)
    lines = []
    A = fin.analyze(P, log=lines.append)
    assert "Self-tests S1/S2/S3 passed over 7 runs" in lines[-1]   # 3 + 4
    S = A["summary"]
    assert S["runs_analyzed"] == 7 and not S["interim"]
    assert S["c1_below_diagonal"] == 0 and S["c1_points"] > 1000
    live = next(h for h in S["headline_pooled"] if h["eps"] == 0.7)
    assert live["certified"] == 4 and live["violations"] == 0
    assert live["violation_rate_upper95"] == pytest.approx(
        fin.cp_upper(0, 4), abs=1e-4)
    ext = next(h for h in S["headline_extension_only"] if h["eps"] == 0.7)
    assert ext["papers"] == 4 and ext["certified"] == 3
    # recall is measured against the ORACLE's list, not the indexes'
    runs = {r["title"][:28]: r for r in A["runs"]}
    a1 = runs["Synthetic Landmark Study a1 "]
    assert a1["recall"] == pytest.approx(380 / 400) and a1["n_spurious"] == 20
    assert a1["certified"] == 1 and a1["page_size"] == 2
    a5 = runs["Synthetic Landmark Study a5 "]
    assert a5["certified"] == 0 and a5["u_end"] == pytest.approx(0.4)
    for f in ("stops.csv", "calibration.csv", "shortfall.csv", "runs.csv",
              "summary.json"):
        assert (fin.final_dir() / f).stat().st_size > 0
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fin.style()
    for name in ("fig_calibration", "fig_coverage", "fig_anatomy",
                 "fig_recall_by_size", "fig_shortfall"):
        fig = getattr(fin, name)(A, P)
        fin.save(fig, name)
        plt.close(fig)
        assert (fin.final_dir() / f"{name}.pdf").stat().st_size > 1000
        assert (fin.final_dir() / f"{name}.png").stat().st_size > 1000


def test_a_missing_ledger_is_reported_not_silently_dropped(env, gate):
    fin, P, world, _d = env
    _build(fin, P, world)
    _live(fin, P, world, gate)
    victim = sorted(fin.runs_dir().glob("exp2c_cite_selftest_*.sqlite"))[0]
    victim.unlink()
    A = fin.analyze(P, log=lambda *_: None)
    assert A["summary"]["runs_analyzed"] == 6
    assert A["summary"]["ledgers_missing"] == [victim.stem]


def test_selection_stops_each_stratum_at_its_quota(env):
    fin, P, world, _d = env
    P = dict(P, per_stratum=1)
    oracle = _Oracle(world)
    info = fin.build_cohort(P, oa=_SelIndex("openalex", world, "oa"),
                            ep=_SelIndex("europepmc", world, "ep"),
                            oracle=oracle, log=lambda *_: None)
    assert info["n_papers"] == 2                    # one per stratum
    # candidates after the quota was met were never sent to the oracle
    assert oracle.calls < sum(1 for w in world if w["doi"] != "10.7000/pilot")


@pytest.mark.slow
def test_real_protocol_at_scale_the_walks_fit_and_the_certificate_fires(
        tmp_path, monkeypatch, gate):
    """Dress rehearsal of the REAL parameters (eps 0.6, tau_max 1150,
    reserve 60) on a 6,000-citer synthetic paper: the rule's page size
    must let both walks finish inside tau_max, the per-occasion bound must
    hold, and the stop test must fire where the arithmetic says."""
    from webaggs import config, design
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.delenv("WEBAGG_FINAL_OVERRIDES", raising=False)
    import final_exp2c as fin
    oa = _dois("s1", 6000)
    ep = oa[:5000] + _dois("s1e", 300)              # Europe PMC: 5,300 listed
    world = [_paper("s1", 6500, oa, ep, truth=oa[:5700] + _dois("s1t", 200))]
    P = fin.protocol(cohort="cite_scale", pilot_cohort="none",
                     strata=[[5000, 9000]], per_stratum=1, target_certified=99)
    assert (P["eps"], P["tau_max"], P["reserve"]) == (0.6, 1150, 60)
    _build(fin, P, world)
    t = json.loads(fin.targets_path(P).read_text())
    meta = next(iter(t["meta"].values()))
    y = meta["page_size"]
    assert y == 11                                  # 546 + 482 pages + 60 <= 1150
    st = _live(fin, P, world, gate)
    assert st["certified_new"] == 1
    A = fin.analyze(P, log=lambda *_: None)
    run = A["runs"][0]
    assert run["occasions"] <= P["tau_max"] - P["reserve"] + 2   # + 2 seed searches
    assert run["N"] == 6300 and run["u_end"] == pytest.approx(1300 / 6300, abs=1e-3)
    assert run["psi_end"] == pytest.approx(
        design.psi_at(6300, y, P["tau_max"]), abs=1e-3)
    assert run["bound_end"] < P["eps"] and run["live_stop"] == "certified"
    assert run["recall"] == pytest.approx(5700 / 5900, abs=1e-3)
    live = next(h for h in A["summary"]["headline_pooled"] if h["eps"] == 0.6)
    assert live["certified"] == 1 and live["violations"] == 0


class _Flaky(_Oracle):
    """Unreachable for chosen papers (by call order) for a while."""

    def __init__(self, world, down=lambda n, doi: False):
        super().__init__(world)
        self.down, self.n = down, 0

    def citers(self, doi, cutoff):
        from webaggs.oracle_opencitations import OracleUnavailable
        self.n += 1
        if self.down(self.n, doi):
            raise OracleUnavailable("RemoteDisconnected")
        return super().citers(doi, cutoff)


def _sel(fin, P, world, oracle):
    return fin.build_cohort(P, oa=_SelIndex("openalex", world, "oa"),
                            ep=_SelIndex("europepmc", world, "ep"),
                            oracle=oracle, log=lambda *_: None)


def test_an_unreachable_oracle_makes_the_paper_wait_and_decides_nothing(env):
    """A list that cannot be downloaded must not skip the paper: network
    luck would then choose the cohort. The paper waits, the others go on,
    nothing is frozen, and the resumed selection ends in exactly the cohort
    an undisturbed run produces."""
    fin, P, world, data = env
    flaky = _Flaky(world, down=lambda n, doi: n == 2)   # the 2nd paper drops
    with pytest.raises(fin.StageBlocked, match="waiting for the oracle"):
        _sel(fin, P, world, flaky)
    assert flaky.n > 2                              # it kept going past it
    assert not fin.cohort_frozen(P)
    pending = json.loads((fin.sel_dir(P) / "pending.json").read_text())
    decided = json.loads((fin.sel_dir(P) / "decisions.json").read_text())
    assert len(pending) == 1 and not set(pending) & set(decided)
    _build(fin, P, world)                           # resume
    resumed = fin.targets_path(P).read_text()
    assert json.loads((fin.sel_dir(P) / "pending.json").read_text()) == {}

    import shutil
    shutil.rmtree(fin.sel_dir(P))                   # an undisturbed run
    _build(fin, P, world)
    assert fin.targets_path(P).read_text() == resumed


def test_a_waiting_paper_is_never_dropped_automatically(env):
    fin, P, world, data = env
    victim = {}

    def down(n, doi):
        victim.setdefault("doi", doi) if n == 2 else None
        return doi == victim.get("doi")             # this one never works

    Q = fin.protocol(**OVERRIDES, oracle_fail_gap_s=0)
    for _ in range(6):                              # however often it fails
        with pytest.raises(fin.StageBlocked, match="Nothing was dropped"):
            _sel(fin, Q, world, _Flaky(world, down))
    decided = json.loads((fin.sel_dir(Q) / "decisions.json").read_text())
    assert victim["doi"] not in decided and not fin.cohort_frozen(Q)
    pend = json.loads((fin.sel_dir(Q) / "pending.json").read_text())
    assert pend[victim["doi"]]["fails"] == 6


def _sel_drop(fin, P, world, oracle, log=lambda *_: None):
    return fin.build_cohort(P, oa=_SelIndex("openalex", world, "oa"),
                            ep=_SelIndex("europepmc", world, "ep"),
                            oracle=oracle, log=log, drop_unreachable=True)


def test_an_unreachable_list_is_discarded_and_the_next_candidate_steps_in(env):
    """DROP_UNREACHABLE: one run, no leftovers. A list that fails, and
    fails again after the oracle has rested, is discarded with a dated
    reason; the stratum is refilled from the next candidates."""
    fin, P, world, data = env
    Q = fin.protocol(**OVERRIDES, oracle_cooloff_s=0)
    victim = {}

    def down(n, doi):
        victim.setdefault("doi", doi) if n == 2 else None
        return doi == victim.get("doi")             # this one never works

    _sel_drop(fin, Q, world, _Flaky(world, down))
    assert fin.cohort_frozen(Q)                     # finished in ONE call
    decided = json.loads((fin.sel_dir(Q) / "decisions.json").read_text())
    assert decided[victim["doi"]]["decision"] == "skip"
    assert decided[victim["doi"]]["why"].startswith("discarded on")
    t = json.loads(fin.targets_path(Q).read_text())
    assert victim["doi"] not in {v["doi"] for v in t["targets"].values()}
    assert json.loads((fin.sel_dir(Q) / "pending.json").read_text()) == {}


def test_a_list_that_fails_once_gets_a_second_try_before_it_is_discarded(env):
    """One silent spell must not cost a paper: the second try succeeds and
    the cohort equals the one an undisturbed run produces."""
    fin, P, world, data = env
    Q = fin.protocol(**OVERRIDES, oracle_cooloff_s=0)
    _sel_drop(fin, Q, world, _Flaky(world, lambda n, doi: n == 2))
    disturbed = fin.targets_path(Q).read_text()
    decided = json.loads((fin.sel_dir(Q) / "decisions.json").read_text())
    assert not any(str(d["why"]).startswith("discarded")
                   for d in decided.values())
    import shutil
    shutil.rmtree(fin.sel_dir(Q)); shutil.rmtree(fin.truth_dir(Q))
    _build(fin, Q, world)
    assert fin.targets_path(Q).read_text() == disturbed


def test_an_outage_stops_the_stage_before_it_empties_the_candidate_list(env):
    fin, P, world, data = env
    Q = fin.protocol(**OVERRIDES, oracle_cooloff_s=0)
    with pytest.raises(fin.StageBlocked, match="appears to be down"):
        _sel_drop(fin, Q, world, _Flaky(world, lambda n, doi: True))
    assert not fin.cohort_frozen(Q)
    f = fin.sel_dir(Q) / "decisions.json"
    decided = json.loads(f.read_text()) if f.exists() else {}
    gone = [d for d in decided.values() if str(d["why"]).startswith("discarded")]
    assert len(gone) <= 3                           # not the whole pool


def test_an_oracle_that_is_down_is_rested_and_selection_goes_on(env):
    fin, P, world, data = env
    flaky = _Flaky(world, down=lambda n, doi: True)
    seen = []
    with pytest.raises(fin.StageBlocked, match="waiting for the oracle"):
        fin.build_cohort(P, oa=_SelIndex("openalex", world, "oa"),
                         ep=_SelIndex("europepmc", world, "ep"),
                         oracle=flaky, log=seen.append)
    assert flaky.n == 3                             # asked 3 times, then rested
    assert any("not asked" in str(m) for m in seen) # ... but it kept screening
    pend = json.loads((fin.sel_dir(P) / "pending.json").read_text())
    assert len(pend) > 3
    assert sorted(v["fails"] for v in pend.values())[-3:] == [1, 1, 1]
    # nothing is decided on the oracle's silence
    f = fin.sel_dir(P) / "decisions.json"
    decided = json.loads(f.read_text()) if f.exists() else {}
    assert all(d["decision"] == "reject" for d in decided.values())


def test_a_paper_dropped_by_the_old_automatic_rule_waits_again(env):
    fin, P, world, data = env
    _build(fin, P, world)
    import shutil
    t = json.loads(fin.targets_path(P).read_text())
    doi = next(iter(t["targets"].values()))["doi"]
    shutil.rmtree(fin.truth_dir(P))                 # un-freeze (targets too)
    f = fin.sel_dir(P) / "decisions.json"
    decided = json.loads(f.read_text())
    decided[doi] = {"decision": "skip", "stratum": decided[doi]["stratum"],
                    "title": decided[doi]["title"],
                    "why": "oracle list could not be downloaded in 3 "
                           "separate attempts"}
    f.write_text(json.dumps(decided))
    _build(fin, P, world)                           # the oracle answers now
    assert json.loads(f.read_text())[doi]["decision"] == "ACCEPT"


def test_a_refused_token_stops_selection_and_decides_nothing(env):
    from webaggs.oracle_opencitations import OracleRefused
    fin, P, world, data = env

    class _Bad(_Oracle):
        def citers(self, doi, cutoff):
            raise OracleRefused("HTTP 403")

    with pytest.raises(fin.StageBlocked, match="OPENCITATIONS_ACCESS_TOKEN"):
        _sel(fin, P, world, _Bad(world))
    f = fin.sel_dir(P) / "decisions.json"           # may not exist yet
    decided = json.loads(f.read_text()) if f.exists() else {}
    assert not any(d["decision"] == "skip" for d in decided.values())


def _by_stratum(fin, P):
    t = json.loads(fin.targets_path(P).read_text())
    out = {}
    for name, m in t["meta"].items():
        out.setdefault(m["stratum"], []).append(t["targets"][name]["doi"])
    return out


def test_per_stratum_quotas_close_a_stratum_and_keep_what_it_has(env):
    """Addendum 2: a closed stratum keeps the papers accepted before the
    closure and is not asked for more; quota 0 takes nothing."""
    fin, P, world, data = env
    _build(fin, P, world)                           # 3 per stratum
    by = _by_stratum(fin, P)
    import shutil
    shutil.rmtree(fin.truth_dir(P))                 # un-freeze

    class _Count(_Oracle):
        asked = 0

        def citers(self, doi, cutoff):
            _Count.asked += 1
            return super().citers(doi, cutoff)

    Q = dict(P, quota=[3, 1])
    _sel(fin, Q, world, _Count(world))
    got = _by_stratum(fin, Q)
    assert sorted(got[0]) == sorted(by[0]) and len(got[1]) == 1
    assert got[1][0] in by[1]                       # one it already had
    assert _Count.asked == 0                        # nothing new was asked

    shutil.rmtree(fin.truth_dir(Q))
    _sel(fin, dict(P, quota=[3, 0]), world, _Count(world))
    assert set(_by_stratum(fin, P)) == {0}


def test_an_empty_oracle_list_is_not_an_answer(env):
    fin, P, world, data = env
    Q = fin.protocol(**OVERRIDES, oracle_cooloff_s=0)

    class _Empty(_Oracle):
        n = 0

        def citers(self, doi, cutoff):
            _Empty.n += 1
            if _Empty.n == 1:                       # the server hiccups once
                return [], {"raw_rows": 0}
            return super().citers(doi, cutoff)

    _sel_drop(fin, Q, world, _Empty(world))
    disturbed = fin.targets_path(Q).read_text()
    decided = json.loads((fin.sel_dir(Q) / "decisions.json").read_text())
    assert not any("only 0 citers" in str(d["why"]) for d in decided.values())
    import shutil
    shutil.rmtree(fin.sel_dir(Q)); shutil.rmtree(fin.truth_dir(Q))
    _build(fin, Q, world)
    assert fin.targets_path(Q).read_text() == disturbed


def test_a_cohort_with_a_tranche_still_to_come_is_never_complete(env):
    """Addendum 3: reaching the end of tranche 1 must not unlock a final
    analysis; only an interim one is possible."""
    fin, P, world, data = env
    _build(fin, P, world)
    order = json.loads(fin.targets_path(P).read_text())["order"]
    fin._write_json(fin.index_path(P), {"runs": {
        k: {"done": True, "certificate": "none"} for k in order}})
    assert fin.status(P)["complete"]
    assert not fin.status(dict(P, more_papers_planned=True))["complete"]
    assert fin.protocol()["more_papers_planned"] is True
    assert fin.protocol()["quota"] == [25, 5, 0, 0]


def test_an_interim_analysis_of_a_part_run_cohort_draws_every_figure(env, gate):
    """The morning-after case: some papers run, the cohort unfinished,
    ALLOW_INTERIM=True. Tables and all five figures must come out, marked
    interim."""
    fin, P, world, data = env
    _build(fin, P, world)
    _live(fin, P, world, gate, max_new_runs=2)
    Q = dict(P, more_papers_planned=True)
    assert fin.analyze(Q, log=lambda *_: None) is None          # locked
    A = fin.analyze(Q, allow_interim=True, log=lambda *_: None)
    assert A["summary"]["interim"] and A["summary"]["runs_analyzed"] == 5
    import matplotlib
    matplotlib.use("Agg")
    fin.style()
    for f in (fin.fig_calibration, fin.fig_coverage, fin.fig_anatomy,
              fin.fig_recall_by_size, fin.fig_shortfall):
        assert f(A, Q) is not None
