"""Exp 2-C FINAL evaluation: every stage behind one resumable entry point
(PREREGISTRATION_EXP2C_EXT.md). The notebook
notebooks/exp2c_final_evaluation.ipynb is a thin shell over these functions.

Stages, each idempotent (a re-run skips what is already done):

  build_cohort   ONLINE, no spend. Select the extension cohort BY RULE and
                 freeze its truth table from the withheld oracle.
  run_live       ONLINE, spend. One run per paper, in the frozen order,
                 until the certified-stop target is reached. Stops cleanly
                 when an index refuses access; the next call resumes.
  analyze        OFFLINE. Replay every pre-registered eps arm from the
                 ledgers of BOTH cohorts (the first five papers + the
                 extension), self-tests S1/S2/S3, tables, exact binomial
                 bounds. Locked until the cohort is complete.
  fig_*          OFFLINE. The paper figures, drawn from analyze()'s tables.

What is new relative to the first five runs, and only this (webaggr.pdf
Assumption 1(b), Def. 5): the index page size — which IS the per-occasion
novelty bound Y_CAP — is a per-paper constant fixed BEFORE the run by
page_size_rule() from the two indexes' public totals. Frontier, U_hat, psi,
the stop test, eps and tau_max are unchanged.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from webaggs import config, design              # noqa: E402
from webaggs.canon import canonical_doi, normalize_name  # noqa: E402
from webaggs.files import firmly, swap           # noqa: E402
from webaggs.indexes import Target, make_indexes  # noqa: E402
from webaggs.replay import (recall_at_step, recall_trajectory,  # noqa: E402
                            replay_stop)
from webaggs.storage import Ledger, fresh_ledger  # noqa: E402
from webaggs.truth import load_truth, truth_paths  # noqa: E402
from webaggs.types import sha16                 # noqa: E402

# --- the pre-registered protocol (PREREGISTRATION_EXP2C_EXT.md §2) --------
PROTOCOL = {
    "cohort": "cite_v2",            # the extension cohort
    "pilot_cohort": "cite_v1",      # the first five papers (rev 4, done)
    "eps": 0.6,                     # live epsilon — unchanged
    "arms": [0.9, 0.8, 0.7, 0.6],   # offline arms — unchanged
    "tau_max": 1150,                # capture-occasion cap — unchanged
    "delta_m": 0.05,
    "cutoff": "2023-12-31",
    "indexes": ["openalex", "europepmc"],
    # page-size rule (the one design change)
    "reserve": 60,                  # occasions kept free for web searches + retries
    "page_min": 2,
    "page_max": 100,                # OpenAlex's per-page maximum
    # cohort rule
    "strata": [[3000, 6000], [6000, 12000], [12000, 24000], [24000, 64000]],
    "per_stratum": 25,              # default quota of a stratum
    # Addendum 2 (2026-12-15): the oracle's API cannot deliver the citing
    # lists of the larger strata (5-27 MB). Strata 2-4 are closed: stratum 2
    # keeps the 5 papers accepted before the closure, strata 3-4 had none.
    # The rest of the cohort comes from stratum 1.  -> up to 100 papers
    # Addendum 3 (2026-12-16): the cohort is frozen and run in two tranches.
    # Tranche 1 = the 30 papers accepted so far (25 + 5). Tranche 2 (70 more
    # of stratum 1, same seeded order) is selected afterwards. While a
    # tranche is still to come, the cohort is not complete and every result
    # is interim.
    "quota": [25, 5, 0, 0],         # accepted papers per stratum (tranche 1)
    "final_quota": [95, 5, 0, 0],   # ... once tranche 2 is added
    "more_papers_planned": True,
    "year_max": 2021,
    "seed": 20261208,
    "elig_margin": 0.10,            # certificate must be possible with this slack
    "min_truth": 200,               # oracle must list at least this many citers
    # an oracle list that cannot be downloaded: the paper WAITS (it is never
    # dropped automatically) and is asked again on every later run
    "oracle_fail_gap_s": 1800,      # failed attempts are counted this far apart
    "oracle_down_streak": 3,        # this many papers in a row = server resting
    "oracle_cooloff_s": 1200,       # ... so do not ask it again for this long
    "oracle_outage_stop": 6,        # failures with no success between = outage
    "exclude_dois": ["10.1038/s41586-021-03819-2"],   # the pilot paper (AlphaFold 2)
    # cohort stopping rule: run in the frozen order until this many
    # statistically certified stops exist (both cohorts), or the list ends
    "target_certified": 60,
    "budget_usd": 25.0,
}

OPENALEX_LIST_COST = 0.0001         # $ per list request (OpenAlex pricing)


class StageBlocked(Exception):
    """A stage cannot proceed right now (gate closed, budget spent, index
    refusing). Nothing is damaged; fix the cause and run again."""


def protocol(**overrides) -> dict:
    """The protocol, with overrides from WEBAGG_FINAL_OVERRIDES (JSON) —
    that variable exists for the TEST SUITE; an experiment run sets none."""
    p = dict(PROTOCOL)
    env = os.environ.get("WEBAGG_FINAL_OVERRIDES")
    if env:
        p.update(json.loads(env))
    p.update(overrides)
    given = dict(json.loads(env) if env else {}, **overrides)
    if "strata" in given and "quota" not in given:
        p["quota"] = None           # other strata: per_stratum applies
        p.setdefault("final_quota", None)
        if "more_papers_planned" not in given:
            p["more_papers_planned"] = False
    return p


# --- where things live -----------------------------------------------------
def exp_dir() -> Path:
    return config.DATA_DIR / "experiments" / "exp2c"


def runs_dir() -> Path:
    return exp_dir() / "runs"


def final_dir() -> Path:
    return exp_dir() / "final"


def sel_dir(P) -> Path:
    return exp_dir() / f"selection_{P['cohort']}"


def index_path(P) -> Path:
    return exp_dir() / f"runs_index_{P['cohort']}.json"


def targets_path(P, cohort=None) -> Path:
    return truth_paths(config.DATA_DIR, cohort or P["cohort"])[0].parent \
        / "targets.json"


def truth_dir(P, cohort=None) -> Path:
    return truth_paths(config.DATA_DIR, cohort or P["cohort"])[0].parent


def _write_keys(path: Path, keys) -> None:
    """One record key per line, sorted, gzip with a fixed timestamp so the
    same list always gives the same bytes (and the same hash)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    body = ("\n".join(sorted(keys)) + "\n").encode("utf-8")
    with firmly(open, path, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as f:
            f.write(body)


def _read_keys(path: Path) -> set[str]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return {ln.strip() for ln in f if ln.strip()}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_paper_truth(P, paper: str) -> set[str]:
    """The frozen truth of ONE extension paper (the oracle's record keys),
    verified against the freeze manifest: an answer key that changed after
    freezing is refused, never used."""
    man = _read_json(truth_dir(P) / "manifest.json", {})
    entry = (man.get("papers") or {}).get(paper)
    if entry is None:
        raise RuntimeError(f"{paper!r} is not in the frozen truth manifest.")
    path = truth_dir(P) / entry["file"]
    if _sha256(path) != entry["sha256"]:
        raise RuntimeError(
            f"Truth file {path} does not match its freeze manifest — the "
            "answer key changed after freezing. Never edit a frozen key.")
    return _read_keys(path)


def verify_freeze(P) -> int:
    """Check every truth file against the manifest. -> number of papers."""
    man = _read_json(truth_dir(P) / "manifest.json", {})
    for paper in man.get("papers") or {}:
        load_paper_truth(P, paper)
    return len(man.get("papers") or {})


def _read_json(path: Path, default):
    return json.loads(firmly(path.read_text, encoding="utf-8")) \
        if path.exists() else default


def _write_json(path: Path, obj, *, seconds: float | None = None) -> None:
    """Write-then-rename, so an interrupt can never leave a half file.
    `seconds`: how long to wait for a file another program has open."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    firmly(tmp.write_text, json.dumps(obj, indent=1), encoding="utf-8",
           seconds=seconds)
    swap(tmp, path, seconds=seconds)


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        firmly(path.write_text, "", encoding="utf-8")
        return
    with firmly(open, path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# --- the design arithmetic ---------------------------------------------------
def page_size_rule(n_oa: int, n_ep: int, P) -> int | None:
    """The per-paper page size = Y_CAP (Assumption 1b), fixed before the run.

    psi = Y_CAP*(1+beta)*sqrt(2*tau_max*ln(1/delta_M))/N shrinks with the
    page size, but the frontier stays hot until every page is issued, so
    both walks must fit inside tau_max. The rule takes the SMALLEST page
    size whose two walks, plus a reserve for web searches and retries,
    still fit. It reads only the two indexes' public totals.
    -> None when even the largest allowed page does not fit."""
    for y in range(P["page_min"], P["page_max"] + 1):
        pages = math.ceil(n_oa / y) + math.ceil(n_ep / y)
        if pages + P["reserve"] <= P["tau_max"]:
            return y
    return None


def eligibility(n_oa: int, n_ep: int, P) -> tuple[bool, str, int | None]:
    """Is the certificate within reach for this paper?
    Best case: the smaller index is contained in the larger one, so
    N = max and the singleton share is u_min = 1 - min/max. Eligible iff
    u_min + psi(N) <= eps - margin at the rule's page size (the margin
    leaves room for the indexes not being nested). Uses public index
    totals only — no overlap sampling, no oracle."""
    if min(n_oa, n_ep) <= 0:
        return False, "an index lists no citers", None
    y = page_size_rule(n_oa, n_ep, P)
    if y is None:
        return False, "too many citers for tau_max at the largest page", None
    big, small = max(n_oa, n_ep), min(n_oa, n_ep)
    u_min = 1 - small / big
    psi = design.psi_at(big, y, P["tau_max"], config.BETA, P["delta_m"])
    if u_min + psi > P["eps"] - P["elig_margin"]:
        return False, (f"certificate out of reach from index totals "
                       f"(u_min {u_min:.2f} + psi {psi:.2f})"), y
    return True, "", y


def cp_upper(x: int, n: int, conf: float = 0.95) -> float:
    """Exact (Clopper-Pearson) one-sided upper confidence bound on a
    binomial rate after x events in n trials. x = 0 gives 1 - 0.05**(1/n),
    the 'rule of three' (about 3/n)."""
    if n <= 0 or x >= n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(60):                         # bisection on the binomial CDF
        mid = (lo + hi) / 2
        cdf = sum(math.comb(n, k) * mid ** k * (1 - mid) ** (n - k)
                  for k in range(x + 1))
        lo, hi = (mid, hi) if cdf > 1 - conf else (lo, mid)
    return hi


# ============================================================================
# Stage 1: cohort selection + truth freeze (online, no spend)
# ============================================================================
def cohort_frozen(P) -> bool:
    # the manifest is written LAST, so its presence means a complete freeze
    return (truth_dir(P) / "manifest.json").exists() \
        and targets_path(P).exists()


def _oa_refused(status) -> bool:
    return status in (401, 402, 403, 429)


def fetch_pool(oa, P, log=print) -> list[dict]:
    """The candidate pool: OpenAlex research articles in the life/health
    sciences, published <= year_max, with a DOI and a PMID, and at least
    the smallest stratum's citation count. Cached on disk."""
    cache = sel_dir(P) / "pool.json"
    if cache.exists():
        return _read_json(cache, [])
    cutoff_year = int(P["cutoff"][:4])
    lo = P["strata"][0][0]
    flt = ",".join(["type:article", f"publication_year:<{P['year_max'] + 1}",
                    "has_doi:true", "has_pmid:true",
                    f"cited_by_count:>{lo - 1}",
                    "primary_topic.domain.id:1|4"])
    out, cursor, pages = [], "*", 0
    while cursor:
        status, data = oa._get(oa.BASE, {
            "filter": flt, "per-page": 100, "cursor": cursor,
            "select": "id,doi,display_name,publication_year,"
                      "cited_by_count,counts_by_year,ids",
            **oa._key()})
        if _oa_refused(status):
            raise StageBlocked(
                "OpenAlex refused the pool query (HTTP "
                f"{status}): set OPENALEX_API_KEY in .env, or today's usage "
                "budget is spent — run again after midnight UTC.")
        if status != 200 or data is None:
            raise StageBlocked(f"OpenAlex pool query failed (HTTP {status}); "
                               "check the network and run again.")
        for w in data.get("results") or []:
            pmid = str((w.get("ids") or {}).get("pmid") or "")
            pmid = pmid.rstrip("/").rsplit("/", 1)[-1]
            doi = canonical_doi(w.get("doi"))
            if not doi or not pmid.isdigit():
                continue
            title = re.sub(r"<[^>]+>", "", str(w.get("display_name") or ""))
            life = int(w.get("cited_by_count") or 0)
            # citations OpenAlex attributes to years after the cutoff
            after = sum(int(y.get("cited_by_count") or 0)
                        for y in w.get("counts_by_year") or []
                        if int(y.get("year") or 0) > cutoff_year)
            out.append({"title": " ".join(title.split()), "doi": doi,
                        "pmid": pmid,
                        "oa_id": str(w.get("id") or "").rsplit("/", 1)[-1],
                        "year": w.get("publication_year"),
                        "lifetime": life, "est_at_cutoff": life - after})
        pages += 1
        if pages % 20 == 0:
            log(f"  pool: {len(out)} works read ...")
        cursor = (data.get("meta") or {}).get("next_cursor") \
            if data.get("results") else None
    if not out:
        raise StageBlocked("OpenAlex returned an empty candidate pool.")
    _write_json(cache, out)
    return out


def _index_total(ix, cand, handle, P):
    """One small request: how many citers <= cutoff the index reports."""
    tgt = Target(title=cand["title"], doi=cand["doi"], pmid=cand["pmid"])
    src, page = ix.fetch_page(tgt, handle, ix.first_cursor, 1, P["cutoff"],
                              "select")
    if page is None and src.status == "paywall":
        raise StageBlocked(
            f"{ix.name} refused access during selection: set its API key, or "
            "today's usage budget is spent — run again after midnight UTC. "
            "Everything decided so far is saved.")
    if page is None:
        # a network failure tells us nothing about the paper: stop, do not
        # record a decision, and let the next Run All ask again
        raise StageBlocked(
            f"{ix.name} did not answer during selection ({src.status}). "
            "Nothing was decided for this paper — run again to continue. "
            "Everything decided so far is saved.")
    return page.total


def build_cohort(P, *, oa=None, ep=None, oracle=None, log=print,
                 drop_unreachable=False) -> dict:
    """Select the extension cohort by the pre-registered rule and freeze
    its truth. Resumable: every decision is cached as it is made.

    Rule (PREREGISTRATION_EXP2C_EXT.md §3), applied mechanically:
      pool -> size strata on the citation count at the cutoff -> fixed-seed
      shuffle inside each stratum -> walk each stratum's list, accepting a
      paper iff (a) the certificate is arithmetically possible from the two
      indexes' totals and (b) the oracle returns a self-validated citing
      list of at least min_truth works -> stop at per_stratum accepted.
    No recall, overlap or run outcome is looked at."""
    if cohort_frozen(P):
        t = _read_json(targets_path(P), {})
        return {"frozen": True, "n_papers": len(t.get("order", []))}
    if os.environ.get("RUN_ONLINE") != "1" and oa is None:
        raise StageBlocked("RUN_ONLINE != 1 — the selection stage needs the "
                           "network (it spends nothing).")
    from webaggs.indexes import EuropePMCIndex, OpenAlexIndex
    from webaggs.oracle_opencitations import OpenCitationsDriver, OracleError
    # selection runs for hours: ride out a blip of a few minutes
    oa = oa or OpenAlexIndex(retries=6, cooldown=10.0)
    ep = ep or EuropePMCIndex(retries=6, cooldown=10.0)
    # big citing lists are several MB: allow a few retries per download
    oracle = oracle or OpenCitationsDriver(attempts=1)
    sd = sel_dir(P)

    pool = fetch_pool(oa, P, log)
    # never re-select the first five papers or a pilot paper
    excluded = {canonical_doi(d) for d in P["exclude_dois"]}
    pilot_t = _read_json(targets_path(P, P["pilot_cohort"]), {})
    excluded |= {canonical_doi(v["doi"])
                 for v in (pilot_t.get("targets") or {}).values()}
    taken_names = set((pilot_t.get("targets") or {}).keys())

    decisions = _read_json(sd / "decisions.json", {})
    pending = _read_json(sd / "pending.json", {})   # papers awaiting the oracle
    # papers dropped by the earlier automatic 3-attempt rule wait again:
    # one rule for every paper (prereg §5, revision of 2026-12-15)
    for doi in [k for k, v in decisions.items()
                if str(v.get("why", "")).startswith(_OLD_AUTO_DROP)]:
        pending.setdefault(doi, {"fails": 3, "counted_at": None})
        del decisions[doi]
    # an empty oracle list was once recorded as a rejection: undo it
    for doi in [k for k, v in decisions.items()
                if v.get("why") == "oracle lists only 0 citers"]:
        del decisions[doi]
        pending.setdefault(doi, {"fails": 1, "counted_at": None})
    if pending:
        _write_json(sd / "pending.json", pending)
        _write_json(sd / "decisions.json", decisions)
    streak = 0                                      # oracle failures in a row
    rest_until = 0.0                                # oracle not asked before this
    dry = 0                                         # failures since a success
    base_names = set(taken_names)
    # One pass walks every stratum. With drop_unreachable, papers that are
    # only waiting for the oracle's rest to end are asked again in a further
    # pass of the same run, so the stage finishes without leftovers.
    for _pass in range(500):
        taken_names = set(base_names)               # rebuilt on every pass
        waiting: list[str] = []                         # ... still waiting this run
        accepted_by_stratum: list[list[dict]] = []
        for si, (lo, hi) in enumerate(P["strata"]):
            cands = sorted((c for c in pool if lo <= c["est_at_cutoff"] < hi
                            and c["doi"] not in excluded),
                           key=lambda c: c["doi"])
            random.Random(f"{P['seed']}:{si}").shuffle(cands)
            acc: list[dict] = []
            log(f"stratum {si + 1} ({lo:,}-{hi:,} citers): {len(cands)} "
                f"candidates in the pool, quota {_quota(P, si)}")
            n_wait = 0                                  # waiting in this stratum
            for c in cands:
                # accepted + waiting already fill the quota: no need to look
                # further until the waiting papers are settled
                if len(acc) + n_wait >= _quota(P, si):
                    break
                d = decisions.get(c["doi"])
                if d is None:
                    try:
                        d = _decide(c, si, oa, ep, oracle, OracleError, P, sd,
                                    ask_oracle=time.time() >= rest_until)
                    except _OracleDown as e:
                        # The list could not be downloaded. Do not decide and do
                        # not stop: the paper waits, selection goes on, and the
                        # paper is asked again on every later run. The cohort is
                        # frozen only when nobody is waiting, so the result does
                        # not depend on when the server was busy.
                        prev = pending.get(c["doi"]) or {}
                        failed_before = prev.get("fails", 0) >= 1 and (
                            time.time() - (prev.get("counted_at") or 0)
                            >= P["oracle_cooloff_s"])
                        if e.asked:
                            dry += 1
                            if dry >= P["oracle_outage_stop"]:
                                # nothing has come through for a long time:
                                # an outage must not empty the candidate list
                                _note_oracle_failure(pending, c["doi"],
                                                     str(e), P)
                                _write_json(sd / "pending.json", pending)
                                raise StageBlocked(
                                    f"The oracle has failed {dry} times with "
                                    "no success in between, so it appears to "
                                    "be down or unable to deliver lists of "
                                    f"this size (stratum {si + 1}). Nothing "
                                    "more is discarded. Everything decided is "
                                    "saved: run again later.")
                        if e.asked:
                            _note_oracle_failure(pending, c["doi"], str(e), P)
                            streak += 1
                        else:
                            pending.setdefault(c["doi"],
                                               {"fails": 0, "counted_at": None})
                        _write_json(sd / "pending.json", pending)
                        if drop_unreachable and e.asked and failed_before:
                            # the experimenter's decision (notebook switch
                            # DROP_UNREACHABLE): a list that fails twice, the
                            # second time after the oracle has rested, is
                            # discarded and the next candidate steps in
                            d = {"decision": "skip", "stratum": si,
                                 "title": c["title"],
                                 "why": "discarded on "
                                        f"{time.strftime('%Y-%m-%d')}: oracle list "
                                        "could not be downloaded in "
                                        f"{pending[c['doi']]['fails']} attempts"}
                        else:
                            waiting.append(c["doi"])
                            n_wait += 1
                            log(f"  wait   {c['title'][:52]:52s} "
                                + (f"oracle unreachable (attempt "
                                   f"{pending[c['doi']]['fails']})" if e.asked
                                   else "oracle is resting, not asked"))
                            if e.asked and streak >= P["oracle_down_streak"]:
                                # several in a row: stop asking for a while, but
                                # keep screening candidates on the index totals
                                rest_until = time.time() + P["oracle_cooloff_s"]
                                streak = 0
                                log("  ....   the oracle failed "
                                    f"{P['oracle_down_streak']} times in a row: "
                                    "not asking it for "
                                    f"{P['oracle_cooloff_s'] // 60} minutes")
                            continue
                    if "truth" in d or str(d.get("why", "")).startswith("oracle:"):
                        streak = 0                      # the oracle answered
                        dry = 0
                    pending.pop(c["doi"], None)
                    _write_json(sd / "pending.json", pending)
                    decisions[c["doi"]] = d
                    _write_json(sd / "decisions.json", decisions)
                    log(f"  {d['decision']:6s} {c['title'][:52]:52s} "
                        f"{d.get('why') or ''}")
                name = normalize_name(c["title"])
                if d["decision"] == "ACCEPT":
                    if len(name) < 15 or name in taken_names:
                        d["decision"], d["why"] = "skip", "title unusable as a key"
                        _write_json(sd / "decisions.json", decisions)
                        continue
                    taken_names.add(name)
                    acc.append({**c, **d})
            accepted_by_stratum.append(acc)

        if not (waiting and drop_unreachable):
            break
        # sleep until the oracle may be asked again, then walk once more
        # (decided papers are read from the cache: no request is repeated)
        due = max([rest_until] + [
            (pending[d].get("counted_at") or 0) + P["oracle_cooloff_s"]
            for d in waiting if d in pending])
        pause = max(0.0, due - time.time())
        log(f"  ....   {len(waiting)} paper(s) wait for the oracle: asking "
            f"again in {pause / 60:.0f} minutes")
        time.sleep(pause)

    if waiting:
        got = ", ".join(f"stratum {i + 1}: {len(a)}"
                        for i, a in enumerate(accepted_by_stratum))
        raise StageBlocked(
            f"{len(waiting)} paper(s) are waiting for the oracle, which could "
            "not deliver their citing lists this time. Nothing was dropped "
            f"and everything decided is saved (accepted so far — {got}). Run "
            "again later to retry them, or set DROP_UNREACHABLE = True to "
            "discard lists that fail twice and take the next candidates.")

    # run order: interleave the strata (1st of each, 2nd of each, ...) so a
    # run that stops early at the certified target still spans all sizes
    order = []
    for j in range(max((len(a) for a in accepted_by_stratum), default=0)):
        order += [a[j] for a in accepted_by_stratum if j < len(a)]
    if not order:
        raise StageBlocked("No candidate passed the rule — nothing frozen.")

    # ---- freeze: truth files (hash-locked), targets, audit trail ----------
    # One compressed key file per paper: a single CSV for ~100 papers would
    # be hundreds of MB. The manifest carries every file's SHA-256 and is
    # written last, so a half-finished freeze is never mistaken for one.
    td = truth_dir(P)
    targets, meta, papers, n_rows = {}, {}, {}, 0
    for c in order:
        name = normalize_name(c["title"])
        fname = f"papers/{sha16(c['doi'])}.txt.gz"
        keys = _read_keys(sd / "truth" / f"{sha16(c['doi'])}.txt.gz")
        _write_keys(td / fname, keys)
        papers[name] = {"file": fname, "sha256": _sha256(td / fname),
                        "n": len(keys), "doi": c["doi"]}
        n_rows += len(keys)
        targets[name] = {"title": c["title"], "doi": c["doi"],
                         "pmid": c["pmid"]}
        meta[name] = {k: c[k] for k in (
            "stratum", "page_size", "n_oa", "n_ep", "truth", "oa_id",
            "year", "est_at_cutoff")}
    _write_json(targets_path(P), {
        "cutoff": P["cutoff"], "oracle": "opencitations",
        "protocol": P, "targets": targets,
        "order": [normalize_name(c["title"]) for c in order], "meta": meta})
    _write_csv(td / "selection_report.csv", [
        {"doi": doi, **{k: d.get(k, "") for k in (
            "decision", "why", "stratum", "n_oa", "n_ep", "page_size",
            "truth", "title")}}
        for doi, d in decisions.items()])
    _write_json(td / "manifest.json", {
        "cohort": P["cohort"], "n_rows": n_rows, "papers": papers})
    log(f"\nFROZEN: {len(order)} papers, {n_rows:,} truth records -> {td}")
    return {"frozen": True, "n_papers": len(order)}


def _quota(P, si: int) -> int:
    """How many papers stratum si may contribute."""
    q = P.get("quota")
    return int(q[si]) if q else int(P["per_stratum"])


class _OracleDown(Exception):
    """The oracle could not deliver this paper's list right now.
    asked=False: it was not even asked (it is resting after failures)."""

    def __init__(self, detail: str, asked: bool = True):
        super().__init__(detail)
        self.asked = asked


_OLD_AUTO_DROP = "oracle list could not be downloaded in"


def _note_oracle_failure(pending: dict, doi: str, detail: str, P) -> None:
    """Count one failed attempt for a waiting paper (information only: no
    paper is dropped by a count). Attempts closer together than
    oracle_fail_gap_s count once."""
    now = time.time()
    rec = pending.setdefault(doi, {"fails": 0, "counted_at": None})
    last = rec["counted_at"]
    if last is None or now - last >= P["oracle_fail_gap_s"]:
        rec["fails"] += 1
        rec["counted_at"] = now
    rec["detail"] = detail


def _decide(c, si, oa, ep, oracle, OracleError, P, sd,
            ask_oracle=True) -> dict:
    """One candidate against the rule. -> a decision record (cached)."""
    from webaggs.oracle_opencitations import OracleRefused, OracleUnavailable
    d = {"decision": "skip", "why": "", "stratum": si, "title": c["title"]}
    n_oa = _index_total(oa, c, c["oa_id"], P)
    n_ep = _index_total(ep, c, c["pmid"], P)
    if n_oa is None or n_ep is None:
        d["why"] = "an index did not answer"
        return d
    d.update(n_oa=int(n_oa), n_ep=int(n_ep))
    ok, why, y = eligibility(int(n_oa), int(n_ep), P)
    d["page_size"] = y
    if not ok:
        d.update(decision="reject", why=why)
        return d
    if not ask_oracle:
        raise _OracleDown("not asked", asked=False)
    try:
        citers, rep = oracle.citers(c["doi"], P["cutoff"])
    except OracleRefused:
        # a wrong token must never be recorded as a decision about a paper
        raise StageBlocked(
            "The oracle refused the request (HTTP 401/403). Check "
            "OPENCITATIONS_ACCESS_TOKEN in .env (or remove the line), then "
            "run again. Nothing was decided for this paper.")
    except OracleUnavailable as e:
        # unreachable oracle = no information about this paper. Deciding now
        # would let network luck choose the cohort: the caller makes it wait.
        raise _OracleDown(str(e)[:260])
    except OracleError as e:
        d.update(decision="skip", why=f"oracle: {str(e)[:60]}")
        return d
    if not rep.get("raw_rows"):
        # A candidate has thousands of citers in both indexes. An EMPTY
        # oracle list is the server misbehaving, not an answer: wait.
        raise _OracleDown("the oracle returned an empty list")
    d["truth"] = len(citers)
    if len(citers) < P["min_truth"]:
        d.update(decision="reject",
                 why=f"oracle lists only {len(citers)} citers")
        return d
    # keep the oracle's list now: the freeze copies exactly these keys
    _write_keys(sd / "truth" / f"{sha16(c['doi'])}.txt.gz",
                [r["key"] for r in citers])
    d["decision"] = "ACCEPT"
    return d


# ============================================================================
# Stage 2: live runs (online, spend) — resumable
# ============================================================================
def _pilot_runs(P) -> dict:
    """The first cohort's finished runs, from its own runs index."""
    idx = _read_json(exp_dir() / "runs_index.json", {})
    prefix = f"exp2c_{P['pilot_cohort']}_"
    return {k: v for k, v in idx.items()
            if v.get("done") and str(v.get("run_id", "")).startswith(prefix)}


def status(P) -> dict:
    """Where the experiment stands (no network, no truth opened)."""
    t = _read_json(targets_path(P), {})
    order = t.get("order", [])
    runs = _read_json(index_path(P), {}).get("runs", {})
    done = [k for k in order if runs.get(k, {}).get("done")]
    cert_new = sum(1 for k in done
                   if runs[k]["certificate"] == "statistical")
    idx = _read_json(index_path(P), {})
    pilot = _pilot_runs(P)
    cert_pilot = sum(1 for v in pilot.values()
                     if v.get("certificate") == "statistical")
    certified = cert_new + cert_pilot
    # the list's end closes the cohort only when no further tranche is planned
    complete = bool(order) and (certified >= P["target_certified"]
                                or (len(done) == len(order)
                                    and not P.get("more_papers_planned")))
    return {"frozen": cohort_frozen(P), "listed": len(order),
            "done_new": len(done), "certified_new": cert_new,
            "done_pilot": len(pilot), "certified_pilot": cert_pilot,
            "certified": certified, "target": P["target_certified"],
            "complete": complete,
            "failures": len(idx.get("failures", []))}


def openalex_budget() -> float | None:
    """Usage dollars left today on the OpenAlex key (None = unknown)."""
    import requests
    try:
        r = requests.get("https://api.openalex.org/rate-limit", timeout=20,
                         params={"api_key": os.environ.get("OPENALEX_API_KEY", "")})
        rl = r.json()["rate_limit"]
        return float(rl.get("daily_remaining_usd") or 0) \
            + float(rl.get("prepaid_remaining_usd") or 0)
    except Exception:
        return None                              # never block on the probe


def run_live(P, *, search=None, gate=None, llm=None, fetch=None,
             index_factory=None, budget_probe=None,
             max_new_runs: int | None = None, log=print) -> dict:
    """Run the frozen cohort in order until the certified target is met.

    Every run uses the paper's pre-fixed page size as Y_CAP and the
    unchanged stop test (webaggr.pdf §3.3). A run whose index walk cannot
    be completed is an INFRASTRUCTURE FAILURE, not a result: its ledger is
    set aside, the failure is recorded, and the paper is run again from a
    clean ledger on the next call (prereg-ext §6)."""
    if not cohort_frozen(P):
        raise StageBlocked("The cohort is not frozen yet — run build_cohort.")
    real = search is None
    if real:
        if not config.live_enabled():
            raise StageBlocked("RUN_LIVE != 1 — refusing live spend.")
        for env in (config.OPENAI_API_KEY_ENV, config.SERPER_API_KEY_ENV,
                    "OPENALEX_API_KEY"):
            if not os.environ.get(env):
                raise StageBlocked(f"{env} is not set (put it in .env).")
        from webaggs.conformal import ConformalGate
        from webaggs.search import SerperBackend
        search = SerperBackend()
        gate = gate or ConformalGate.load()
        budget_probe = budget_probe or openalex_budget
    if index_factory is None:
        # patient transport: ~5 minutes of retries per page before giving up
        def index_factory(_meta):
            return make_indexes(P["indexes"], retries=6, cooldown=20.0)
    from webaggs.pipeline import RunAborted, end_to_end

    t = _read_json(targets_path(P), {})
    idx = _read_json(index_path(P), {"runs": {}, "failures": []})
    verify_freeze(P)                             # every truth file's hash
    extra = {k: v for k, v in (("llm", llm), ("fetch", fetch)) if v}
    ran = 0
    for pos, key in enumerate(t["order"], start=1):
        st = status(P)
        if st["certified"] >= P["target_certified"]:
            log(f"target reached: {st['certified']} certified stops.")
            break
        if idx["runs"].get(key, {}).get("done"):
            continue
        if max_new_runs is not None and ran >= max_new_runs:
            log(f"[stop] max_new_runs={max_new_runs} reached.")
            break
        tgt, m = Target(**t["targets"][key]), t["meta"][key]
        y = int(m["page_size"])
        # ---- pre-flight: enough OpenAlex usage for the whole walk? --------
        need = math.ceil(m["n_oa"] / y) * OPENALEX_LIST_COST * 1.2 + 0.002
        left = budget_probe() if budget_probe else None
        if left is not None and left < need:
            raise StageBlocked(
                f"OpenAlex usage left today (${left:.3f}) is below what the "
                f"next paper needs (${need:.3f}). Nothing was started. Run "
                "again after midnight UTC, or add prepaid usage.")
        run_id = f"exp2c_{P['cohort']}_{sha16(tgt.doi)[:12]}"
        ledger = fresh_ledger(runs_dir(), run_id)
        log(f"[{pos}/{len(t['order'])}] {tgt.title[:58]} "
            f"(page size {y}) ...")
        t0 = time.time()
        try:
            ans = end_to_end(
                tgt.title, run_id, ledger, search=search, gate=gate,
                eps_g=P["eps"], delta_m=P["delta_m"],
                budget_usd=P["budget_usd"], max_steps=P["tau_max"],
                target=tgt, indexes=index_factory(m), cutoff=t["cutoff"],
                page_size=y, y_cap=y, abort_on_index_failure=True, **extra)
        except RunAborted as e:
            idx["failures"].append({
                "paper": key, "run_id": run_id, "why": str(e)[:200],
                "at": time.strftime("%Y-%m-%d %H:%M:%S")})
            _write_json(index_path(P), idx)
            raise StageBlocked(
                f"Run aborted, NOT a result: {e}. The partial ledger will be "
                "set aside and this paper re-run from scratch next time. If "
                "an index refused access, wait for the usage budget to reset "
                "(midnight UTC).") from e
        finally:
            ledger.close()                       # frees the file (Windows)
        idx["runs"][key] = {
            "done": True, "run_id": run_id, "doi": tgt.doi,
            "stop_reason": ans.stop_reason, "certificate": ans.certificate,
            "n_records": ans.n_records, "page_size": y,
            "minutes": round((time.time() - t0) / 60, 1)}
        _write_json(index_path(P), idx)
        ran += 1
        log(f"    -> {ans.stop_reason} / {ans.certificate}: "
            f"{ans.n_records:,} citing papers, "
            f"{idx['runs'][key]['minutes']} min")
    return status(P)


# ============================================================================
# Stage 3: offline analysis — locked until the cohort is complete
# ============================================================================
def _collect_runs(P) -> list[dict]:
    """Every finished run of both cohorts, with what analysis needs."""
    runs = []
    pilot_meta = _read_json(targets_path(P, P["pilot_cohort"]), {})
    for key, v in sorted(_pilot_runs(P).items()):
        runs.append({"cohort": P["pilot_cohort"], "paper": key,
                     "run_id": v["run_id"],
                     "page_size": (v.get("params") or {}).get(
                         "page_size", config.INDEX_PAGE_SIZE),
                     "stratum": "",
                     "title": (pilot_meta.get("targets") or {}).get(
                         key, {}).get("title", key)})
    t = _read_json(targets_path(P), {})
    idx = _read_json(index_path(P), {"runs": {}})
    for key in t.get("order", []):
        v = idx["runs"].get(key)
        if v and v.get("done"):
            runs.append({"cohort": P["cohort"], "paper": key,
                         "run_id": v["run_id"], "page_size": v["page_size"],
                         "stratum": t["meta"][key]["stratum"],
                         "title": t["targets"][key]["title"]})
    return runs


def analyze(P, *, allow_interim: bool = False, log=print) -> dict | None:
    """Replay every arm from the ledgers, run the self-tests, write the
    tables. Returns None (and opens no truth table) while the cohort is
    incomplete, unless allow_interim=True — looking at recall before the
    runs are finished is exactly what the pre-registration forbids."""
    st = status(P)
    if not st["complete"] and not allow_interim:
        log(f"ANALYSIS LOCKED: {st['certified']} of {st['target']} certified "
            f"stops so far ({st['done_new']} of {st['listed']} extension "
            "papers run). Run the live stage again to continue.")
        return None
    arms = sorted(float(e) for e in P["arms"])   # strictest first
    pilot_truth = None
    stops, cal, short, per_run, missing = [], [], [], [], []
    n_points = n_below = 0
    for r in _collect_runs(P):
        path = runs_dir() / f"{r['run_id']}.sqlite"
        if not path.exists():
            missing.append(r["run_id"])
            continue
        if r["cohort"] == P["cohort"]:
            truth_keys = load_paper_truth(P, r["paper"])   # hash-verified
        else:
            if pilot_truth is None:                        # the first cohort
                pilot_truth = load_truth(config.DATA_DIR, r["cohort"])
            truth_keys = set(pilot_truth[r["paper"]])
        led = Ledger(path)
        ms = led.measurements(r["run_id"], metric="U_hat")
        # join on the record SUB-key (the citing work's DOI key): the entity
        # prefix is truncated for long titles and carries no information
        cov = [(s, rk.split("|", 1)[1]) for s, rk in led.coverage(r["run_id"])]
        live = led.stop(r["run_id"])
        led.close()
        name = r["paper"]
        if not ms or live is None:
            raise RuntimeError(f"{r['run_id']}: ledger has no finished run.")

        # S3: the ledger's records must join the truth table
        assert not cov or any(rk in truth_keys for _s, rk in cov), (
            f"S3 FAILED for {name}: no ledger record joins the truth table "
            "— a key mismatch, not a result.")
        # S1: replay at the run's own eps reproduces its live certified stop
        live_eps = float((live[2] or {}).get("eps_g", P["eps"]))
        if live[1] == "certified":
            rr = replay_stop(ms, live_eps)
            assert rr.stop_step == live[0], (
                f"S1 FAILED for {name}: live stop at step {live[0]}, replay "
                f"says {rr.stop_step}.")
        # S2 + arms
        prev = None
        for eps in arms:
            rr = replay_stop(ms, eps)
            if prev is not None:
                assert rr.stop_step is not None and rr.stop_step <= prev, (
                    f"S2 FAILED for {name}: stop steps not monotone in eps.")
            prev = rr.stop_step if rr.stop_step is not None else prev
            recall = recall_at_step(cov, truth_keys, rr.stop_step)
            fired = rr.stop_step is not None
            stops.append({"cohort": r["cohort"], "paper": name, "eps": eps,
                          "stop_step": rr.stop_step if fired else "",
                          "stop_kind": "statistical" if fired else "censored",
                          "recall_at_stop": round(recall, 4),
                          "promised": round(1 - eps, 4),
                          "violated": int(fired and recall < 1 - eps)})
            by_stop = {rk for s, rk in cov if rk in truth_keys
                       and (rr.stop_step is None or s <= rr.stop_step)}
            ever = {rk for _s, rk in cov if rk in truth_keys}
            short.append({"cohort": r["cohort"], "paper": name, "eps": eps,
                          "n_truth": len(truth_keys),
                          "lost_to_stopping": len(ever - by_stop),
                          "never_discovered": len(truth_keys - ever)})

        # C1: claimed bound vs actual unseen share, at every step
        traj = dict(recall_trajectory(cov, truth_keys))
        running = 0.0
        for step, _g, _m, u, extra in ms:
            running = traj.get(step, running)
            claimed = min(u + extra["psi"], 1.0)
            n_points += 1
            n_below += int(claimed < 1 - running)
            cal.append({"paper": name, "step": step,
                        "claimed_unseen": round(claimed, 4),
                        "raw_U_hat": round(min(u, 1.0), 4),
                        "realized_unseen": round(1 - running, 4)})

        last_u, last = ms[-1][3], ms[-1][4]
        found = {rk for _s, rk in cov}
        per_run.append({
            "cohort": r["cohort"], "paper": name, "title": r["title"],
            "stratum": r["stratum"], "page_size": r["page_size"],
            "occasions": last["T"], "N": last["N"], "f1": last["f1"],
            "u_end": round(last["f1"] / max(last["N"], 1), 4),
            "psi_end": round(last["psi"], 4),
            "bound_end": round(min(last_u + last["psi"], 1.0), 4),
            "live_stop": live[1],
            "certified": int(live[1] == "certified"),
            "n_truth": len(truth_keys),
            "recall": round(len(found & truth_keys) / max(len(truth_keys), 1), 4),
            "n_spurious": len(found - truth_keys)})

    # ---- headline: per arm, pooled and extension-only ---------------------
    def headline(rows):
        out = []
        for eps in arms:
            arm = [s for s in rows if s["eps"] == eps]
            cert = [s for s in arm if s["stop_kind"] == "statistical"]
            vio = sum(s["violated"] for s in cert)
            rec = sorted(s["recall_at_stop"] for s in cert)
            out.append({"eps": eps, "promised_recall": round(1 - eps, 2),
                        "papers": len(arm), "certified": len(cert),
                        "violations": vio,
                        "violation_rate_upper95": round(cp_upper(vio, len(cert)), 4),
                        "min_recall": rec[0] if rec else "",
                        "median_recall": rec[len(rec) // 2] if rec else ""})
        return out

    summary = {
        "protocol": P, "status": st, "interim": not st["complete"],
        "runs_analyzed": len(per_run), "ledgers_missing": missing,
        "c1_points": n_points, "c1_below_diagonal": n_below,
        "headline_pooled": headline(stops),
        "headline_extension_only": headline(
            [s for s in stops if s["cohort"] == P["cohort"]]),
        "lost_to_stopping_total": sum(
            s["lost_to_stopping"] for s in short if s["eps"] == P["eps"]),
        "infrastructure_failures": _read_json(
            index_path(P), {}).get("failures", [])}
    out = final_dir()
    _write_csv(out / "stops.csv", stops)
    _write_csv(out / "calibration.csv", cal)
    _write_csv(out / "shortfall.csv", short)
    _write_csv(out / "runs.csv", per_run)
    _write_json(out / "summary.json", summary)
    log(f"Self-tests S1/S2/S3 passed over {len(per_run)} runs"
        + (f" ({len(missing)} ledgers not on this machine)" if missing else "")
        + f". Tables written to {out}")
    return {"summary": summary, "stops": stops, "calibration": cal,
            "shortfall": short, "runs": per_run}


# ============================================================================
# Figures (offline) — white background, validated two-colour palette
# ============================================================================
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def style() -> None:
    import matplotlib.pyplot as plt
    plt.rcdefaults()
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "font.size": 10,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "legend.frameon": False})


def save(fig, stem: str) -> None:
    final_dir().mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(final_dir() / f"{stem}.{ext}", dpi=300,
                    bbox_inches="tight", facecolor="white")


def fig_calibration(A, P):
    """Claimed bound on the unseen share against the share actually unseen,
    along every run. A point below the diagonal would be a bound that was
    too optimistic (it would count against Assumption 1(a))."""
    import matplotlib.pyplot as plt
    by = {}
    for r in A["calibration"]:
        by.setdefault(r["paper"], []).append(
            (r["step"], r["realized_unseen"], r["claimed_unseen"]))
    cert = {r["paper"]: r["certified"] for r in A["runs"]}
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--", zorder=1)
    ax.text(0.80, 0.76, "claimed = actual", color=MUTED, fontsize=8,
            rotation=45, ha="center", va="center")
    ax.axhline(P["eps"], color=MUTED, lw=0.8, ls=":", zorder=1)
    ax.text(0.99, P["eps"] + 0.012, f"stop threshold ε = {P['eps']}",
            color=MUTED, fontsize=8, ha="right")
    alpha = max(0.25, min(0.9, 8 / max(len(by), 1)))
    for name, pts in sorted(by.items()):
        pts.sort()
        ax.plot([p[1] for p in pts], [p[2] for p in pts], color=BLUE,
                lw=1.0, alpha=alpha, zorder=2)
        fired = bool(cert.get(name))
        ax.scatter([pts[-1][1]], [pts[-1][2]], s=20, zorder=4, color=ORANGE,
                   facecolor=ORANGE if fired else "white", linewidth=1.1)
    ax.plot([], [], color=BLUE, lw=1.4,
            label="certified bound $\\hat{U}+\\psi$, one line per paper")
    ax.scatter([], [], s=20, color=ORANGE, label="run end: certified")
    ax.scatter([], [], s=20, color=ORANGE, facecolor="white", linewidth=1.1,
               label="run end: not certified")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("share of true citers actually unseen (1 − recall)")
    ax.set_ylabel("claimed share unseen")
    ax.legend(loc="lower right", fontsize=8.5)
    return fig


def fig_coverage(A, P):
    """Per eps arm: measured recall at every certified stop (dots) against
    the recall the certificate promised (bar). A dot under its bar would be
    a violation."""
    import matplotlib.pyplot as plt
    arms = sorted((float(e) for e in P["arms"]), reverse=True)
    rng = random.Random(7)                       # fixed jitter: reproducible
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    for i, eps in enumerate(arms):
        rec = [s["recall_at_stop"] for s in A["stops"]
               if s["eps"] == eps and s["stop_kind"] == "statistical"]
        ax.plot([i - 0.32, i + 0.32], [1 - eps, 1 - eps], color=BLUE, lw=2.5,
                solid_capstyle="round", zorder=2,
                label="recall promised (1 − ε)" if i == 0 else None)
        ax.scatter([i + rng.uniform(-0.22, 0.22) for _ in rec], rec, s=18,
                   color=ORANGE, alpha=0.75, linewidth=0, zorder=3,
                   label="recall measured at a certified stop" if i == 0 else None)
        vio = sum(1 for x in rec if x < 1 - eps)
        ax.text(i, 1.045, f"{len(rec)} stops\n{vio} violations", ha="center",
                va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels([f"ε = {e:g}" for e in arms], color=INK)
    ax.set_ylim(0, 1.2)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("recall against the withheld oracle")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower right", fontsize=8.5)
    return fig


def fig_anatomy(A, P):
    """Why a run certifies or not: the singleton share (records only one
    index lists) against the radius psi at the end of each run. The stop
    test passes below the line u + psi = eps."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    xs = [r["u_end"] for r in A["runs"]] or [0.5]
    hi = max(max(xs) * 1.1, P["eps"])
    ax.plot([0, P["eps"]], [P["eps"], 0], color=MUTED, lw=1, ls="--", zorder=1)
    # label the line near its top-left end, clear of the points
    ax.text(P["eps"] * 0.16, P["eps"] * 0.86,
            f"$\\hat{{U}}+\\psi$ = ε = {P['eps']}", color=MUTED, fontsize=8,
            ha="left", va="bottom")
    for fired, lab in ((1, "certified"), (0, "not certified")):
        pts = [r for r in A["runs"] if r["certified"] == fired]
        ax.scatter([r["u_end"] for r in pts], [r["psi_end"] for r in pts],
                   s=26, color=ORANGE if not fired else BLUE,
                   facecolor="white" if not fired else BLUE, linewidth=1.2,
                   zorder=3, label=f"{lab} ({len(pts)})")
    ax.set_xlim(0, hi)
    ax.set_ylim(0, max(P["eps"], max((r["psi_end"] for r in A["runs"]),
                                     default=0.5) * 1.1))
    ax.set_xlabel("singleton share at the end of the run ($f_1/N$)")
    ax.set_ylabel("radius ψ at the end of the run")
    ax.legend(loc="upper right", fontsize=8.5)
    return fig


def fig_recall_by_size(A, P):
    """Measured recall of every run against the size of the paper's true
    citing list — the guarantee across the whole size range."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.axhline(1 - P["eps"], color=MUTED, lw=1, ls="--", zorder=1)
    for fired, lab in ((1, "certified"), (0, "not certified")):
        pts = [r for r in A["runs"] if r["certified"] == fired]
        ax.scatter([r["n_truth"] for r in pts], [r["recall"] for r in pts],
                   s=26, color=BLUE if fired else ORANGE,
                   facecolor=BLUE if fired else "white", linewidth=1.2,
                   zorder=3, label=f"{lab} ({len(pts)})")
    ax.set_xscale("log")
    xs = [r["n_truth"] for r in A["runs"]] or [1000]
    # plain numbers on the log axis (1,000 / 3,000 / 10,000 ...)
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    ticks = [t for t in (100, 300, 1000, 3000, 10000, 30000, 100000)
             if min(xs) / 2 <= t <= max(xs) * 2]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{int(v):,}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.text(min(xs), 1 - P["eps"] + 0.015,
            f"promised at ε = {P['eps']}", color=MUTED, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("true citers in the oracle's list (log scale)")
    ax.set_ylabel("recall at the end of the run")
    ax.legend(loc="lower right", fontsize=8.5)
    return fig


def fig_shortfall(A, P):
    """How much of the oracle's list each run never found."""
    import matplotlib.pyplot as plt
    rows = [s for s in A["shortfall"] if s["eps"] == P["eps"]]
    pct = [100 * s["never_discovered"] / max(s["n_truth"], 1) for s in rows]
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    top = max(pct, default=1.0)
    width = max(1, math.ceil(top / 12))
    bins = list(range(0, int(math.ceil(top / width) + 1) * width + 1, width))
    ax.hist(pct, bins=bins, color=BLUE, rwidth=0.92, zorder=2)
    ax.set_xlabel("true citers never found (% of the oracle's list)")
    ax.set_ylabel("papers")
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.grid(axis="x", visible=False)
    lost = A["summary"]["lost_to_stopping_total"]
    ax.set_title(f"{lost:,} citers were found only after a stop"
                 if lost else "no citer was lost by stopping early",
                 fontsize=9, loc="left", color=MUTED)
    return fig
