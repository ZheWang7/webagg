"""Experiment 2-D: the stopping guarantee on a full, diverse cohort, graded
against the OpenCitations BULK DUMP (experiments/exp2d/PREREGISTRATION_EXP2D.md).

Same query, same agent, same stop test and same parameters as Exp 2-C.
Two things differ: the withheld oracle is read from a downloaded dump
instead of the API (webaggs/oc_dump.py), and candidates are taken field by
field so the cohort covers many research areas.

The notebook notebooks/exp2d_bulk_oracle_evaluation.ipynb is a thin shell
over the class Experiment. From a terminal the same thing is

    python scripts/exp2d.py run        # everything, resumable
    python scripts/exp2d.py status     # where it stands

Stages. Each one skips what is already done, so the program can be stopped
at any moment and started again:

  1. candidates()  choose candidate papers by rule (public totals only)
  2. truth()       download + scan the dump, cross-check, freeze the cohort
  3. run()         one agent run per paper, each in its own process
  4. analyze()     offline; locked until the cohort is complete

UNATTENDED BY DESIGN. Anything that can heal by itself (network down,
server busy, daily usage spent) is waited out. Anything only a person can
fix (a key, credit, disk space) sends a message and then also waits, so
that fixing it is enough: nothing has to be restarted.
"""
from __future__ import annotations

import gzip
import hashlib
import importlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent))

import final_exp2c as fin                        # noqa: E402  (shared rules)
from final_exp2c import (StageBlocked, _read_json, _write_csv,  # noqa: E402
                         _write_json, cp_upper)
from webaggs import config, oc_dump              # noqa: E402
from webaggs.canon import canonical_doi, normalize_name  # noqa: E402
from webaggs.files import firmly, remove, swap   # noqa: E402
from webaggs.indexes import Target, make_indexes  # noqa: E402
from webaggs.replay import replay_stop           # noqa: E402
from webaggs.storage import Ledger, fresh_ledger  # noqa: E402
from webaggs.truth import load_truth             # noqa: E402
from webaggs.types import sha16                  # noqa: E402
from webaggs import watch                        # noqa: E402
from webaggs.watch import (Notifier, exit_with_parent, keep_awake,  # noqa: E402
                           single_instance)

PROTOCOL = {
    "cohort": "cite_v3",
    "prior_cohorts": ["cite_v1", "cite_v2"],   # reported beside, never mixed in
    # ---- unchanged from Exp 2-C ------------------------------------------
    "eps": 0.6, "arms": [0.9, 0.8, 0.7, 0.6],
    "tau_max": 1150, "delta_m": 0.05, "cutoff": "2023-12-31",
    "indexes": ["openalex", "europepmc"],
    "reserve": 60, "page_min": 2, "page_max": 100,
    "strata": [[3000, 6000], [6000, 12000], [12000, 24000], [24000, 64000]],
    "year_max": 2021, "elig_margin": 0.10, "min_truth": 200,
    "budget_usd": 25.0,
    # ---- new ---------------------------------------------------------------
    "seed": 20261225,
    # Addendum 1 (2026-12-26): 200 papers, all of them run. It was up to
    # 100, ending at 60 certified stops. 200 runs keep the 95% limit on the
    # failure rate below 5% even if the bound fails in up to 4 of them.
    "cohort_size": 200,             # the frozen list
    "target_certified": None,       # a number = stop at that many certificates
    "screen_per_stratum": 110,      # eligible papers looked up per size band
    "exclude_dois": ["10.1038/s41586-021-03819-2"],   # AlphaFold 2 (pilot)
    "crosscheck_min": 0.95,         # dump and API must agree on the pilot papers
    "max_attempts": 5,              # tries per paper before it is set aside
}


AlreadyRunning = watch.AlreadyRunning           # what the notebook catches


class NeedsUser(RuntimeError):
    """Waiting cannot fix this; the message says what to do."""


def protocol(**overrides) -> dict:
    """The protocol. WEBAGG_EXP2D_OVERRIDES exists for the test suite."""
    p = dict(PROTOCOL)
    env = os.environ.get("WEBAGG_EXP2D_OVERRIDES")
    if env:
        p.update(json.loads(env))
    p.update(overrides)
    return p


# short names for the research fields (OpenAlex's 26-field scheme)
FIELD_SHORT = {
    "Biochemistry, Genetics and Molecular Biology": "Molecular biology",
    "Agricultural and Biological Sciences": "Agriculture & ecology",
    "Immunology and Microbiology": "Immunology",
    "Pharmacology, Toxicology and Pharmaceutics": "Pharmacology",
    "Environmental Science": "Environment",
    "Health Professions": "Health professions",
    "Computer Science": "Computer science",
    "Materials Science": "Materials",
    "Physics and Astronomy": "Physics",
    "Earth and Planetary Sciences": "Earth science",
    "Social Sciences": "Social sciences",
    "Economics, Econometrics and Finance": "Economics",
    "Business, Management and Accounting": "Business",
    "Decision Sciences": "Decision sciences",
    "Arts and Humanities": "Humanities",
    "Chemical Engineering": "Chemical eng.",
}


def short_field(name) -> str:
    return FIELD_SHORT.get(name, name or "Unknown")


def load_works(path: Path) -> list[list[str]]:
    """A frozen truth file: one work per line, its DOI keys tab-separated."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [ln.rstrip("\n").split("\t") for ln in f if ln.strip()]


class Experiment:
    """Everything one machine needs to run the experiment. All network
    collaborators can be replaced, which is how the tests run it offline."""

    def __init__(self, P=None, *, workers: int | None = None,
                 keep_dump: bool | None = None, note: Notifier | None = None,
                 services=None, echo=print, sleep=time.sleep,
                 clock=time.time):
        self.P = P or protocol()
        self.dir = config.DATA_DIR / "experiments" / "exp2d"
        self.runs_dir = self.dir / "runs"
        self.out_dir = self.dir / "final"
        # the dump can live on another drive: WEBAGG_DUMP_DIR in .env
        self.dump_dir = Path(os.environ.get("WEBAGG_DUMP_DIR")
                             or self.dir / "dump")
        self.truth_dir = config.DATA_DIR / "truth" / self.P["cohort"]
        self.sleep, self.clock = sleep, clock    # tests use a fast clock
        self.keep_dump = keep_dump
        self.note = note or Notifier(self.dir / "log.txt", echo=echo)
        self.sv = services or _services()
        self.workers = workers or default_workers()

    # ------------------------------------------------------------------
    # waiting instead of failing
    # ------------------------------------------------------------------
    def patiently(self, what: str, fn, *, give_up_h: float = 72.0):
        """Call fn until it works. Transient trouble is waited out (30 s,
        1 min, ... 30 min). After an hour the user hears about it; after
        `give_up_h` the stage stops, with everything so far saved."""
        t0, pause, told = self.clock(), 30.0, False
        while True:
            try:
                out = fn()
            except oc_dump.DiskFull as e:
                self.note.tell(f"The disk is full ({e}). Free some space; the "
                               "experiment continues by itself.",
                               level="alert", key="disk")
                self.sleep(600)
                continue
            except (StageBlocked, oc_dump.DumpUnavailable) as e:
                waited = (self.clock() - t0) / 3600
                self.note.say(f"{what}: {str(e)[:200]} - trying again in "
                              f"{pause / 60:.0f} min")
                if waited > give_up_h:
                    raise NeedsUser(f"{what} has failed for {waited:.0f} "
                                    f"hours: {e}") from e
                if waited > 1.0:
                    told = True
                    self.note.tell(f"{what} has not worked for "
                                   f"{waited:.0f} h. Still trying. ({e})"[:400],
                                   level="alert", key=f"slow:{what}")
                self.sleep(pause)
                pause = min(pause * 2, 1800.0)
                continue
            self.note.cleared("disk")
            if told:
                self.note.cleared(f"slow:{what}")
                self.note.tell(f"{what} works again.", key=f"ok:{what}")
            return out

    # ==================================================================
    # Stage 1: candidates (public totals only; no oracle, no recall)
    # ==================================================================
    @property
    def cand_path(self) -> Path:
        return self.dir / "candidates.json"

    def candidates(self) -> list[dict]:
        """Rule (prereg §4): pool -> size bands -> inside a band, research
        fields take turns, each field in a fixed random order -> keep the
        papers whose certificate is arithmetically within reach."""
        done = _read_json(self.cand_path, None)
        if done and all(done["protocol"].get(k) == self.P[k] for k in
                        ("cohort_size", "screen_per_stratum")):
            return done["candidates"]
        # a larger cohort is wanted: the same walk goes on where it ended
        # (pool and totals are read from disk, so its beginning is the same)
        P = self.P
        oa, ep = self.sv.selection_indexes()
        pool = self.patiently("Reading the candidate pool from OpenAlex",
                              lambda: self._fetch_pool(oa))
        excluded, names = self._excluded()
        cache = self.dir / "screening.json"
        seen = _read_json(cache, {})
        out, report = [], []
        for si, (lo, hi) in enumerate(P["strata"]):
            band = [c for c in pool if lo <= c["est_at_cutoff"] < hi
                    and c["doi"] not in excluded]
            order = field_rotation(band, f"{P['seed']}:{si}")
            self.note.say(f"size band {si + 1} ({lo:,} to {hi:,} citers): "
                          f"{len(order)} papers in "
                          f"{len({c['field'] for c in order})} fields")
            kept = 0
            for c in order:
                if kept >= P["screen_per_stratum"]:
                    break
                d = seen.get(c["doi"])
                if d is None:
                    d = self.patiently("Asking the two indexes for totals",
                                       lambda c=c: self._screen(c, oa, ep))
                    seen[c["doi"]] = d
                    _write_json(cache, seen)
                report.append({"doi": c["doi"], "stratum": si,
                               "field": c["field"], **d, "title": c["title"]})
                name = normalize_name(c["title"])
                if not d["ok"] or len(name) < 15 or name in names:
                    continue
                names.add(name)
                kept += 1
                out.append({**c, "stratum": si, "name": name,
                            **{k: d[k] for k in ("n_oa", "n_ep", "page_size")}})
            self.note.say(f"  {kept} eligible, {len(report)} papers looked at "
                          "in total")
        if not out:
            raise NeedsUser("No candidate passed the rule.")
        _write_csv(self.dir / "screening_report.csv", report)
        _write_json(self.cand_path, {"protocol": P, "candidates": out,
                                     "excluded": sorted(excluded)})
        return out

    def _excluded(self) -> tuple[set, set]:
        """Papers of earlier cohorts are never selected again."""
        dois = {canonical_doi(d) for d in self.P["exclude_dois"]}
        names: set[str] = set()
        for cohort in self.P["prior_cohorts"]:
            t = _read_json(config.DATA_DIR / "truth" / cohort
                           / "targets.json", {}).get("targets") or {}
            dois |= {canonical_doi(v["doi"]) for v in t.values()}
            names |= set(t)
        return dois, names

    def _fetch_pool(self, oa) -> list[dict]:
        """OpenAlex articles of ANY field with a DOI and a PMID (Europe PMC
        can only walk papers it knows by PMID)."""
        cache = self.dir / "pool.json"
        if cache.exists():
            return _read_json(cache, [])
        P, year = self.P, int(self.P["cutoff"][:4])
        flt = ",".join(["type:article",
                        f"publication_year:<{P['year_max'] + 1}",
                        "has_doi:true", "has_pmid:true",
                        f"cited_by_count:>{P['strata'][0][0] - 1}"])
        out, cursor = {}, "*"
        while cursor:
            status, data = oa._get(oa.BASE, {
                "filter": flt, "per-page": 100, "cursor": cursor,
                "select": "id,doi,display_name,publication_year,"
                          "cited_by_count,counts_by_year,ids,primary_topic",
                **oa._key()})
            if status != 200 or data is None:
                raise StageBlocked(f"OpenAlex answered HTTP {status} (0 = no "
                                   "answer, 429 = daily usage spent)")
            for w in data.get("results") or []:
                doi = canonical_doi(w.get("doi"))
                pmid = str((w.get("ids") or {}).get("pmid") or "")
                pmid = pmid.rstrip("/").rsplit("/", 1)[-1]
                if not doi or not pmid.isdigit():
                    continue
                life = int(w.get("cited_by_count") or 0)
                after = sum(int(y.get("cited_by_count") or 0)
                            for y in w.get("counts_by_year") or []
                            if int(y.get("year") or 0) > year)
                title = re.sub(r"<[^>]+>", "", str(w.get("display_name") or ""))
                topic = w.get("primary_topic") or {}
                out[doi] = {
                    "title": " ".join(title.split()), "doi": doi, "pmid": pmid,
                    "oa_id": str(w.get("id") or "").rsplit("/", 1)[-1],
                    "year": w.get("publication_year"),
                    "field": (topic.get("field") or {}).get("display_name")
                    or "Unknown",
                    "est_at_cutoff": life - after}
            cursor = (data.get("meta") or {}).get("next_cursor") \
                if data.get("results") else None
        if not out:
            raise StageBlocked("OpenAlex returned an empty pool")
        pool = sorted(out.values(), key=lambda c: c["doi"])
        _write_json(cache, pool)
        return pool

    def _screen(self, c, oa, ep) -> dict:
        n_oa = int(fin._index_total(oa, c, c["oa_id"], self.P) or 0)
        n_ep = int(fin._index_total(ep, c, c["pmid"], self.P) or 0)
        ok, why, y = fin.eligibility(n_oa, n_ep, self.P)
        return {"ok": ok, "why": why, "n_oa": n_oa, "n_ep": n_ep,
                "page_size": y}

    # ==================================================================
    # Stage 2: the oracle from the bulk dump -> frozen truth + cohort
    # ==================================================================
    @property
    def targets_path(self) -> Path:
        return self.truth_dir / "targets.json"

    def frozen(self) -> bool:                    # the manifest is written last
        return (self.truth_dir / "manifest.json").exists() \
            and self.targets_path.exists()

    def extension_due(self) -> bool:
        """Frozen for a smaller cohort than the protocol now asks for."""
        size = _read_json(self.targets_path, {}).get("protocol", {}).get(
            "cohort_size")
        return self.frozen() and size is not None \
            and size < self.P["cohort_size"]

    def truth(self) -> dict:
        """Download the dump file by file, scan each one as it arrives,
        build every candidate's citing list, compare the dump with the API
        on the five pilot papers, then freeze the cohort."""
        if self.frozen() and not self.extension_due():
            return _read_json(self.targets_path, {})
        if self.extension_due():
            self.note.say("the cohort grows to "
                          f"{self.P['cohort_size']} papers; everything already "
                          "listed and run stays")
        cands = self.candidates()
        pilots = self._pilot_targets()
        dois = [c["doi"] for c in cands] + [v["doi"] for v in pilots.values()]
        work = self.dir / "oracle"               # small results, kept
        index_zips = self.patiently("Downloading the OMID index",
                                    self._get_omid_index)

        # pass 1: our DOIs -> OMIDs
        key = hashlib.sha256("\n".join(sorted(dois)).encode()).hexdigest()[:16]
        omids = _read_json(work / "omids.json", {})
        if omids.get("key") != key:
            self.note.say("looking up the papers in the OMID index "
                          "(a few minutes)")
            omids = {"key": key,
                     "omids": oc_dump.omids_for_dois(index_zips, dois)}
            _write_json(work / "omids.json", omids)
        omids = omids["omids"]

        # pass 2: the citation rows
        hits = self._scan_dump(sorted({o for v in omids.values() for o in v}),
                               work, key)
        cited = oc_dump.read_hits(hits)

        # pass 3: citing OMIDs -> DOIs
        names = work / f"citing_dois_{key}.tsv.gz"
        if names.exists():
            dois_of = {w[0]: w[1:] for w in load_works(names)}
        else:
            need = {o for rows in cited.values() for o in rows}
            self.note.say(f"naming {len(need):,} citing works "
                          "(a few minutes)")
            dois_of = oc_dump.dois_for_omids(index_zips, need)
            fin._write_keys(names.with_suffix(".tmp"),
                            ("\t".join([o, *d]) for o, d in dois_of.items()))
            swap(names.with_suffix(".tmp"), names)

        def works_for(doi):
            rows: dict[str, str] = {}
            for o in omids.get(doi) or []:       # a paper filed twice: merge
                for citing, created in (cited.get(o) or {}).items():
                    if created or citing not in rows:
                        rows[citing] = created
            return oc_dump.build_truth(rows, dois_of, self.P["cutoff"])

        self._crosscheck(pilots, works_for, work)
        self._freeze(cands, works_for)
        if not self._keep_dump():
            self._delete_dump(index_zips, work)
            self.note.say("the downloaded dump was deleted to save space "
                          "(the frozen truth files stay)")
        return _read_json(self.targets_path, {})

    def _delete_dump(self, index_zips: list[Path], work: Path) -> None:
        """Delete exactly the files this program downloaded, by name. The
        folder may be the user's own and hold other things."""
        ours = index_zips + [self.dump_dir / f["name"] for f in
                              _read_json(work / "dump_files.json", [])]
        for f in ours:
            for g in (f, f.with_name(f.name + ".part")):
                remove(g, missing_ok=True)

    def _pilot_targets(self) -> dict:
        t = _read_json(config.DATA_DIR / "truth" / self.P["prior_cohorts"][0]
                       / "targets.json", {}) if self.P["prior_cohorts"] else {}
        return t.get("targets") or {}

    def _keep_dump(self) -> bool:
        if self.keep_dump is None:               # decide once, remember
            mark = self.dump_dir / "keep.json"
            got = _read_json(mark, None)
            if got is None:
                got = {"keep": free_gb(self.dump_dir) > 90}
                _write_json(mark, got)
            self.keep_dump = bool(got["keep"])
        return self.keep_dump

    def _get_omid_index(self) -> list[Path]:
        """Every file of the index. Figshare first; after an hour without
        luck, the previous release from Zenodo (which one was used is
        written down)."""
        used = self.dump_dir / "omid_index.json"
        got = _read_json(used, None)
        if got and all((self.dump_dir / f).exists() for f in got["files"]):
            return [self.dump_dir / f for f in got["files"]]
        last = None
        for src, hours in ((oc_dump.OMID_INDEX, 1.0),
                           (oc_dump.OMID_INDEX_ZENODO, 6.0)):
            try:
                specs = [src["file"]] if "file" in src else [
                    f for f in self.sv.figshare_files(src["article"],
                                                      src["version"])
                    if f["name"].lower().endswith(".zip")]
                if not specs:
                    raise oc_dump.DumpUnavailable("no zip file in the release")
                self.note.say(f"OMID index: {len(specs)} file(s), "
                              f"{sum(f['size'] for f in specs) / 1e9:.1f} GB "
                              f"from {src['name']}")
                paths = [self._download(f, f"OMID index {f['name']}",
                                        give_up_h=hours) for f in specs]
            except oc_dump.DumpUnavailable as e:
                last = e
                self.note.say(f"{src['name']}: {e}")
                continue
            _write_json(used, {"files": [p.name for p in paths],
                               "source": src["name"], "doi": src["doi"],
                               "md5": [f["md5"] for f in specs]})
            return paths
        raise last

    def _download(self, spec, label, give_up_h=72.0) -> Path:
        meter = Meter(self.note, label, spec["size"])

        def trouble(why, silent_for):
            if silent_for > 3600:
                self.note.tell(f"The download of {label} has been stuck for "
                               f"{silent_for / 3600:.0f} h ({why}). Still "
                               "trying.", level="alert", key="dl")
        path = oc_dump.download(spec, self.dump_dir / spec["name"],
                                client=self.sv.http, sleep=self.sleep,
                                on_progress=meter, on_trouble=trouble,
                                give_up_after=give_up_h * 3600)
        self.note.cleared("dl")
        return path

    def _scan_dump(self, omids, work: Path, key: str) -> list[Path]:
        """Download and scan side by side. Every file's result is saved, so
        a restart continues with the next file."""
        src = oc_dump.CITATIONS
        listing = work / "dump_files.json"
        files = _read_json(listing, None)
        if files is None:
            files = self.patiently("Listing the citation dump on Figshare",
                                   lambda: self.sv.figshare_files(
                                       src["article"], src["version"]))
            files = [f for f in files if f["name"].lower().endswith(".zip")]
            if not files:
                raise NeedsUser("The dump's file format changed (no zip "
                                "files). Send me the file list.")
            _write_json(listing, files)
        done_path = work / f"scanned_{key}.json"
        done = _read_json(done_path, {})
        total = sum(f["size"] for f in files)
        out = {f["name"]: work / f"hits_{key}" / f"{f['name']}.tsv.gz"
               for f in files}
        todo = [f for f in files if f["name"] not in done
                or not out[f["name"]].exists()]
        keep = self._keep_dump()
        n_proc = max(1, min(3, (os.cpu_count() or 2) - 1))
        pool, busy, t0 = None, {}, time.time()
        done_bytes = sum(f["size"] for f in files if f not in todo)
        start_bytes = done_bytes

        def collect(block: bool):
            nonlocal done_bytes
            while busy and (block or any(x.done() for x in busy)):
                ready, _ = wait(list(busy), return_when=FIRST_COMPLETED)
                for x in ready:
                    f = busy.pop(x)
                    try:
                        done[f["name"]] = x.result()
                    except (BrokenProcessPool, OSError, MemoryError):
                        # the helper process died: do this file ourselves
                        done[f["name"]] = oc_dump.scan_zip(
                            str(self.dump_dir / f["name"]), omids,
                            str(out[f["name"]]))
                    _write_json(done_path, done)
                    done_bytes += f["size"]
                    if not keep:
                        remove(self.dump_dir / f["name"], missing_ok=True)
                    rows = sum(d["rows"] for d in done.values())
                    rate = (done_bytes - start_bytes) / max(time.time() - t0, 1)
                    left = (total - done_bytes) / max(rate, 1) / 3600
                    self.note.say(
                        f"citation dump: {len(done)} of {len(files)} files, "
                        f"{rows / 1e6:,.0f} million rows read, about "
                        f"{left:.1f} h left")
                block = False

        try:
            for f in todo:
                self._wait_for_space(f["size"])
                path = self.patiently(
                    "Downloading the citation dump",
                    lambda f=f: self._download(f, f["name"]))
                if n_proc > 1:
                    try:
                        pool = pool or ProcessPoolExecutor(n_proc - 1 or 1)
                        fut = pool.submit(oc_dump.scan_zip, str(path), omids,
                                          str(out[f["name"]]))
                    except BrokenProcessPool:
                        pool, fut = None, _Now(oc_dump.scan_zip, str(path),
                                               omids, str(out[f["name"]]))
                else:
                    fut = _Now(oc_dump.scan_zip, str(path), omids,
                               str(out[f["name"]]))
                busy[fut] = f
                collect(block=len(busy) >= n_proc)
            while busy:
                collect(block=True)
        finally:
            if pool:
                pool.shutdown(wait=False, cancel_futures=True)
        rows = sum(d["rows"] for d in done.values())
        published = self.P.get("rows_published", src["rows_published"])
        _write_json(work / "scan_summary.json", {
            "source": src["name"], "doi": src["doi"], "files": len(files),
            "bytes": total, "rows": rows, "rows_published": published,
            "rows_kept": sum(d["hits"] for d in done.values())})
        self.note.say(f"the dump holds {rows:,} rows ({rows / published:.1%} "
                      "of the published number)")
        # small gaps are known in these releases; the cross-check with the
        # pilot papers is the strict test. A big gap means a new layout.
        if rows < 0.9 * published:
            raise NeedsUser(f"The dump should hold {published:,} rows but "
                            f"{rows:,} were read. The file layout may have "
                            "changed: send me this message.")
        return [out[f["name"]] for f in files]

    def _wait_for_space(self, size: int) -> None:
        while free_gb(self.dump_dir) < size * 1.05 / 1e9 + 2.0:
            self.note.tell(
                f"Only {free_gb(self.dump_dir):.1f} GB free where the dump is "
                f"stored; the next file needs {size / 1e9 + 2:.1f} GB. Free "
                "some space; the experiment continues by itself.",
                level="alert", key="disk")
            self.sleep(600)
        self.note.cleared("disk")

    def _crosscheck(self, pilots, works_for, work: Path) -> None:
        """The dump must reproduce the citing lists the API gave for the
        five pilot papers. This tests the whole reading chain on real data
        before a cent is spent on runs."""
        if not pilots:
            return
        api = load_truth(config.DATA_DIR, self.P["prior_cohorts"][0])
        rows = []
        for name, t in pilots.items():
            works, _rep = works_for(t["doi"])
            keys = {f"doi:{d}" for w in works for d in w}
            old = set(api[name])
            matched = sum(any(f"doi:{d}" in old for d in w) for w in works)
            rows.append({"paper": name[:60], "api": len(old),
                         "dump": len(works),
                         "api_found_in_dump": round(
                             len(old & keys) / max(len(old), 1), 4),
                         "dump_found_in_api": round(
                             matched / max(len(works), 1), 4)})
        _write_csv(work / "crosscheck.csv", rows)
        worst = min(min(r["api_found_in_dump"], r["dump_found_in_api"])
                    for r in rows)
        self.note.say(f"cross-check on {len(rows)} pilot papers: dump and API "
                      f"agree on at least {worst:.1%} of every list")
        if worst < self.P["crosscheck_min"]:
            raise NeedsUser(
                "The dump does not reproduce the citing lists of the pilot "
                f"papers (worst agreement {worst:.1%}). No run was started. "
                f"See {work / 'crosscheck.csv'}.")

    def _freeze(self, cands, works_for) -> None:
        """Size bands take turns until cohort_size papers are listed; a band
        that runs out leaves its places to the others. Truth files are
        hashed. If a smaller cohort is already frozen, its papers keep their
        places, page sizes and answer keys, and new ones are added behind."""
        P, bands, report = self.P, [[] for _ in self.P["strata"]], []
        papers = self.truth_dir / "papers"
        papers.mkdir(parents=True, exist_ok=True)
        for c in cands:
            works, rep = works_for(c["doi"])
            ok = len(works) >= P["min_truth"]
            report.append({"doi": c["doi"], "stratum": c["stratum"],
                           "field": c["field"], "accepted": int(ok),
                           "n_oa": c["n_oa"], "n_ep": c["n_ep"], **rep,
                           "title": c["title"]})
            if ok:
                f = papers / f"{sha16(c['doi'])}.txt.gz"
                fin._write_keys(f, ["\t".join(f"doi:{d}" for d in w)
                                    for w in works])
                bands[c["stratum"]].append({**c, "truth": len(works),
                                            "file": f"papers/{f.name}",
                                            "sha256": fin._sha256(f)})
        order = []
        for j in range(max((len(b) for b in bands), default=0)):
            order += [b[j] for b in bands if j < len(b)]
        order, ext = self._behind_the_old(order)
        order = order[:P["cohort_size"]]
        if not order:
            raise NeedsUser("The oracle lists no candidate.")
        used = {c["file"] for c in order}
        for f in papers.glob("*.txt.gz"):        # only the cohort is published
            if f"papers/{f.name}" not in used:
                remove(f)
        _write_csv(self.truth_dir / "selection_report.csv", report)
        _write_json(self.truth_dir / "manifest.json", {
            "cohort": P["cohort"],
            "papers": {c["name"]: {"file": c["file"], "sha256": c["sha256"],
                                   "n": c["truth"], "doi": c["doi"]}
                       for c in order}})
        # written last: from here on the (larger) cohort exists
        _write_json(self.targets_path, {
            "cutoff": P["cutoff"], "protocol": P, "extensions": ext,
            "oracle": "OpenCitations bulk dump",
            "oracle_source": _read_json(self.dir / "oracle"
                                        / "scan_summary.json", {}),
            "omid_index": _read_json(self.dump_dir / "omid_index.json", {}),
            "order": [c["name"] for c in order],
            "targets": {c["name"]: {k: c[k] for k in ("title", "doi", "pmid")}
                        for c in order},
            "meta": {c["name"]: {k: c[k] for k in (
                "stratum", "field", "page_size", "n_oa", "n_ep", "truth",
                "oa_id", "year", "est_at_cutoff")} for c in order}})
        fields = {c["field"] for c in order}
        self.note.tell(f"Cohort frozen: {len(order)} papers from "
                       f"{len(fields)} research fields, "
                       f"{sum(c['truth'] for c in order):,} citing works in "
                       "the answer key. The agent runs start now.",
                       level="good")

    def _behind_the_old(self, order: list[dict]) -> tuple[list[dict], list]:
        """-> (old cohort first and unchanged + new papers, the record of
        extensions). The record says whether any result had been seen."""
        old = _read_json(self.targets_path, {}) if self.frozen() else {}
        if not old:
            return order, []
        man = _read_json(self.truth_dir / "manifest.json", {})["papers"]
        keep = [{**old["targets"][k], **old["meta"][k], "name": k,
                 "file": man[k]["file"], "sha256": man[k]["sha256"]}
                for k in old["order"]]
        for c in keep:                           # byte for byte the old key
            if fin._sha256(self.truth_dir / c["file"]) != c["sha256"]:
                raise NeedsUser(f"The answer key of {c['title'][:60]} differs "
                                "from the frozen one. Nothing was changed in "
                                "the cohort.")
        shown = _read_json(self.out_dir / "summary.json", None)
        ix = self._index()
        rec = {"at": time.strftime("%Y-%m-%d %H:%M:%S"),
               "from_papers": len(keep), "to_at_most": self.P["cohort_size"],
               "runs_finished": sum(k in ix["runs"] for k in old["order"]),
               "results_seen": shown is not None}
        if shown is not None:                    # keep what was shown
            shutil.copytree(self.out_dir, self.dir
                            / f"final_first_{len(keep)}", dirs_exist_ok=True)
        have = {c["doi"] for c in keep}
        return keep + [c for c in order if c["doi"] not in have], \
            old.get("extensions", []) + [rec]

    def paper_truth(self, name: str) -> list[list[str]]:
        """One paper's answer key, refused if it changed after freezing."""
        man = _read_json(self.truth_dir / "manifest.json", {})["papers"][name]
        path = self.truth_dir / man["file"]
        if fin._sha256(path) != man["sha256"]:
            raise RuntimeError(f"{path} changed after it was frozen.")
        return load_works(path)

    # ==================================================================
    # Stage 3: agent runs
    # ==================================================================
    @property
    def index_path(self) -> Path:
        return self.dir / "runs_index.json"

    def _index(self) -> dict:
        return _read_json(self.index_path, {"runs": {}, "failures": [],
                                            "attempts": {}, "set_aside": {}})

    def status(self) -> dict:
        """Where the experiment stands. Opens no truth and shows no recall."""
        order = _read_json(self.targets_path, {}).get("order", [])
        ix = self._index()
        done = [k for k in order if k in ix["runs"]]
        cert = sum(ix["runs"][k]["certificate"] == "statistical" for k in done)
        aside = [k for k in order if k in ix["set_aside"] and k not in done]
        return {"frozen": self.frozen(), "listed": len(order),
                "run": len(done), "certified": cert,
                "target": self.P["target_certified"],
                "set_aside": len(aside), "failures": len(ix["failures"]),
                "complete": bool(order) and not self.extension_due() and (
                    self._enough(cert)
                    or len(done) + len(aside) == len(order))}

    def _enough(self, certified: int) -> bool:
        n = self.P["target_certified"]
        return n is not None and certified >= n

    def run_id(self, name: str, targets=None) -> str:
        t = targets or _read_json(self.targets_path, {})
        return (f"exp2d_{self.P['cohort']}_"
                f"{sha16(t['targets'][name]['doi'])[:12]}")

    def run(self, max_new_runs: int | None = None) -> dict:
        """Run the frozen list in order, several papers side by side, until
        the list ends (or a certified target, if one is set, is met). Every run that was
        started is finished and counted, whatever its outcome."""
        if not self.frozen():
            raise StageBlocked("The cohort is not frozen yet.")
        for k in _read_json(self.targets_path, {})["order"]:
            self.paper_truth(k)                  # every hash, before spending
        t = _read_json(self.targets_path, {})
        active: dict[str, object] = {}
        retry_at: dict[str, float] = {}
        hold_until, bad_streak, started = 0.0, 0, 0
        t0, run0 = time.time(), self.status()["run"]
        digest_at = self.clock() + 24 * 3600
        try:
            while True:
                # ---- finished runs ---------------------------------------
                for k in [k for k, h in active.items() if h.poll() is not None]:
                    active.pop(k)
                    res = self._reap(k, t)
                    if res["status"] == "done":
                        bad_streak = 0
                        self._report(k, res, t, t0, run0)
                    elif res["kind"] == "usage":
                        hold_until = self.clock() + 600 \
                            if self.sv.usage_left() is not None \
                            else next_usage_reset(self.clock())
                        self.note.tell("OpenAlex's daily usage is spent. The "
                                       "experiment waits for the reset at "
                                       "midnight UTC and goes on by itself.",
                                       key="usage")
                    else:
                        bad_streak += 1
                        retry_at[k] = self._failed(k, res)
                for k, h in active.items():
                    self._check_pulse(k, h)

                # ---- done? -------------------------------------------------
                st, ix = self.status(), self._index()
                todo = [k for k in t["order"] if k not in ix["runs"]
                        and k not in ix["set_aside"] and k not in active]
                stop = self._enough(st["certified"]) or not todo \
                    or (max_new_runs is not None and started >= max_new_runs)
                if stop and not active:
                    break
                if self.clock() > digest_at:
                    digest_at += 24 * 3600
                    self._digest(st, t0, run0)

                # ---- start the next one ------------------------------------
                now = self.clock()
                if stop or len(active) >= self.workers or now < hold_until:
                    self.sleep(5 if active else min(
                        60, max(1, hold_until - now)))
                    continue
                ready = [k for k in todo if retry_at.get(k, 0) <= now]
                if not ready:
                    self.sleep(5)
                    continue
                if bad_streak >= 3:
                    self.note.tell("Three runs in a row failed. Something "
                                   "general is wrong; trying again in an hour. "
                                   f"Details are in {self.dir / 'log.txt'}.",
                                   level="alert", key="streak")
                    hold_until, bad_streak = now + 3600, 0
                    continue
                k = ready[0]
                verdict, why = self.sv.ready_for_run(
                    self._usage_needed(t["meta"][k]) * (1 + len(active)))
                if verdict == "usage":
                    if not active:           # look again in ten minutes:
                        hold_until = now + 600   # credit may be added
                        self.note.tell("OpenAlex's daily usage is spent "
                                       f"({why}). The experiment waits for the "
                                       "reset at midnight UTC and goes on by "
                                       "itself.", key="usage")
                    self.sleep(30)
                    continue
                if verdict != "ok":
                    self.note.tell(f"{why} Runs are paused and continue by "
                                   "themselves once this is fixed.",
                                   level="alert", key=f"svc:{verdict}")
                    hold_until = now + 900       # look again in 15 minutes
                    continue
                active[k] = self.sv.launch(self, k)
                started += 1
                pos = t["order"].index(k) + 1
                self.note.say(f"started {pos}/{len(t['order'])}: "
                              f"{t['targets'][k]['title'][:60]}")
        finally:
            for h in active.values():            # interrupted: stop the workers
                h.kill()
        st = self.status()
        if st["complete"]:
            self.note.tell(f"All runs are finished: {st['run']} papers, "
                           f"{st['certified']} certified stops. The figures "
                           "are being drawn.", level="good")
        return st

    def _usage_needed(self, m) -> float:
        return math.ceil(m["n_oa"] / m["page_size"]) \
            * fin.OPENALEX_LIST_COST * 1.2 + 0.002

    def _result_path(self, name, t=None) -> Path:
        return self.dir / "live" / f"{self.run_id(name, t)}.json"

    def _reap(self, name, t) -> dict:
        """A worker ended: read its result file, or note a crash."""
        res = _read_json(self._result_path(name, t), {})
        if res.get("status") not in ("done", "failed"):
            res = {"status": "failed", "kind": "crash",
                   "why": "the run ended without a result; last output: "
                          + _tail(self._worker_log(name, t))}
        ix = self._index()
        if res["status"] == "done":
            ix["runs"][name] = {k: res[k] for k in (
                "run_id", "stop_reason", "certificate", "n_records",
                "page_size", "minutes", "search_errors", "llm_errors")}
            _write_json(self.index_path, ix)
        remove(self._result_path(name, t), missing_ok=True)
        return res

    def _worker_log(self, name, t=None) -> Path:
        return self.dir / "live" / f"{self.run_id(name, t)}.log"

    def _failed(self, name, res) -> float:
        """An infrastructure failure is not a result: the paper starts again
        from a clean ledger, up to max_attempts times. -> when to retry."""
        ix = self._index()
        n = ix["attempts"][name] = ix["attempts"].get(name, 0) + 1
        ix["failures"].append({"paper": name, "kind": res["kind"],
                               "why": str(res["why"])[:300], "attempt": n,
                               "at": time.strftime("%Y-%m-%d %H:%M:%S")})
        self.note.say(f"run failed ({res['kind']}, attempt {n}): {name[:50]} "
                      f"- {str(res['why'])[:160]}")
        if n >= self.P["max_attempts"]:
            ix["set_aside"][name] = str(res["why"])[:300]
            self.note.tell(f"One paper was set aside after {n} failed "
                           "attempts; the others go on. The reason is in "
                           "runs_index.json.", level="alert",
                           key=f"aside:{name}")
        _write_json(self.index_path, ix)
        return self.clock() + 300 * 3 ** (n - 1)

    def _check_pulse(self, name, handle) -> None:
        """A worker reports every few pages. One that says it is blocked
        needs the user; one that says nothing for 90 minutes is stuck."""
        live = _read_json_quiet(self._result_path(name))
        if live.get("state") == "blocked":
            self.note.tell(f"{live.get('why')} The run is paused, not lost, "
                           "and continues once this is fixed.",
                           level="alert", key=f"blocked:{live.get('why')}")
        elif live.get("at") and time.time() - live["at"] > 90 * 60:
            self.note.say(f"no sign of life for 90 min, restarting: "
                          f"{name[:50]}")
            handle.kill()

    def _report(self, name, res, t, t0, run0) -> None:
        st = self.status()
        word = {"statistical": "certified", "abandoned": "not certified"}.get(
            res["certificate"], res["certificate"])
        self.note.say(
            f"finished ({word}, {res['n_records']:,} citing works, "
            f"{res['minutes']:.0f} min): {t['targets'][name]['title'][:50]}  |  "
            f"{st['run']} of {st['listed']} papers run, {st['certified']} "
            f"certified{self._eta(st, t0, run0)}")

    def _eta(self, st, t0, run0) -> str:
        n = st["run"] - run0
        if n < 3:
            return ""
        per = (time.time() - t0) / n
        need = st["listed"] - st["run"] - st["set_aside"]
        if st["target"] is not None and st["certified"]:
            need = min(need, (st["target"] - st["certified"]) * st["run"]
                       / st["certified"])
        h = max(need, 0) * per / 3600
        return f", about {h / 24:.1f} days left" if h > 36 \
            else f", about {h:.0f} h left"

    def _digest(self, st, t0, run0) -> None:
        self.note.tell(f"Still running: {st['run']} of {st['listed']} "
                       f"papers done, {st['certified']} "
                       f"certified{self._eta(st, t0, run0)}.",
                       key=f"digest:{time.time():.0f}")

    # ---- one run (in its own process) ----------------------------------
    def run_one(self, name: str) -> dict:
        """The body of a worker: one paper, the unchanged agent."""
        from webaggs.pipeline import (IndexAccessRefused, RunAborted,
                                      end_to_end)
        P, t = self.P, _read_json(self.targets_path, {})
        tgt, m = Target(**t["targets"][name]), t["meta"][name]
        rid, y = self.run_id(name, t), int(m["page_size"])
        pulse = Pulse(self._result_path(name, t))
        search, gate, llm, fetch, indexes = self.sv.run_collaborators(m, pulse)
        for ix in indexes:
            pulse.attach(ix)
        ledger = fresh_ledger(self.runs_dir, rid)
        t0 = time.time()
        try:
            ans = end_to_end(
                tgt.title, rid, ledger, search=search, gate=gate, llm=llm,
                fetch=fetch, eps_g=P["eps"], delta_m=P["delta_m"],
                budget_usd=P["budget_usd"], max_steps=P["tau_max"],
                target=tgt, indexes=indexes, cutoff=t["cutoff"],
                page_size=y, y_cap=y, abort_on_index_failure=True)
            res = {"status": "done", "run_id": rid,
                   "stop_reason": ans.stop_reason,
                   "certificate": ans.certificate,
                   "n_records": ans.n_records, "page_size": y,
                   "minutes": round((time.time() - t0) / 60, 1),
                   "search_errors": pulse.count["search"],
                   "llm_errors": pulse.count["llm"]}
        except IndexAccessRefused as e:
            res = {"status": "failed", "why": str(e),
                   "kind": "usage" if "openalex" in str(e) else "index"}
        except RunAborted as e:
            res = {"status": "failed", "kind": "index", "why": str(e)}
        except Exception as e:                   # anything else: say what
            res = {"status": "failed", "kind": "error",
                   "why": f"{type(e).__name__}: {_no_keys(str(e))}"}
        finally:
            ledger.close()
        _write_json(self._result_path(name, t), res)
        return res

    # ==================================================================
    # Stage 4: offline analysis
    # ==================================================================
    def analyze(self, allow_interim: bool = False) -> dict | None:
        """Grade every run against the answer key. Locked until the cohort
        is complete, so nobody can stop when the numbers look good."""
        st = self.status()
        if not st["complete"] and not allow_interim:
            self.note.say(f"RESULTS LOCKED until the cohort is complete: "
                          f"{st['run']} of {st['listed']} papers run, "
                          f"{st['certified']} certified.")
            return None
        P, ix = self.P, self._index()
        t = _read_json(self.targets_path, {})
        runs, steps, missing = [], [], []
        for k in t.get("order", []):
            if k not in ix["runs"]:
                continue
            path = self.runs_dir / f"{ix['runs'][k]['run_id']}.sqlite"
            if not path.exists():
                missing.append(k)
                continue
            r, s = grade_run(path, ix["runs"][k]["run_id"],
                             self.paper_truth(k), P)
            r.update(cohort=P["cohort"], title=t["targets"][k]["title"],
                     doi=t["targets"][k]["doi"],
                     **{c: t["meta"][k][c] for c in (
                         "field", "stratum", "year", "page_size")})
            r["run"] = len(runs)
            runs.append(r)
            steps += [{"run": r["run"], **x} for x in s]
        prior = self._prior_runs()
        summary = {
            "protocol": P, "status": st, "interim": not st["complete"],
            "simulated": bool(os.environ.get("WEBAGG_EXP2D_FAKES")),
            "extensions": t.get("extensions", []),
            "ledgers_missing": missing, "set_aside": ix["set_aside"],
            "infrastructure_failures": len(ix["failures"]),
            "theorem": theorem_table(runs),
            "stops": [stop_table(runs, e) for e in P["arms"]],
            "all_cohorts": {"runs": len(runs) + len(prior),
                            "theorem": theorem_table(runs + prior),
                            "stops": stop_table(runs + prior, P["eps"])},
            "steps_checked": len(steps),
            "steps_below": sum(r["steps_crossed"] for r in runs)}
        flat = [{k: v for k, v in r.items() if k != "stops"} for r in
                runs + prior]
        _write_csv(self.out_dir / "runs.csv", flat)
        _write_csv(self.out_dir / "steps.csv", steps)
        _write_csv(self.out_dir / "stops.csv", [
            {"cohort": r["cohort"], "doi": r["doi"], **s}
            for r in runs + prior for s in r["stops"]])
        _write_json(self.out_dir / "summary.json", summary)
        self.note.say(f"self-tests passed on {len(runs)} runs; tables are in "
                      f"{self.out_dir}")
        return {"P": P, "summary": summary, "runs": runs, "steps": steps,
                "prior": prior}

    def _prior_runs(self) -> list[dict]:
        """Finished runs of earlier cohorts whose ledgers are on this
        machine, graded the same way. Nothing already run is left out."""
        out, base = [], config.DATA_DIR / "experiments" / "exp2c"
        for cohort in self.P["prior_cohorts"]:
            t = _read_json(config.DATA_DIR / "truth" / cohort
                           / "targets.json", {}).get("targets") or {}
            if cohort == self.P["prior_cohorts"][0]:
                found = _read_json(base / "runs_index.json", {})
            else:
                found = _read_json(base / f"runs_index_{cohort}.json",
                                   {}).get("runs", {})
            table = None
            for k, v in sorted(found.items()):
                rid = str(v.get("run_id", ""))
                path = base / "runs" / f"{rid}.sqlite"
                if not v.get("done") or k not in t or not path.exists() \
                        or not rid.startswith(f"exp2c_{cohort}_"):
                    continue
                if (config.DATA_DIR / "truth" / cohort / "truth.csv").exists():
                    table = table or load_truth(config.DATA_DIR, cohort)
                    works = [[x] for x in table[k]]
                else:
                    works = [[x] for x in fin.load_paper_truth(
                        {"cohort": cohort}, k)]
                r, _s = grade_run(path, rid, works, self.P)
                r.update(cohort=cohort, title=t[k]["title"], doi=t[k]["doi"],
                         field="", stratum="", year="",
                         page_size=v.get("page_size", ""), run="")
                out.append(r)
        return out

    # ==================================================================
    def everything(self, max_new_runs=None) -> dict:
        """Stages 1 to 3 in one call: what Run All executes."""
        with single_instance(self.dir / "experiment.lock"), keep_awake():
            try:
                self.candidates()
                self.truth()
                return self.run(max_new_runs)
            except NeedsUser as e:
                self.note.tell(f"The experiment stopped and needs you: {e}",
                               level="alert")
                raise
            except KeyboardInterrupt:
                self.note.say("stopped by you. Everything finished is saved; "
                              "run again to continue.")
                raise
            except PermissionError as e:         # waited minutes for it
                name = Path(e.filename2 or e.filename or "?").name
                self.note.tell(f"The file {name} has been locked by another "
                               "program for minutes. Close whatever shows it "
                               "(Excel, a PDF viewer), then press Run All "
                               "again. Everything finished is saved.",
                               level="alert")
                raise
            except Exception as e:
                self.note.tell("The experiment stopped on an unexpected error "
                               f"({type(e).__name__}: {_no_keys(str(e))[:200]}"
                               "). Everything finished is saved.",
                               level="alert")
                raise


# ============================================================================
# Pure functions
# ============================================================================
def field_rotation(cands: list[dict], seed: str) -> list[dict]:
    """Research fields take turns (one paper each), so no field dominates.
    Inside a field the order is a fixed random shuffle, and so is the order
    of the fields. Nothing here looks at an outcome."""
    rng, by = random.Random(seed), {}
    for c in sorted(cands, key=lambda c: c["doi"]):
        by.setdefault(c["field"], []).append(c)
    fields = sorted(by)
    rng.shuffle(fields)
    for f in fields:
        rng.shuffle(by[f])
    return [by[f][j] for j in range(max(map(len, by.values()), default=0))
            for f in fields if j < len(by[f])]


def grade_run(path: Path, rid: str, works: list[list[str]], P
              ) -> tuple[dict, list[dict]]:
    """One ledger against one answer key.

    At every step t the ledger holds the bound the agent claimed,
    B_t = min(U_hat_t + psi_t, 1). The answer key gives the share of true
    citing works not yet found, U_t. Theorem 1 says that, with probability
    at least 1 - delta_M, U_t <= B_t at EVERY step of the run."""
    work_of = {k: i for i, w in enumerate(works) for k in w}
    led = Ledger(path)
    ms, live = led.measurements(rid, metric="U_hat"), led.stop(rid)
    cov = [(s, rk.split("|", 1)[1]) for s, rk in led.coverage(rid)]
    led.close()
    if not ms or live is None:
        raise RuntimeError(f"{rid}: the ledger holds no finished run.")
    n = len(works)
    found_at: dict[int, int] = {}                # work -> step it was found
    extra: set[str] = set()                      # found, not in the key
    for s, k in cov:
        i = work_of.get(k)
        if i is None:
            extra.add(k)
        else:
            found_at.setdefault(i, s)
    # self-test S3: a run that joins nothing is a key mismatch, not a result
    assert not cov or found_at, f"S3 failed: {rid} joins no true citing work"
    new_at: dict[int, int] = {}
    for s in found_at.values():
        new_at[s] = new_at.get(s, 0) + 1
    steps, seen, used, crossed = [], 0, 0.0, 0
    for step, _g, _m, u, x in ms:
        seen += new_at.get(step, 0)
        unseen, claimed = 1 - seen / n, min(u + x["psi"], 1.0)
        crossed += claimed < unseen
        if claimed < 1:                          # 1 is no claim at all
            used = max(used, unseen / claimed)
        steps.append({"step": step, "claimed": round(claimed, 5),
                      "unseen": round(unseen, 5)})

    def recall_at(step):
        return sum(s <= step for s in found_at.values()) / n

    stops, prev = [], None
    for eps in sorted(P["arms"]):                # strictest first
        rr = replay_stop(ms, eps)
        fired = rr.stop_step is not None
        # self-test S2: a looser epsilon can only stop earlier
        assert prev is None or (fired and rr.stop_step <= prev), \
            f"S2 failed: {rid}"
        prev = rr.stop_step if fired else prev
        rec = recall_at(rr.stop_step if fired else ms[-1][0])
        stops.append({"eps": eps, "certified": int(fired),
                      "stop_step": rr.stop_step if fired else "",
                      "recall": round(rec, 5),
                      "violated": int(fired and 1 - rec > eps)})
    # self-test S1: the replay reproduces the stop the agent made live
    if live[1] == "certified":
        eps_live = float((live[2] or {}).get("eps_g", P["eps"]))
        assert replay_stop(ms, eps_live).stop_step == live[0], \
            f"S1 failed: {rid}"
    last = ms[-1][4]
    return {"certified": int(live[1] == "certified"), "live_stop": live[1],
            "occasions": last["T"], "n_truth": n, "n_found": len(found_at),
            "n_extra": len(extra), "recall": round(len(found_at) / n, 5),
            "bound_end": steps[-1]["claimed"],
            "psi_end": round(last["psi"], 5),
            "singletons_end": round(last["f1"] / max(last["N"], 1), 5),
            "steps_crossed": crossed, "crossed": int(crossed > 0),
            "allowance_used": round(used, 5), "stops": stops}, steps


def theorem_table(runs) -> dict:
    """Theorem 1 is one yes/no trial per run: was the bound EVER below the
    truth? Every finished run counts, certified or not."""
    n, x = len(runs), sum(r["crossed"] for r in runs)
    return {"runs": n, "runs_crossed": x,
            "rate_upper95": round(cp_upper(x, n), 4) if n else None,
            "max_allowance_used": max((r["allowance_used"] for r in runs),
                                      default=None)}


def stop_table(runs, eps: float) -> dict:
    """The stopping rule (Def. 6) at one epsilon."""
    s = [x for r in runs for x in r["stops"] if x["eps"] == eps]
    c = [x for x in s if x["certified"]]
    rec = sorted(x["recall"] for x in c)
    v = sum(x["violated"] for x in c)
    return {"eps": eps, "promised_recall": round(1 - eps, 2),
            "runs": len(s), "certified": len(c), "violations": v,
            "rate_upper95": round(cp_upper(v, len(c)), 4) if c else None,
            "min_recall": rec[0] if rec else None,
            "median_recall": rec[len(rec) // 2] if rec else None}


def free_gb(path: Path) -> float:
    p = Path(path)
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free / 1e9


def ram_gb() -> float:
    """Installed memory, without a third-party package."""
    try:
        if sys.platform == "win32":
            import ctypes

            class S(ctypes.Structure):
                _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] \
                    + [(f"q{i}", ctypes.c_ulonglong) for i in range(7)]
            s = S()
            s.n = ctypes.sizeof(S)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
            return s.q0 / 1e9
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (AttributeError, OSError, ValueError):
        return 8.0


def default_workers() -> int:
    """Papers run side by side. Runs mostly wait for the network; memory
    (about 2 GB per large paper) is the limit."""
    return max(1, min(3, (os.cpu_count() or 2) - 1, int(ram_gb() // 4)))


def next_usage_reset(now: float | None = None) -> float:
    """Ten minutes after the next midnight UTC."""
    now = time.time() if now is None else now
    return (now // 86400 + 1) * 86400 + 600


def _read_json_quiet(path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):                # being replaced right now
        return {}


def _tail(path: Path, n: int = 300) -> str:
    try:
        return _no_keys(path.read_text(encoding="utf-8",
                                       errors="replace")[-n:].strip())
    except OSError:
        return "(none)"


def _no_keys(text: str) -> str:
    """Error texts can quote a request; never let one carry a key."""
    for name in ("OPENAI_API_KEY", "SERPER_API_KEY", "OPENALEX_API_KEY",
                 "S2_API_KEY", "FIGSHARE_TOKEN", "NTFY_TOPIC",
                 "OPENCITATIONS_ACCESS_TOKEN"):
        v = os.environ.get(name)
        if v and len(v) > 5:
            text = text.replace(v, "***")
    return re.sub(r"(api_key=)[^&\s'\"]+", r"\1***", text)


class _Now:
    """A Future that is already done (no helper process available)."""

    def __new__(cls, fn, *a):
        from concurrent.futures import Future
        fut = Future()
        try:
            fut.set_result(fn(*a))
        except Exception as e:
            fut.set_exception(e)
        return fut


class Meter:
    """Download progress, said every ten minutes."""

    def __init__(self, note, label, size):
        self.note, self.label, self.size = note, label, size
        self.t0 = self.said = time.time()
        self.first = None

    def __call__(self, have, _size):
        self.first = have if self.first is None else self.first
        now = time.time()
        if now - self.said > 600:
            self.said = now
            rate = (have - self.first) / (now - self.t0)
            self.note.say(f"{self.label}: {have / 1e9:.1f} of "
                          f"{self.size / 1e9:.1f} GB, {rate / 1e6:.1f} MB/s")


class Pulse:
    """A worker's sign of life, written next to its result."""

    def __init__(self, path: Path):
        self.path, self.last, self.pages = Path(path), 0.0, 0
        self.count = {"search": 0, "llm": 0}
        self.beat("running", force=True)

    def beat(self, state="running", why="", force=False):
        now = time.time()
        if force or now - self.last > 15:
            self.last = now
            try:
                _write_json(self.path, {"state": state, "why": why, "at": now,
                                        "pages": self.pages,
                                        "pid": os.getpid()}, seconds=0.0)
            except OSError:                      # being read right now
                pass                             # (Windows): next time

    def attach(self, ix) -> None:
        inner = ix.fetch_page

        def fetch_page(*a, **k):
            out = inner(*a, **k)
            self.pages += 1
            self.beat()
            return out
        ix.fetch_page = fetch_page


# ============================================================================
# The real outside world
# ============================================================================
class Services:
    """Every network collaborator in one place. Tests pass another object
    with the same methods."""
    import requests as http

    def figshare_files(self, article, version):
        return oc_dump.figshare_files(article, version, client=self.http)

    def selection_indexes(self):
        return make_indexes(self.INDEXES, retries=6, cooldown=10.0)

    INDEXES = tuple(PROTOCOL["indexes"])

    # ---- before each run -------------------------------------------------
    def usage_left(self) -> float | None:
        return fin.openalex_budget()

    def ready_for_run(self, usage_needed: float) -> tuple[str, str]:
        """-> ('ok' | 'usage' | service name, reason)."""
        left = self.usage_left()
        if left is not None and left < usage_needed:
            return "usage", f"${left:.3f} left, ${usage_needed:.3f} needed"
        for name, probe in (("openai", self.check_llm),
                            ("serper", self.check_search)):
            why = probe()
            if why:
                return name, why
        return "ok", ""

    def check_llm(self) -> str | None:
        """None = works. Otherwise a sentence for the user."""
        from webaggs import llm
        try:
            llm._post("Reply in JSON.", 'Reply with the JSON {"ok": true}')
            return None
        except Exception as e:
            return explain_llm(e) or None

    def check_search(self) -> str | None:
        try:
            r = self.http.get("https://google.serper.dev/account", timeout=20,
                              headers={"X-API-KEY": os.environ.get(
                                  config.SERPER_API_KEY_ENV, "")})
            if r.status_code in (401, 403):
                return "Serper refuses the key: check SERPER_API_KEY in .env."
            left = r.json().get("balance")
            if left is not None and int(left) < 50:
                return (f"Serper has {left} search credits left. Add credits "
                        "at serper.dev.")
        except Exception:
            pass                                 # the probe itself failed
        return None

    # ---- a run's collaborators -------------------------------------------
    def run_collaborators(self, meta, pulse):
        from webaggs.conformal import ConformalGate
        from webaggs.fetch import fetch_url
        from webaggs.llm import call_llm
        from webaggs.search import SerperBackend
        if not config.live_enabled():
            raise RuntimeError("RUN_LIVE != 1: refusing to spend money")
        return (PatientSearch(SerperBackend(), pulse), ConformalGate.load(),
                PatientLLM(call_llm, pulse), fetch_url,
                make_indexes(self.INDEXES, retries=9, cooldown=20.0))

    def launch(self, exp: Experiment, name: str):
        return Worker(exp, name)


def explain_llm(e: Exception) -> str:
    """OpenAI errors only a person can fix -> a sentence; '' = transient."""
    r = getattr(e, "response", None)
    code, body = getattr(r, "status_code", None), str(getattr(r, "text", ""))
    if "insufficient_quota" in body or "billing" in body:
        return "OpenAI reports no credit left. Add credit at " \
               "platform.openai.com."
    if code in (401, 403) or "not set" in str(e):
        return "OpenAI refuses the key: check OPENAI_API_KEY in .env."
    if code == 404 or "deprecated" in body:
        return f"OpenAI no longer offers the model {config.LLM_MODEL}. " \
               "Tell me and I will pick the successor."
    return ""


class PatientLLM:
    """call_llm that survives an outage. The prompts are the agent's own,
    with one exception: the follow-up prompt lists every citing DOI found so
    far, which no longer fits a model's input for the largest papers, so
    that list is shortened to a sample (the prompt asks for a sample)."""
    MAX_CHARS = 60_000

    def __init__(self, inner, pulse, sleep=time.sleep):
        self.inner, self.pulse, self.sleep = inner, pulse, sleep

    def __call__(self, system, user, *, ledger=None, run_id="", purpose=""):
        if purpose == "followups" and len(user) > self.MAX_CHARS:
            head, sep, tail = user.rpartition("\nPending queries:")
            user = head[:self.MAX_CHARS] + " ...]" + sep + tail
        tries, pause = 0, 20.0
        while True:
            try:
                return self.inner(system, user, ledger=ledger, run_id=run_id,
                                  purpose=purpose)
            except Exception as e:
                why = explain_llm(e)
                if why:                          # wait for the user
                    self.pulse.beat("blocked", why, force=True)
                    self.sleep(600)
                    continue
                tries += 1
                code = getattr(getattr(e, "response", None), "status_code", 0)
                hopeless = 400 <= (code or 0) < 500 and code != 429
                if tries >= (3 if hopeless else 12):
                    if purpose == "seed":
                        raise                    # no run without seeds
                    # one unread web page or one missing follow-up only
                    # loses extra evidence: the bound stays conservative
                    self.pulse.count["llm"] += 1
                    return {}
                self.pulse.beat("running", force=True)
                self.sleep(pause)
                pause = min(pause * 1.8, 600.0)


class PatientSearch:
    """Web search that survives an outage. A query the service rejects for
    good counts as a search that found nothing."""

    def __init__(self, inner, pulse, sleep=time.sleep):
        self.inner, self.pulse, self.sleep = inner, pulse, sleep

    def search(self, query, k=10):
        tries, pause = 0, 20.0
        while True:
            try:
                return self.inner.search(query, k=k)
            except Exception as e:
                r = getattr(e, "response", None)
                code = getattr(r, "status_code", 0) or 0
                body = str(getattr(r, "text", "")).lower()
                if code in (401, 402, 403) or "credit" in body:
                    self.pulse.beat("blocked", "Serper has no search credits "
                                    "left or refuses the key. Check "
                                    "serper.dev.", force=True)
                    self.sleep(600)
                    continue
                tries += 1
                if tries >= (3 if 400 <= code < 500 and code != 429 else 12):
                    self.pulse.count["search"] += 1
                    return []
                self.pulse.beat("running", force=True)
                self.sleep(pause)
                pause = min(pause * 1.8, 600.0)


class Worker:
    """One paper in one operating-system process: a crash or a hang there
    cannot take the experiment down."""

    def __init__(self, exp: Experiment, name: str):
        log = exp._worker_log(name)
        log.parent.mkdir(parents=True, exist_ok=True)
        remove(exp._result_path(name), missing_ok=True)
        self.log = firmly(open, log, "w", encoding="utf-8")
        flags = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
        self.p = subprocess.Popen(
            [sys.executable, "-u", str(HERE), "worker", name],
            stdin=subprocess.PIPE, stdout=self.log, stderr=subprocess.STDOUT,
            cwd=str(HERE.parents[1]),
            env={**os.environ, "WEBAGG_DATA_DIR": str(config.DATA_DIR),
                 "WEBAGG_PARENT_PID": str(os.getpid()),
                 "PYTHONIOENCODING": "utf-8"}, **flags)

    def poll(self):
        code = self.p.poll()
        if code is not None and not self.log.closed:
            self.log.close()
            self.p.stdin.close()
        return code

    def kill(self):
        if self.p.poll() is None:
            self.p.kill()
        self.p.wait()                            # Windows: frees the ledger
        self.poll()


def _services():
    """The real services, unless the test suite names a stand-in module.
    Results made with a stand-in are stamped 'simulated' everywhere."""
    name = os.environ.get("WEBAGG_EXP2D_FAKES")
    return importlib.import_module(name).services() if name else Services()


def main(argv) -> int:
    cmd = argv[0] if argv else "status"
    if cmd == "worker":
        exit_with_parent()
        exp = Experiment(note=Notifier(Path(os.devnull), topic="",
                                       desktop=False, echo=None))
        res = exp.run_one(argv[1])
        sys.stdout.flush()
        os._exit(0 if res["status"] == "done" else 1)
    exp = Experiment()
    if cmd == "run":
        os.environ.setdefault("RUN_LIVE", "1")
        os.environ.setdefault("RUN_ONLINE", "1")
        print(exp.everything())
        return 0
    if cmd == "status":
        print(json.dumps(exp.status(), indent=1))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
