"""A simulated outside world for Experiment 2-D (TEST ONLY).

Loaded only when WEBAGG_EXP2D_FAKES=tests.fake_exp2d is set, and then every
result is stamped 'simulated'. It replaces the network, nothing else: the
dump files have the real format (nested CSVs, CRLF, quoted DOIs, several
OMIDs per work, several DOIs per work, rows without dates), the agent, the
worker processes, the ledgers and the analysis are the real ones.

WEBAGG_FAKE_WORLD (JSON) sets its size and its misbehaviour.
"""
import csv
import hashlib
import io
import json
import os
import random
import time
import zipfile

import requests

from tests.conftest import FakeIndex, _calibration_pairs
from webaggs import config
from webaggs.conformal import ConformalGate
from webaggs.indexes import IndexPage
from webaggs.types import Source

FIELDS = ["Medicine", "Neuroscience", "Psychology", "Chemistry",
          "Computer Science", "Environmental Science", "Nursing",
          "Immunology and Microbiology", "Engineering",
          "Biochemistry, Genetics and Molecular Biology"]
DEFAULT = {"papers": 14, "sizes": [[320, 480], [520, 860]], "chaos": False,
           "bad_every": 6, "split_every": 0, "seed": 5}


def settings() -> dict:
    return {**DEFAULT, **json.loads(os.environ.get("WEBAGG_FAKE_WORLD", "{}"))}


def _id(rng) -> str:
    return "06" + str(rng.randrange(10 ** 8, 10 ** 10))


class World:
    """Papers with their true citers and what each index lists of them."""

    def __init__(self):
        self.cfg = settings()
        rng = random.Random(self.cfg["seed"])
        self.papers = []
        for i in range(self.cfg["papers"]):
            lo, hi = self.cfg["sizes"][i % len(self.cfg["sizes"])]
            m = int(lo * (hi / lo) ** rng.random())
            self.papers.append({
                "i": i, "m": m, "doi": f"10.7100/paper.{i}",
                "pmid": str(70000 + i), "oa_id": f"W{9000 + i}",
                "omids": [_id(rng) for _ in range(1 + (i % 5 == 3))],
                "field": FIELDS[i % len(FIELDS)], "year": 1990 + i % 30,
                "title": f"Simulated Landmark Study Number {i} On Methods",
                "keep": (rng.uniform(.93, .985), rng.uniform(.84, .93)
                         if (i + 1) % self.cfg["bad_every"] else .30),
                "seed": rng.random()})

    def lists(self, p) -> tuple[list, list, list]:
        """-> (true DOIs, index A's list, index B's list)."""
        rng = random.Random(p["seed"])
        true = [f"10.7200/p{p['i']}.c{j}" for j in range(p["m"])]
        a = [d for d in true if rng.random() < p["keep"][0]]
        in_a = set(a)
        # the second index mostly lists what the first lists too
        b = [d for d in true if rng.random() < (
            p["keep"][1] if d in in_a else p["keep"][1] * .55)]
        extra = [f"10.7300/x{p['i']}.{j}" for j in range(p["m"] // 14)]
        a, b = a + extra, b + extra[: len(extra) * 2 // 3]
        if self.cfg["split_every"] and p["i"] % self.cfg["split_every"] == 2:
            # the indexes disagree although their totals look alike: such a
            # run must end WITHOUT a certificate
            a += [f"10.7500/a{p['i']}.{j}" for j in range(p["m"] // 3)]
            b += [f"10.7500/b{p['i']}.{j}" for j in range(p["m"] // 3)]
        rng.shuffle(a)
        rng.shuffle(b)
        return true, a, b


class SelIndex:
    BASE, first_cursor = "https://fake.test/works", "*"

    def __init__(self, world, side):
        self.w, self.side, self.name = world, side, ["openalex",
                                                     "europepmc"][side]
        self.calls = 0

    def _key(self):
        return {}

    def _get(self, url, params):
        works = [{"id": f"https://openalex.org/{p['oa_id']}",
                  "doi": f"https://doi.org/{p['doi']}",
                  "display_name": p["title"], "publication_year": p["year"],
                  "cited_by_count": p["m"] + 25,
                  "counts_by_year": [{"year": 2025, "cited_by_count": 25}],
                  "primary_topic": {"field": {"display_name": p["field"]}},
                  "ids": {"pmid": f"https://pubmed.ncbi.nlm.nih.gov/{p['pmid']}"}}
                 for p in self.w.papers]
        first, h = params["cursor"] == "*", max(len(works) // 2, 1)
        return 200, {"results": works[:h] if first else works[h:],
                     "meta": {"next_cursor": "2" if first else None}}

    def fetch_page(self, tgt, handle, cursor, size, cutoff, fid):
        self.calls += 1
        src = Source(source_id="s", url="u", domain="d", fetch_time="",
                     formulation_id=fid, status="ok")
        if settings()["chaos"] and self.calls == 4:
            src.status = "error"                 # one blip while screening
            return src, None
        p = next((p for p in self.w.papers
                  if handle in (p["oa_id"], p["pmid"])), self.w.papers[0])
        return src, IndexPage(rows=[], total=len(self.w.lists(p)[1 + self.side]))


def _member(name) -> zipfile.ZipInfo:
    """Fixed date: the same world gives the same bytes, so its checksums
    hold across processes, as those of a published file do."""
    info = zipfile.ZipInfo(name, (2026, 7, 28, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    return info


# ---- the dump, in the real layout -------------------------------------------
def build_dump(world: World, extra_papers=()) -> dict[str, bytes]:
    """extra_papers: [(doi, [citing DOIs])], for the cross-check papers."""
    rng = random.Random(99)
    pid: dict[str, set] = {}                     # id -> OMIDs
    rows: list[tuple] = []

    def cite(cited, dois, date):
        o = _id(rng)
        for d in dois:
            pid.setdefault("doi:" + d, set()).add(o)
        pid.setdefault(f"openalex:W{o}", set()).add(o)
        rows.append((o, cited, date))
        return o

    for p in world.papers:
        for o in p["omids"]:
            pid.setdefault("doi:" + p["doi"], set()).add(o)
        for j, d in enumerate(world.lists(p)[0]):
            cited = p["omids"][j % len(p["omids"])]
            date = ["2015", "2018-07", "2020-03-04"][j % 3]
            if j % 40 == 7:                      # one work with two DOIs
                cite(cited, [d, d + ",v2"], date)
            elif j % 40 == 9:                    # one work under two OMIDs
                cite(cited, [d], date)
                cite(p["omids"][-1], [d], date)
            else:
                cite(cited, [d], date)
        for j in range(12):                      # rows outside the universe
            cite(p["omids"][0], [f"10.7400/late{p['i']}.{j}"], "2024-02")
            cite(p["omids"][0], [], "2019")
            cite(p["omids"][0], [f"10.7400/nodate{p['i']}.{j}"], "")
    for doi, citers in extra_papers:
        o = _id(rng)
        pid.setdefault("doi:" + doi, set()).add(o)
        for d in citers:
            cite(o, [d], "2020")
    for _ in range(4000):                        # everybody else's citations
        rows.append((_id(rng), _id(rng), "2011"))
    rng.shuffle(rows)

    def table(part):
        s = io.StringIO()
        w = csv.writer(s)                        # CRLF, like the real files
        w.writerow(["oci", "citing", "cited", "creation", "timespan",
                    "journal_sc", "author_sc"])
        for a, b, date in part:
            w.writerow([f"oci:{a}-{b}", f"omid:br/{a}", f"omid:br/{b}", date,
                        "P1Y", "no", "no"])
        return s.getvalue().encode()

    files, k = {}, max(len(rows) // 3, 1)
    for i in range(3):
        part, buf = rows[i * k: (i + 1) * k if i < 2 else None], io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            h = len(part) // 2
            z.writestr(_member("2026_a.csv"), table(part[:h]))
            z.writestr(_member("2026_b.csv"), table(part[h:]))
        files[f"{i}_0.zip"] = buf.getvalue()
    # the index comes as SEVERAL files: here its table is even split in two
    keys = sorted(pid)
    for name, part in (("omid.zip", keys[::2]), ("omid_2.zip", keys[1::2])):
        s, buf = io.StringIO(), io.BytesIO()
        w = csv.writer(s)                        # NO header, like meta_br.csv
        for key in part:
            w.writerow([key, "; ".join(f"omid:br/{o}"
                                       for o in sorted(pid[key]))])
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr(_member("meta_ra.csv"), "orcid:0000,omid:ra/0612\r\n")
            z.writestr(_member("meta_br.csv"), s.getvalue())
        files[name] = buf.getvalue()
    files["rows"] = len(rows)
    return files


class _Resp:
    def __init__(self, code, body=b"", headers=None, cut=None, js=None):
        self.status_code, self.body, self.js = code, body, js
        self.headers = headers or {}
        self.cut = cut

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def json(self):
        if self.js is None:
            raise ValueError("not JSON")
        return self.js

    def iter_content(self, n):
        body = self.body if self.cut is None else self.body[:self.cut]
        for i in range(0, len(body), n):
            yield body[i:i + n]
        if self.cut is not None and self.cut < len(self.body):
            raise requests.exceptions.ChunkedEncodingError("cut off")


class FakeFigshare:
    """Lists and serves the dump. With chaos: a bot-check page first, and
    connections that drop part-way (Range resumes them)."""

    def __init__(self, files: dict[str, bytes], chaos=False, wrong_md5=()):
        self.files, self.chaos, self.wrong = files, chaos, set(wrong_md5)
        self.names = [n for n in files if n not in ("rows",)]
        self.log = []

    def _record(self, i, name):
        body = self.files[name]
        return {"id": i, "name": name, "size": len(body),
                "download_url": f"https://ndownloader.figshare.com/files/{i}",
                "computed_md5": hashlib.md5(body).hexdigest()}

    def get(self, url, params=None, headers=None, timeout=None, stream=False):
        self.log.append((url, (headers or {}).get("Range")))
        if "/articles/" in url:
            omid = f"/{24427156}/" in url
            recs = [self._record(i, n) for i, n in enumerate(self.names)
                    if n.startswith("omid") == omid]
            if url.endswith("/files"):
                return _Resp(200, js=recs if params["page"] == 1 else [])
            # like the real API: the article record lists only some files
            return _Resp(200, js={"size": sum(r["size"] for r in recs),
                                  "files": recs[:2]})
        name = self.names[int(url.rstrip("/").rsplit("/", 1)[-1])]
        body, rng = self.files[name], (headers or {}).get("Range")
        start = int(rng.split("=")[1].split("-")[0]) if rng else 0
        cut = None
        if self.chaos:
            if len(self.log) % 7 == 3:
                return _Resp(202, b"<html>", {"Content-Type": "text/html"})
            cut = max(len(body) // 3, 1000)
        if start:
            return _Resp(206, body[start:], {
                "Content-Range": f"bytes {start}-{len(body) - 1}/{len(body)}"},
                cut)
        return _Resp(200, body, {}, cut)


class FakeServices:
    def __init__(self):
        self.world = World()
        self.chaos = settings()["chaos"]
        self._http = None
        self.marks = config.DATA_DIR / "fake_marks"

    # ---- dump
    @property
    def http(self):
        if self._http is None:
            extra = []
            t = config.DATA_DIR / "truth" / "cite_selftest"
            if (t / "targets.json").exists():
                from webaggs.truth import load_truth
                tab = load_truth(config.DATA_DIR, "cite_selftest")
                for k, v in json.loads((t / "targets.json").read_text())[
                        "targets"].items():
                    extra.append((v["doi"], [x[4:] for x in tab[k]]))
            self.dump = build_dump(self.world, extra)
            self._http = FakeFigshare(self.dump, self.chaos)
        return self._http

    def figshare_files(self, article, version):
        from webaggs import oc_dump
        return oc_dump.figshare_files(article, version, client=self.http)

    # ---- selection
    def selection_indexes(self):
        return SelIndex(self.world, 0), SelIndex(self.world, 1)

    # ---- runs
    def usage_left(self):
        return 5.0

    def check_llm(self):
        return None

    check_search = check_llm

    def ready_for_run(self, need):
        if self.chaos and self._first("credit"):
            return "openai", "OpenAI reports no credit left (simulated)."
        if self.chaos and self._first("usage"):
            return "usage", "$0.001 left, $0.060 needed (simulated)"
        return "ok", ""

    def _first(self, name) -> bool:
        """True exactly once per experiment, across processes."""
        self.marks.mkdir(parents=True, exist_ok=True)
        try:
            (self.marks / name).touch(exist_ok=False)
            return True
        except FileExistsError:
            return False

    def run_collaborators(self, meta, pulse):
        import exp2d
        p = next(p for p in self.world.papers if p["oa_id"] == meta["oa_id"])
        _t, a, b = self.world.lists(p)
        if self.chaos and p["i"] == 1 and self._first("crash"):
            os._exit(9)                          # the process simply dies
        ixs = [FakeIndex("idx-a", a), FakeIndex("idx-b", b)]
        if self.chaos and p["i"] == 2 and self._first("walk"):
            ixs[1]._get = lambda url, params: (503, None)

        def llm(system, user, *, ledger=None, run_id="", purpose=""):
            if self.chaos and random.random() < .3:
                raise requests.ConnectionError("simulated outage")
            return {"formulations": [
                {"query": f"simulated query {i}", "p_success": .3,
                 "yield_if_success": 1} for i in range(6)]} \
                if purpose == "seed" else {}

        class Search:
            def search(self, q, k=10):
                return []
        nap = (lambda s: None)
        return (exp2d.PatientSearch(Search(), pulse, nap),
                ConformalGate.fit(_calibration_pairs()),
                exp2d.PatientLLM(llm, pulse, nap), None, ixs)

    def launch(self, exp, name):
        import exp2d
        return exp2d.Worker(exp, name)


def services():
    return FakeServices()


class FastClock:
    """Waiting costs almost no real time: sleep() moves this clock on."""

    def __init__(self):
        self.ahead = 0.0

    def __call__(self):
        return time.time() + self.ahead

    def sleep(self, seconds):
        self.ahead += seconds
        time.sleep(min(seconds, 0.05))
