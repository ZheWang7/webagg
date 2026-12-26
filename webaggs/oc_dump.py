"""The withheld oracle, read from the OpenCitations BULK DUMP (webaggr.pdf §9).

Same oracle as oracle_opencitations.py, without the server. OpenCitations
publishes its whole index as files (CC0). We download them once and look
the citing lists up on this machine, so nothing can time out or rate-limit.

Two datasets are needed, because the citation rows use OpenCitations'
internal ids (OMIDs), not DOIs:

  * CITATIONS   ~94 zip files, ~36 GB, ~2.56 billion rows:
                oci, citing OMID, cited OMID, creation date, ...
  * OMID index  ~3.8 GB of zip. Its table meta_br.csv has no header and
                two columns: an id ("doi:10.1/x") and its OMID(s), with
                several OMIDs separated by "; ".

The lookup is three streaming passes; nothing is ever unzipped to disk:

  1. OMID index:  our papers' DOIs        -> their OMIDs
  2. citations:   keep rows whose CITED OMID is one of ours (small)
  3. OMID index:  the citing OMIDs we kept -> their DOIs

This module is used ONLY to build truth tables. The agent never sees it,
and config.DENY_DOMAINS keeps opencitations.net closed at run time.
"""
from __future__ import annotations

import csv
import errno
import gzip
import hashlib
import io
import os
import re
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

import requests

from .canon import canonical_doi
from .files import remove, swap

_UA = {"User-Agent": "webagg research client (truth build from the "
                     "OpenCitations dump)"}

# Pinned releases: the experiment must not change if a newer dump appears.
CITATIONS = {"name": "OpenCitations Index, citation data (CSV), July 2026",
             "article": 24356626, "version": 8,
             "doi": "10.6084/m9.figshare.24356626.v8",
             "rows_published": 2_559_460_009}
OMID_INDEX = {"name": "OpenCitations OMID index, July 2026",
              "article": 24427156, "version": 4,
              "doi": "10.6084/m9.figshare.24427156.v4"}
# If Figshare will not serve the OMID index: the previous release on
# Zenodo. OMIDs are permanent, and works published before the 2023 cutoff
# were registered long before it, so it answers the same question.
OMID_INDEX_ZENODO = {
    "name": "OpenCitations OMID index, February 2026 (Zenodo)",
    "doi": "10.5281/zenodo.18980639",
    "file": {"name": "ocmeta_omid.zip", "size": 1_936_572_378,
             "md5": "bcab712c96b3254d62be5f4c6b058d01",
             "urls": ["https://zenodo.org/api/records/18980639/files/"
                      "ocmeta_omid.zip/content"]}}

_FIGSHARE = "https://api.figshare.com/v2"
CHUNK = 1 << 23                                  # 8 MB reads


class DumpError(RuntimeError):
    """The dump on disk is not what it should be (never a network blip)."""


class DumpUnavailable(RuntimeError):
    """The dump cannot be downloaded right now. Says nothing about data."""


class DiskFull(RuntimeError):
    """No space left: waiting will not help, the user has to act."""


# ============================================================================
# Listing and downloading
# ============================================================================
def figshare_files(article: int, version: int, *, client=requests) -> list[dict]:
    """Every file of one pinned Figshare release.
    -> [{name, size, md5, urls}], checked against the release's own total
    size so that a paged or truncated listing can never pass as complete."""
    base = f"{_FIGSHARE}/articles/{article}/versions/{version}"
    head = {**_UA, **_figshare_auth()}

    def get(url, **params):
        try:
            r = client.get(url, params=params, headers=head, timeout=(15, 60))
        except requests.RequestException as e:
            raise DumpUnavailable(f"Figshare did not answer: "
                                  f"{type(e).__name__}") from e
        if r.status_code != 200:
            raise DumpUnavailable(f"Figshare answered HTTP {r.status_code} "
                                  f"for {url}")
        try:
            return r.json()
        except ValueError as e:
            raise DumpUnavailable("Figshare answered with a web page instead "
                                  "of data (a bot check?)") from e

    meta = get(base)
    files = list(meta.get("files") or [])
    # the article record lists only the first files: page through the rest
    page, seen = 1, {f["id"] for f in files}
    while page <= 50:
        try:
            more = get(f"{base}/files", page=page, page_size=100)
        except DumpUnavailable:
            break                                # the size check below decides
        fresh = [f for f in more if f["id"] not in seen]
        files += fresh
        seen |= {f["id"] for f in fresh}
        if len(more) < 100:
            break
        page += 1
    total = int(meta.get("size") or 0)
    got = sum(int(f.get("size") or 0) for f in files)
    if not files or (total and got != total):
        raise DumpUnavailable(
            f"Figshare listed {len(files)} files with {got:,} bytes, but the "
            f"release has {total:,} bytes")
    out = []
    for f in sorted(files, key=lambda f: (str(f["name"]), f["id"])):
        out.append({"name": _safe_name(f["name"], f["id"]),
                    "size": int(f["size"]),
                    "md5": f.get("computed_md5") or f.get("supplied_md5") or "",
                    "urls": [u for u in (
                        f.get("download_url"),
                        f"https://ndownloader.figshare.com/files/{f['id']}",
                        f"{_FIGSHARE}/file/download/{f['id']}") if u]})
    names = [f["name"] for f in out]
    if len(set(names)) != len(names):            # same name twice: add the id
        for f, raw in zip(out, sorted(files, key=lambda f: (str(f["name"]),
                                                            f["id"]))):
            f["name"] = f"{raw['id']}_{f['name']}"
    return out


def _figshare_auth() -> dict:
    """Optional: a free personal token (FIGSHARE_TOKEN in .env) for the
    case where Figshare puts a bot check in front of anonymous downloads."""
    tok = os.environ.get("FIGSHARE_TOKEN")
    return {"Authorization": f"token {tok}"} if tok else {}


def _safe_name(name, fid) -> str:
    """A plain file name: a listing must not be able to pick our folder."""
    base = re.sub(r"[^A-Za-z0-9._-]", "_", os.path.basename(str(name)))
    return base.lstrip(".") or f"file_{fid}"


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def download(spec: dict, dest: Path, *, client=requests, sleep=time.sleep,
             clock=time.monotonic, on_progress=None, on_trouble=None,
             give_up_after: float = 72 * 3600) -> Path:
    """Download one file, surviving everything short of `give_up_after`
    seconds with no new byte.

      * resumes from the byte it reached (HTTP Range), also after a restart
        of the notebook or the machine: the part file stays on disk;
      * a finished file must have the published size AND MD5, otherwise it
        is thrown away and fetched again;
      * a file you put there by hand (from a browser) is accepted as is if
        size and MD5 match.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if _verified(dest, spec):
            return dest
        remove(dest)                             # wrong or damaged: refetch
    part = dest.with_name(dest.name + ".part")
    last_gain, pause, url_i, bad_md5 = clock(), 10.0, 0, 0
    while True:
        have = part.stat().st_size if part.exists() else 0
        if have > spec["size"]:
            remove(part)
            have = 0
        if have == spec["size"]:
            if _verified(part, spec):
                swap(part, dest)
                return dest
            remove(part)                        # right size, wrong bytes
            have, bad_md5 = 0, bad_md5 + 1
            if bad_md5 >= 3:
                raise DumpError(f"{dest.name}: three complete downloads did "
                                "not match the published checksum")
        url = spec["urls"][url_i % len(spec["urls"])]
        why = _fetch_piece(client, url, part, have, spec["size"], on_progress)
        now = part.stat().st_size if part.exists() else 0
        if now > have:
            last_gain, pause = clock(), 10.0
            continue
        url_i += 1                               # no progress: other address
        if clock() - last_gain > give_up_after:
            raise DumpUnavailable(f"{dest.name}: no progress for "
                                  f"{give_up_after / 3600:.0f} hours ({why})")
        if on_trouble:
            on_trouble(why, clock() - last_gain)
        sleep(pause)
        pause = min(pause * 1.7, 600.0)          # 10 s ... 10 min


def _verified(path: Path, spec: dict) -> bool:
    return (path.stat().st_size == spec["size"]
            and (not spec["md5"] or md5_of(path) == spec["md5"]))


def _fetch_piece(client, url, part: Path, have: int, size: int,
                 on_progress) -> str:
    """One request; appends whatever arrives. -> why it ended."""
    head = {**_UA, "Accept-Encoding": "identity"}
    if "figshare.com" in url:
        head.update(_figshare_auth())
    if have:
        head["Range"] = f"bytes={have}-"
    try:
        with client.get(url, headers=head, stream=True,
                        timeout=(20, 120)) as r:
            if r.status_code not in (200, 206):
                return f"HTTP {r.status_code}"
            if "text/html" in str(r.headers.get("Content-Type", "")).lower():
                return "a web page came back instead of the file (bot check)"
            if have and r.status_code == 206:
                m = re.match(r"bytes (\d+)-", r.headers.get("Content-Range", ""))
                if not m or int(m.group(1)) != have:
                    return "the server resumed at the wrong byte"
            mode = "ab" if have and r.status_code == 206 else "wb"
            with open(part, mode) as f:          # 200 = the whole file again
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
                    if on_progress:
                        on_progress(f.tell(), size)
            return "connection closed"
    except requests.RequestException as e:
        return type(e).__name__
    except OSError as e:
        if e.errno == errno.ENOSPC or getattr(e, "winerror", None) == 112:
            raise DiskFull(f"no space left while writing {part}") from e
        return f"{type(e).__name__}: {e}"


# ============================================================================
# Pass 2: the citation rows
# ============================================================================
def omid_number(text: str) -> str | None:
    """'omid:br/0612' or 'br/0612' -> '0612'."""
    m = re.search(r"br/(\d+)", text)
    return m.group(1) if m else None


def _cited_forms(omids) -> set[bytes]:
    """Every spelling a CSV cell may use for our papers, so the hot loop is
    one set lookup per row and no parsing."""
    out = set()
    for o in omids:
        for form in (f"omid:br/{o}", f"br/{o}"):
            out |= {form.encode(), f'"{form}"'.encode()}
    return out


def scan_zip(path: str, omids: list[str], out_path: str) -> dict:
    """Stream one dump file and keep the rows that cite one of our papers.
    Writes 'cited<TAB>citing<TAB>creation' lines (gzip), atomically.
    -> {rows, hits, members, skipped}. Runs in a worker process."""
    want = _cited_forms(omids)
    stats = {"rows": 0, "hits": 0, "members": 0, "skipped": []}
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    with gzip.open(tmp, "wt", encoding="ascii", compresslevel=4) as out:
        _scan_archive(Path(path), want, out, stats, depth=0)
    if not stats["members"]:
        remove(tmp)
        raise DumpError(f"{Path(path).name} holds no CSV file")
    swap(tmp, out_path)
    return stats


def _scan_archive(path: Path, want, out, stats, depth: int) -> None:
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            low = info.filename.lower()
            if info.is_dir() or "__macosx" in low:
                continue
            if low.endswith(".csv"):
                with z.open(info) as f:          # CRC-checked by zipfile
                    _scan_csv(f, want, out, stats, info.filename)
                stats["members"] += 1
            elif low.endswith(".zip") and depth < 2:
                # a zip of zips ("Download all" in the browser gives one)
                fd, name = tempfile.mkstemp(suffix=".zip", dir=path.parent)
                try:
                    with os.fdopen(fd, "wb") as t, z.open(info) as f:
                        shutil.copyfileobj(f, t, CHUNK)
                    _scan_archive(Path(name), want, out, stats, depth + 1)
                finally:
                    remove(name)
            else:
                stats["skipped"].append(info.filename)


def _columns(header: bytes, name: str) -> tuple[int, int, int, bool]:
    """Where citing / cited / creation sit. -> (i, i, i, has_header)."""
    cells = [c.strip().strip('"').lower()
             for c in header.decode("utf-8-sig", "replace").split(",")]
    if "citing" in cells and "cited" in cells:
        return (cells.index("citing"), cells.index("cited"),
                cells.index("creation") if "creation" in cells else -1, True)
    if len(cells) >= 4 and "br/" in cells[1] and "br/" in cells[2]:
        return 1, 2, 3, False                    # no header: documented order
    raise DumpError(f"{name}: unknown columns {cells[:8]}")


def _scan_csv(f, want, out, stats, name) -> None:
    first = f.readline()
    if not first.strip():
        return
    ci, cd, cr, has_header = _columns(first, name)
    tail = b"" if has_header else first
    n = max(ci, cd) + 1
    while True:
        chunk = f.read(CHUNK)
        block = tail + chunk
        if not block:
            return
        if chunk:
            cut = block.rfind(b"\n") + 1
            block, tail = block[:cut], block[cut:]
        else:
            tail = b""
        lines = block.split(b"\n")
        if not lines[-1]:
            lines.pop()                          # after the final newline
        stats["rows"] += len(lines)
        # The hot loop: 2.5 billion rows pass through this line. A broken
        # row (too few cells) raises and is looked at one by one.
        try:
            hits = [ln for ln in lines if ln.split(b",", n)[cd] in want]
        except IndexError:
            hits = [ln for ln in lines
                    if ln.count(b",") >= cd and ln.split(b",", n)[cd] in want]
        for ln in hits:
            cells = ln.decode("utf-8", "replace").rstrip("\r").split(",")
            citing, cited = omid_number(cells[ci]), omid_number(cells[cd])
            created = cells[cr].strip('"') if 0 <= cr < len(cells) else ""
            if citing and cited:
                out.write(f"{cited}\t{citing}\t{created}\n")
                stats["hits"] += 1
        if not chunk:
            return


def read_hits(paths) -> dict[str, dict[str, str]]:
    """The kept rows -> {cited OMID: {citing OMID: creation date}}."""
    out: dict[str, dict[str, str]] = {}
    for p in paths:
        with gzip.open(p, "rt", encoding="ascii") as f:
            for ln in f:
                cited, citing, created = ln.rstrip("\n").split("\t")
                d = out.setdefault(cited, {})
                # the same pair twice: keep the row that has a date
                if created or citing not in d:
                    d[citing] = created
    return out


# ============================================================================
# Passes 1 and 3: the OMID index
# ============================================================================
def _doi_lines(index_zips, on_progress=None):
    """Stream the 'doi:' rows of the OMID index in blocks of raw lines
    (other id types — openalex, pmid, orcid — are dropped here). Reads
    EVERY table of every file given, so it does not matter how a release
    spreads or names them. No DOI row at all is an error, not an answer."""
    if isinstance(index_zips, (str, Path)):
        index_zips = [index_zips]
    found = False
    for path in index_zips:
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                if not info.filename.lower().endswith(".csv"):
                    continue
                done, tail = 0, b""
                with z.open(info) as f:
                    while True:
                        chunk = f.read(CHUNK)
                        block = tail + chunk
                        if chunk:
                            cut = block.rfind(b"\n") + 1
                            block, tail = block[:cut], block[cut:]
                        lines = [ln for ln in block.split(b"\n")
                                 if ln[:4] == b"doi:" or ln[:5] == b'"doi:']
                        found = found or bool(lines)
                        yield lines
                        done += len(chunk)
                        if on_progress:
                            on_progress(done, info.file_size)
                        if not chunk:
                            break
    if not found:
        raise DumpError("the OMID index holds no DOI: "
                        f"{[Path(p).name for p in index_zips]}")


def _split_line(ln: bytes) -> tuple[str, str]:
    """One index row -> (doi as written, the OMID cell). Only DOIs that
    contain a comma or a quote are quoted, so csv is needed rarely."""
    if ln[:1] == b'"':
        row = next(csv.reader(io.StringIO(ln.decode("utf-8", "replace"))))
        return row[0][4:], row[1] if len(row) > 1 else ""
    key, _, val = ln.partition(b",")
    return key[4:].decode("utf-8", "replace"), val.decode("ascii", "replace")


def omids_for_dois(index_zips, dois, on_progress=None) -> dict[str, list[str]]:
    """Pass 1: our papers' DOIs -> their OMIDs (a paper can have several;
    its citations are then spread over them and are merged later)."""
    want = {canonical_doi(d): d for d in dois}
    fast = {b"doi:" + d.encode() for d in want if d}
    out: dict[str, set] = {d: set() for d in dois}
    for lines in _doi_lines(index_zips, on_progress):
        for ln in lines:
            if ln[:1] != b'"' and ln.partition(b",")[0].lower() not in fast:
                continue
            doi, omids = _split_line(ln)
            d = canonical_doi(doi)
            if d in want:
                out[want[d]] |= set(re.findall(r"br/(\d+)", omids))
    return {d: sorted(v) for d, v in out.items()}


def dois_for_omids(index_zips, omids: set[str], on_progress=None
                   ) -> dict[str, list[str]]:
    """Pass 3: citing OMIDs -> their canonical DOIs."""
    want = {f"omid:br/{o}".encode() for o in omids}
    out: dict[str, list[str]] = {}
    for lines in _doi_lines(index_zips, on_progress):
        for ln in lines:
            cell = ln.rpartition(b",")[2].rstrip(b"\r").strip(b'"')
            if b";" not in cell:
                if cell not in want:
                    continue
            elif not any(c in want for c in cell.split(b"; ")):
                continue
            doi, val = _split_line(ln)
            d = canonical_doi(doi)
            if not d:
                continue
            for o in re.findall(r"br/(\d+)", val):
                if o in omids:
                    dois = out.setdefault(o, [])
                    if d not in dois:
                        dois.append(d)
    return {o: sorted(v) for o, v in out.items()}


# ============================================================================
# Truth
# ============================================================================
def build_truth(rows: dict[str, str], dois_of: dict[str, list[str]],
                cutoff: str) -> tuple[list[list[str]], dict]:
    """One paper's citing list, by the SAME scope rules as the API driver
    (oracle_opencitations.citers): works with a DOI, created on or before
    the cutoff year.

    rows: {citing OMID: creation date}. -> (works, report). A work is the
    sorted list of ALL its DOIs: a preprint and its journal version can be
    one work with two DOIs, and finding either one is finding the work."""
    if not re.match(r"^\d{4}-12-31$", cutoff or ""):
        raise ValueError("the cutoff must be a 31 December: creation dates "
                         "have mixed precision")
    year_max = int(cutoff[:4])
    rep = {"raw_rows": len(rows), "no_doi": 0, "no_date": 0,
           "after_cutoff": 0, "merged": 0, "multi_doi": 0}
    work_of: dict[str, set] = {}                 # doi -> the work holding it
    for omid in sorted(rows):
        dois, created = dois_of.get(omid) or [], rows[omid]
        if not dois:
            rep["no_doi"] += 1
            continue
        if not re.match(r"^\d{4}", created):
            rep["no_date"] += 1
            continue
        if int(created[:4]) > year_max:
            rep["after_cutoff"] += 1
            continue
        # two OMIDs that share a DOI are one work
        known = {id(work_of[d]): work_of[d] for d in dois if d in work_of}
        work = set(dois).union(*known.values()) if known else set(dois)
        rep["merged"] += bool(known)
        for d in work:
            work_of[d] = work
    works = sorted({tuple(sorted(w)) for w in work_of.values()})
    rep["multi_doi"] = sum(len(w) > 1 for w in works)
    rep["truth_rows"] = len(works)
    return [list(w) for w in works], rep
