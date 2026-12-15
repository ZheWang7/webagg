"""The withheld oracle: OpenCitations Index (webaggr.pdf §9 role).

Endpoint: GET https://api.opencitations.net/index/v2/citations/doi:{DOI}
— an open, CC0 citation index (no key needed; 180 requests/minute per IP;
full dumps downloadable, so the truth is reproducible). Truth is DEFINED
by this API and DENIED to the agent at run time (config.DENY_DOMAINS
covers opencitations.net). This driver is used ONLY by truth-build /
cohort tooling, never by the pipeline.

Why OpenCitations is the oracle and not an enumerator: it returns the
whole citing list in ONE response. As a capture occasion that would be a
single page holding the entire population (Y_CAP = n, so the certificate
could never fire); as an oracle that is exactly what we want.

Scope rules it encodes (PREREGISTRATION_EXP2C.md rev 3):
  * the record universe is DOI-REGISTERED citing works: a row whose citing
    entity has no DOI is outside the universe (counted in the report);
  * records = citing works created ON OR BEFORE the frozen cutoff. Rows
    carry a `creation` date of year, year-month or full-date precision, so
    the cutoff must be a 31 December: then "creation year <= cutoff year"
    is exact at every precision. Rows with no creation date are excluded
    and counted;
  * record key: 'doi:<lowercased doi>' — the same key
    canon.cite_key_from_parts produces on the extraction side;
  * SELF-VALIDATION: the list length must equal the API's own
    /citation-count for the same DOI, else the driver refuses to emit
    truth — a truncated response can never look like data.
"""
from __future__ import annotations

import json
import os
import re
import time

import requests

from .canon import canonical_doi, cite_key_from_parts

_BASE = "https://api.opencitations.net/index/v2"
_UA = {"User-Agent": "webagg research client (Exp 2-C truth build)",
       "Accept": "application/json"}
_CUTOFF = re.compile(r"^(\d{4})-12-31$")


class OracleError(RuntimeError):
    pass


class OracleRefused(OracleError):
    """The oracle rejected our credentials (HTTP 401/403), e.g. a wrong
    OPENCITATIONS_ACCESS_TOKEN. A setup problem, not a fact about a paper."""


class OracleUnavailable(OracleError):
    """The oracle could not be reached (dropped connection, timeout, 5xx,
    429) even after the retries. This says nothing about the paper, so a
    caller should try again later instead of treating it as an answer."""


def citing_dois(citing_field: str) -> list[str]:
    """The `citing` field is a space-separated bag of ids for ONE work
    ('omid:br/06... doi:10.1/x pmid:123'). -> its canonical DOIs."""
    out = []
    for tok in str(citing_field or "").split():
        if tok.lower().startswith("doi:"):
            d = canonical_doi(tok[4:])
            if d and d not in out:
                out.append(d)
    return out


class _Body:
    """A finished download: status + bytes, parsed on demand."""

    def __init__(self, status_code: int, body: bytes):
        self.status_code, self._body = status_code, body

    def json(self):
        return json.loads(self._body.decode("utf-8"))


class OpenCitationsDriver:
    """Paced, retried once on transient errors, loud on everything else."""

    def __init__(self, pace_seconds: float = 0.5, client=None,
                 retry_cooldown: float = 10.0, attempts: int = 2):
        self.pace = pace_seconds
        self.client = client or requests          # tests inject fakes
        self.retry_cooldown = retry_cooldown
        self.attempts = max(1, attempts)          # tries per request
        self.max_pieces = 400                     # resumes within one try
        self.max_stalls = 10                      # silent spells waited out
        self.trace = lambda msg: None             # set to print for diagnosis
        self._last = 0.0

    def _backoff(self, attempt: int) -> float:
        """Wait 10 s, 20 s, 40 s ... (max 2 min) between tries: a busy
        server needs longer than a few seconds to recover."""
        return min(self.retry_cooldown * 2 ** (attempt - 1), 120.0)

    def _fetch(self, url: str, headers: dict):
        """One GET that survives a connection cut off part-way.

        A big citing list is 1-2 MB and the link to the server often drops
        before the end. The server honours HTTP Range, so instead of
        starting over we ask for the missing tail ("bytes=N-") and append
        it. Safety: every piece must report the same total size and start
        exactly where the last one ended, the finished body must have
        exactly that size, and the caller still checks the row count
        against /citation-count. Anything else raises and is retried from
        zero. -> a response-like object with .status_code and .json()."""
        h = dict(headers)
        h["Accept-Encoding"] = "identity"         # byte offsets = file offsets
        buf, total, etag = bytearray(), None, None
        stalls = 0                                # resume requests refused in a row
        for _piece in range(self.max_pieces):
            req = dict(h)
            if buf:
                req["Range"] = f"bytes={len(buf)}-"
                if etag:
                    req["If-Range"] = etag        # only if the file is unchanged
            try:
                resp = self.client.get(url, headers=req, timeout=(10, 300),
                                       stream=True)
            except requests.RequestException as e:
                self.trace(f"request failed at byte {len(buf)}: "
                           f"{type(e).__name__}: {str(e)[:120]}")
                # keep what we have: a refused resume is retried a few times
                # The server goes silent for a minute or two after a few
                # requests, then answers again: wait it out (20 s, 40 s, ...
                # 2 min, about 15 min in all) instead of starting over.
                # This also covers the very first request: after a large
                # download the server is silent for the NEXT paper too.
                stalls += 1
                limit = self.max_stalls if buf else self.max_stalls // 2
                if stalls > limit:
                    raise
                time.sleep(min(self.retry_cooldown * 2 * stalls, 120.0))
                continue
            if not hasattr(resp, "iter_content"): # a test fake: whole body
                return resp
            self.trace(f"HTTP {resp.status_code} from byte {len(buf)} "
                       f"len={resp.headers.get('Content-Length')} "
                       f"range={resp.headers.get('Content-Range')} "
                       f"enc={resp.headers.get('Content-Encoding')} "
                       f"etag={resp.headers.get('ETag')}")
            try:
                hdr = resp.headers
                if buf and resp.status_code == 200:
                    buf.clear()                   # Range ignored: full restart
                    total = None
                elif buf and resp.status_code == 206:
                    m = re.match(r"bytes (\d+)-\d+/(\d+)",
                                 hdr.get("Content-Range", ""))
                    if not m or int(m.group(1)) != len(buf) \
                            or int(m.group(2)) != total:
                        raise requests.exceptions.ContentDecodingError(
                            "resumed piece does not line up")
                elif resp.status_code != 200:
                    return _Body(resp.status_code, b"")
                if total is None:
                    cl = hdr.get("Content-Length")
                    total = int(cl) if cl and cl.isdigit() else None
                    etag = hdr.get("ETag")
                before = len(buf)
                try:
                    for chunk in resp.iter_content(65536):
                        buf.extend(chunk)
                except requests.RequestException as e:
                    self.trace(f"cut off at byte {len(buf)} of {total}: "
                               f"{type(e).__name__}")
                    # cut off: resume if we know the size and got somewhere
                    if total is None or len(buf) == before:
                        raise
                    stalls = 0
                    time.sleep(self.retry_cooldown * 0.3)   # do not hammer
                    continue
            finally:
                resp.close()
            if total is None or len(buf) == total:
                return _Body(200, bytes(buf))
            if len(buf) > total or len(buf) == before:
                break                             # nonsense or no progress
        raise requests.exceptions.ChunkedEncodingError(
            f"download incomplete after {self.max_pieces} pieces "
            f"({len(buf)} of {total} bytes)")

    def _get(self, path: str):
        headers = dict(_UA)
        token = os.environ.get("OPENCITATIONS_ACCESS_TOKEN")
        if token:                                 # optional, polite
            headers["authorization"] = token
        wait = self.pace - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        detail = "no response"
        transient = True                          # False = a real answer
        for attempt in range(1, self.attempts + 1):
            last = attempt == self.attempts
            self._last = time.time()
            try:
                resp = self._fetch(f"{_BASE}/{path}", headers)
            except requests.RequestException as e:
                # includes a download cut off part-way (ChunkedEncodingError):
                # a big citing list is several MB and the link can drop
                detail = f"{type(e).__name__}: {str(e)[:140]}"
                if not last:
                    time.sleep(self._backoff(attempt))
                continue
            if resp.status_code == 200:
                try:
                    data = resp.json()
                except ValueError:
                    detail, transient = "200 but not JSON", False
                    break
                if not isinstance(data, list):
                    detail, transient = "unexpected payload shape", False
                    break
                return data
            detail = f"HTTP {resp.status_code}"
            # 429 and 5xx are the server being busy; other codes are answers
            transient = resp.status_code == 429 or resp.status_code >= 500
            if not transient:
                break
            if not last:
                time.sleep(self._backoff(attempt))
        kind = OracleUnavailable if transient else OracleError
        if detail in ("HTTP 401", "HTTP 403"):
            kind = OracleRefused
        raise kind(f"Oracle request failed: {path} ({detail}). "
                   "Raising loudly — an empty or partial truth table "
                   "must never look like data.")

    def citation_count(self, doi: str) -> int:
        """The API's own count of incoming citations for one DOI."""
        d = canonical_doi(doi)
        if not d:
            raise OracleError(f"Not a DOI: {doi!r}")
        data = self._get(f"citation-count/doi:{d}")
        try:
            return int(data[0]["count"])
        except (IndexError, KeyError, TypeError, ValueError):
            raise OracleError(f"citation-count for {d} has an unexpected "
                              f"shape: {str(data)[:200]}")

    def citers(self, doi: str, cutoff_date: str) -> tuple[list[dict], dict]:
        """All DOI-registered works citing `doi`, created <= cutoff.
        -> (rows, report). rows: {key, doi, year}; report: how many raw
        rows fell out and why (written next to the frozen truth)."""
        m = _CUTOFF.match(cutoff_date or "")
        if not m:
            raise OracleError(f"cutoff must be a 31 December (YYYY-12-31), "
                              f"got {cutoff_date!r}: creation dates have "
                              "mixed precision and only a year-end cutoff "
                              "is exact for all of them.")
        year_max = int(m.group(1))
        d = canonical_doi(doi)
        if not d:
            raise OracleError(f"Not a DOI: {doi!r}")
        raw = self._get(f"citations/doi:{d}")
        expected = self.citation_count(d)
        if len(raw) != expected:
            raise OracleError(
                f"SELF-VALIDATION FAILED for {d}: the citations list has "
                f"{len(raw)} rows but /citation-count says {expected}. "
                "Refusing to write truth.")
        rep = {"raw_rows": len(raw), "no_doi": 0, "no_date": 0,
               "after_cutoff": 0, "duplicate": 0, "multi_doi": 0}
        seen, rows = set(), []
        for r in raw:
            dois = citing_dois(r.get("citing"))
            if not dois:
                rep["no_doi"] += 1                # outside the DOI universe
                continue
            creation = str(r.get("creation") or "")
            if not re.match(r"^\d{4}", creation):
                rep["no_date"] += 1               # cannot be placed in time
                continue
            if int(creation[:4]) > year_max:
                rep["after_cutoff"] += 1
                continue
            if len(dois) > 1:
                rep["multi_doi"] += 1             # keyed on its first DOI
            key = cite_key_from_parts(dois[0], "")
            if key in seen:
                rep["duplicate"] += 1
                continue
            seen.add(key)
            rows.append({"key": key, "doi": dois[0],
                         "year": int(creation[:4])})
        rep["truth_rows"] = len(rows)
        return rows, rep
