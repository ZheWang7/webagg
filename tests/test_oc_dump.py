"""The bulk-dump oracle reader (webaggs/oc_dump.py): the passes, the truth
rules and the downloader, against files in the real layout."""
import errno
import hashlib
import io
import zipfile

import pytest
import requests

from tests.fake_exp2d import FakeFigshare, World, _Resp, build_dump
from webaggs import oc_dump as d


def _zip(path, members, mode=zipfile.ZIP_DEFLATED):
    with zipfile.ZipFile(path, "w", mode) as z:
        for name, body in members.items():
            z.writestr(name, body)
    return path


ROW = "oci:{a}-{b},omid:br/{a},omid:br/{b},{c},P1Y,no,no"


# ---- pass 2 -------------------------------------------------------------------
@pytest.mark.parametrize("header,row,end", [
    ("oci,citing,cited,creation,timespan,journal_sc,author_sc\r\n", ROW, "\r\n"),
    ("id,citing,cited,creation,timespan,journal_sc,author_sc\n", ROW, "\n"),
    ("", ROW, "\n"),                                      # no header at all
    ('"oci","citing","cited","creation"\n',               # every cell quoted
     '"oci:{a}-{b}","omid:br/{a}","omid:br/{b}","{c}"', "\n"),
    ("cited,citing,creation\n", "br/{b},br/{a},{c}", "\n")])  # other order
def test_scan_reads_every_plausible_layout(tmp_path, header, row, end):
    rows = [("0611", "0699", "2015"), ("0612", "0698", "2016"),
            ("0613", "0699", "2017-01-02"), ("0614", "06991", "2018")]
    body = header + end.join(row.format(a=a, b=b, c=c)
                             for a, b, c in rows)         # no final newline
    z = _zip(tmp_path / "x.zip", {"p/a.csv": body, "read.me": "hi"})
    st = d.scan_zip(str(z), ["0699"], str(tmp_path / "h.gz"))
    assert (st["rows"], st["hits"], st["skipped"]) == (4, 2, ["read.me"])
    assert d.read_hits([tmp_path / "h.gz"]) == {
        "0699": {"0611": "2015", "0613": "2017-01-02"}}


def test_scan_survives_chunk_borders_and_broken_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "CHUNK", 37)                   # borders everywhere
    lines = ["oci,citing,cited,creation"]
    for i in range(200):
        lines.append(f"x,omid:br/06{i},omid:br/06{'99' if i % 3 else '98'},2010")
    lines.insert(50, "broken")
    lines.insert(90, "a,b")
    z = _zip(tmp_path / "x.zip", {"a.csv": "\n".join(lines) + "\n"})
    st = d.scan_zip(str(z), ["0698"], str(tmp_path / "h.gz"))
    assert st["rows"] == 202 and st["hits"] == 67


def test_scan_opens_a_zip_of_zips_and_refuses_strangers(tmp_path):
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("a.csv", "oci,citing,cited,creation\n"
                            "x,omid:br/061,omid:br/062,2010\n")
    outer = _zip(tmp_path / "all.zip", {"0_0.zip": inner.getvalue()})
    assert d.scan_zip(str(outer), ["062"], str(tmp_path / "h"))["hits"] == 1
    assert [p.name for p in tmp_path.glob("tmp*")] == []  # temp copy removed
    with pytest.raises(d.DumpError, match="unknown columns"):
        d.scan_zip(str(_zip(tmp_path / "s.zip", {"a.csv": "foo,bar\n1,2\n"})),
                   ["062"], str(tmp_path / "h2"))
    with pytest.raises(d.DumpError, match="no CSV"):
        d.scan_zip(str(_zip(tmp_path / "e.zip", {"a.txt": "x"})), ["062"],
                   str(tmp_path / "h3"))
    assert not (tmp_path / "h2").exists()                 # nothing half-done


# ---- passes 1 and 3 --------------------------------------------------------------
INDEX = ('openalex:W1,omid:br/0611\r\n'
         'doi:10.1234/ABC,omid:br/0611; omid:br/0612\r\n'
         '"doi:10.1234/a,b_1",omid:br/0613\r\n'
         'doi:10.1234/pre,omid:br/0614\r\n'
         'doi:10.1234/journal,omid:br/0614\r\n'
         'pmid:77,omid:br/0615\r\n'
         'doi:not-a-doi,omid:br/0611\r\n')


def test_omid_index_both_ways(tmp_path, monkeypatch):
    z = _zip(tmp_path / "o.zip", {"meta_ra.csv": "orcid:1,omid:ra/0611\r\n",
                                  "meta_br.csv": INDEX})
    for size in (1 << 20, 23):                            # any chunk border
        monkeypatch.setattr(d, "CHUNK", size)
        assert d.omids_for_dois(z, ["10.1234/abc", "10.1234/a,b_1",
                                    "10.9999/none"]) == {
            "10.1234/abc": ["0611", "0612"], "10.1234/a,b_1": ["0613"],
            "10.9999/none": []}
        assert d.dois_for_omids(z, {"0612", "0613", "0614", "0615"}) == {
            "0612": ["10.1234/abc"], "0613": ["10.1234/a,b_1"],
            "0614": ["10.1234/journal", "10.1234/pre"]}


def test_an_index_without_any_doi_is_an_error_not_an_answer(tmp_path):
    z = _zip(tmp_path / "ra.zip", {"meta_ra.csv": "orcid:1,omid:ra/0611\r\n"})
    with pytest.raises(d.DumpError, match="holds no DOI"):
        d.omids_for_dois(z, ["10.1234/abc"])


# ---- truth ------------------------------------------------------------------------
def test_truth_rules_match_the_api_driver():
    rows = {"1": "2015", "2": "2023-12-31", "3": "2024-01", "4": "",
            "5": "2010", "6": "2011", "7": "2012"}
    dois = {"1": ["10.1234/a"], "2": ["10.1234/b", "10.1234/b2"],
            "3": ["10.1234/late"], "4": ["10.1234/undated"],
            "6": ["10.1234/a"],                           # same work as 1
            "7": ["10.1234/b2", "10.1234/c"]}             # joins 2
    works, rep = d.build_truth(rows, dois, "2023-12-31")
    assert works == [["10.1234/a"], ["10.1234/b", "10.1234/b2", "10.1234/c"]]
    assert (rep["raw_rows"], rep["no_doi"], rep["no_date"],
            rep["after_cutoff"], rep["merged"], rep["truth_rows"]) \
        == (7, 1, 1, 1, 2, 2)
    with pytest.raises(ValueError):
        d.build_truth(rows, dois, "2023-06-30")


def test_the_whole_reader_recovers_the_known_truth(tmp_path):
    """The simulated dump holds every quirk seen in the real files; the
    reader must return exactly the citers that were put in."""
    w = World()
    files = build_dump(w)
    for n, b in files.items():
        if n != "rows":
            (tmp_path / n).write_bytes(b)
    index = [tmp_path / "omid.zip", tmp_path / "omid_2.zip"]
    m = d.omids_for_dois(index, [p["doi"] for p in w.papers])
    assert all(sorted(p["omids"]) == m[p["doi"]] for p in w.papers)
    hits = []
    n_rows = 0
    for i in range(3):
        st = d.scan_zip(str(tmp_path / f"{i}_0.zip"),
                        [o for v in m.values() for o in v],
                        str(tmp_path / f"h{i}"))
        hits.append(tmp_path / f"h{i}")
        n_rows += st["rows"]
    assert n_rows == files["rows"]
    cited = d.read_hits(hits)
    back = d.dois_for_omids(index,
                            {o for r in cited.values() for o in r})
    for p in w.papers:
        rows = {k: v for o in p["omids"] for k, v in cited[o].items()}
        works, _ = d.build_truth(rows, back, "2023-12-31")
        want = [d_ for d_ in w.lists(p)[0]]
        assert len(works) == len(want)
        assert {x for wk in works for x in wk} >= set(want)


# ---- downloads ----------------------------------------------------------------------
def _spec(body, name="f.zip"):
    return {"name": name, "size": len(body), "urls": ["https://x.test/files/0"],
            "md5": hashlib.md5(body).hexdigest()}


def test_listing_pages_through_all_files_and_checks_the_total():
    fs = FakeFigshare({f"{i}_0.zip": b"PK" + bytes([i]) * 10 for i in range(5)})
    files = d.figshare_files(24356626, 8, client=fs)
    assert len(files) == 5 and all(len(f["urls"]) >= 2 for f in files)
    real = fs.get

    def lying(url, **k):                                  # paging is broken
        return _Resp(404) if url.endswith("/files") else real(url, **k)
    fs.get = lying
    with pytest.raises(d.DumpUnavailable, match="listed 2 files"):
        d.figshare_files(24356626, 8, client=fs)


def test_download_resumes_through_drops_and_bot_checks(tmp_path):
    body = b"PK" + bytes(range(256)) * 400
    fs = FakeFigshare({"f.zip": body}, chaos=True)
    naps = []
    out = d.download(_spec(body), tmp_path / "f.zip", client=fs,
                     sleep=naps.append)
    assert out.read_bytes() == body
    ranges = [r for _u, r in fs.log if r]
    assert ranges and naps                                # resumed and waited
    assert not (tmp_path / "f.zip.part").exists()


def test_download_continues_after_a_restart_and_accepts_a_manual_file(tmp_path):
    body = b"PK" + b"abc" * 5000
    fs = FakeFigshare({"f.zip": body})
    (tmp_path / "f.zip.part").write_bytes(body[:6000])    # the machine died
    d.download(_spec(body), tmp_path / "f.zip", client=fs)
    assert fs.log == [("https://x.test/files/0", "bytes=6000-")]
    fs.log.clear()                                        # put there by hand
    d.download(_spec(body), tmp_path / "f.zip", client=fs)
    assert fs.log == []


def test_a_wrong_file_never_passes(tmp_path):
    body = b"PK" + b"abc" * 5000
    fs = FakeFigshare({"f.zip": body})
    spec = {**_spec(body), "md5": "0" * 32}
    with pytest.raises(d.DumpError, match="checksum"):
        d.download(spec, tmp_path / "f.zip", client=fs, sleep=lambda s: None)
    assert not (tmp_path / "f.zip").exists()


def test_a_dead_server_is_waited_for_and_then_reported(tmp_path):
    now = [0.0]

    class Dead:
        def get(self, *a, **k):
            raise requests.ConnectionError("down")
    told = []
    with pytest.raises(d.DumpUnavailable, match="no progress"):
        d.download(_spec(b"PKx"), tmp_path / "f", client=Dead(),
                   sleep=lambda s: now.__setitem__(0, now[0] + s),
                   clock=lambda: now[0], give_up_after=7200,
                   on_trouble=lambda why, silent: told.append(silent))
    assert now[0] > 7200 and max(told) > 3600


def test_a_full_disk_is_named_as_such(tmp_path, monkeypatch):
    body = b"PK" + b"abc" * 5000

    def full(*a, **k):
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr("builtins.open", full)
    with pytest.raises(d.DiskFull):
        d._fetch_piece(FakeFigshare({"f.zip": body}), "https://x.test/files/0",
                       tmp_path / "p", 0, len(body), None)


def test_a_listing_cannot_choose_our_folder():
    assert d._safe_name("../../evil.zip", 1) == "evil.zip"
    assert "/" not in d._safe_name("a/b\\c.zip", 1)
    assert d._safe_name("..", 7) == "file_7"
