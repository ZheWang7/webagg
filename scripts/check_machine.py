"""Can this machine run Experiment 2-D from start to end? (about 2 minutes)

    python scripts/check_machine.py

Checks hardware, keys, services and the dump's availability BEFORE anything
long starts, so that what can go wrong goes wrong while you are still at
the keyboard. Measures the real download speed and the real reading speed
and turns them into a time estimate. Changes nothing, spends less than a
cent, never prints a key.

OK = fine. NOTE = works, but read it. FIX = the experiment would stop here.
"""
from __future__ import annotations

import importlib
import os
import platform
import random
import sys
import tempfile
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import exp2d                                     # noqa: E402
from webaggs import config, oc_dump              # noqa: E402

OK, NOTE, FIX = "OK", "NOTE", "FIX"
MIN_PER_RUN = 35                                 # measured on the pilot runs
DUMP_GB, OMID_GB = 38.3, 3.5


def hardware(exp, add) -> None:
    v = sys.version_info
    add(OK if v >= (3, 10) else FIX, "Python",
        f"{platform.python_version()} on {platform.system()}"
        + ("" if v >= (3, 10) else "; 3.10 or newer is needed"))
    missing = []
    for m in ("requests", "matplotlib", "IPython", "ipykernel"):
        try:
            importlib.import_module(m)
        except ImportError:
            missing.append(m)
    add(FIX if missing else OK, "Packages",
        f"missing: {', '.join(missing)}. Run: pip install -r requirements.txt"
        if missing else "all present")
    ram, cpus = exp2d.ram_gb(), os.cpu_count() or 1
    add(OK if ram >= 7 else NOTE, "Memory",
        f"{ram:.0f} GB" + ("" if ram >= 7 else "; close other programs while "
                           "the answer key is built (needs about 3 GB)"))
    add(OK, "Processor", f"{cpus} cores; {exp.workers} papers will run side "
        "by side")
    free = exp2d.free_gb(exp.dump_dir)
    where = f"{free:.0f} GB free at {exp.dump_dir}"
    if free > 90:
        add(OK, "Disk", f"{where}. The dump will be kept")
    elif free > 25:
        add(OK, "Disk", f"{where}. Each dump file is deleted after it is "
            "read, so about 15 GB is enough")
    elif free > 15:
        add(NOTE, "Disk", f"{where}. Just enough; do not fill it up")
    else:
        add(FIX, "Disk", f"{where}. At least 15 GB is needed. Free some "
            "space, or point WEBAGG_DUMP_DIR in .env to another drive")
    try:
        exp.dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=exp.dir):
            pass
        add(OK, "Folder", "can write to the data folder")
    except OSError as e:
        add(FIX, "Folder", f"cannot write to {exp.dir}: {e}")
    plugged = on_mains()
    add(NOTE if plugged is False else OK, "Power",
        "running on battery: plug it in and leave the lid open"
        if plugged is False else "sleep is blocked while the experiment runs; "
        "keep it plugged in with the lid open")


def on_mains() -> bool | None:
    """True / False on a Windows laptop, None where it cannot be told."""
    if sys.platform != "win32":
        return None
    import ctypes

    class S(ctypes.Structure):
        _fields_ = [("ac", ctypes.c_byte), ("b", ctypes.c_byte),
                    ("pct", ctypes.c_byte), ("r", ctypes.c_byte),
                    ("t", ctypes.c_ulong), ("f", ctypes.c_ulong)]
    s = S()
    ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s))
    return {0: False, 1: True}.get(s.ac)


def reading_speed(rows: int = 400_000) -> float:
    """Rows per second for the real reading code on made-up rows."""
    rng = random.Random(0)
    lines = ["oci,citing,cited,creation,timespan,journal_sc,author_sc"]
    for _ in range(rows):
        a, b = rng.randrange(10 ** 9, 10 ** 11), rng.randrange(10 ** 9, 10 ** 11)
        lines.append(f"oci:06{a}-06{b},omid:br/06{a},omid:br/06{b},"
                     "2018-07-20,P3Y2M,no,no")
    with tempfile.TemporaryDirectory() as d:
        z = Path(d) / "x.zip"
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
            f.writestr("a.csv", "\r\n".join(lines))
        t0 = time.time()
        oc_dump.scan_zip(str(z), ["061"], str(Path(d) / "h.gz"))
        return rows / (time.time() - t0)


def download_speed(spec, client, seconds: float = 12.0) -> float:
    """Bytes per second for the real file, from a short sample.
    Raises DumpUnavailable with the reason if the file cannot be fetched."""
    why = "no address"
    for url in spec["urls"]:
        head = {**oc_dump._UA, "Range": "bytes=0-", **(
            oc_dump._figshare_auth() if "figshare" in url else {})}
        try:
            with client.get(url, headers=head, stream=True,
                            timeout=(20, 60)) as r:
                kind = str(r.headers.get("Content-Type", "")).lower()
                if r.status_code not in (200, 206) or "text/html" in kind:
                    why = f"HTTP {r.status_code}, {kind or 'no content type'}"
                    continue
                t0, n, first = time.time(), 0, b""
                for chunk in r.iter_content(1 << 18):
                    first = first or chunk[:2]
                    n += len(chunk)
                    if time.time() - t0 > seconds:
                        break
                if first != b"PK":
                    why = "the file is not a zip archive"
                    continue
                return n / max(time.time() - t0, 0.01)
        except Exception as e:
            why = type(e).__name__
    raise oc_dump.DumpUnavailable(why)


def oracle(exp, add) -> tuple[float, float]:
    """-> (hours to download, hours to read)."""
    rate = reading_speed()
    procs = max(1, min(3, (os.cpu_count() or 2) - 1) - 1)
    read_h = oc_dump.CITATIONS["rows_published"] / rate / procs / 3600
    add(OK, "Reading speed", f"{rate / 1e6:.1f} million rows per second and "
        f"core: the 2.56 billion rows take about {read_h:.1f} h")
    if exp.frozen() and not exp.extension_due():
        add(OK, "Dump", "not needed any more, the answer key is frozen")
        return 0.0, 0.0
    help_ = ("Try again in an hour. If it stays like this, create a free "
             "Figshare account, make a personal token (Applications page) "
             "and add FIGSHARE_TOKEN=... to .env")
    down = 0.0
    for src, label in ((oc_dump.CITATIONS, "Citation dump"),
                       (oc_dump.OMID_INDEX, "OMID index")):
        try:
            files = exp.sv.figshare_files(src["article"], src["version"])
            speed = download_speed(files[0], exp.sv.http)
        except oc_dump.DumpUnavailable as e:
            if src is oc_dump.OMID_INDEX:
                add(NOTE, label, f"Figshare: {e}. The copy on Zenodo will be "
                    "used")
            else:
                add(FIX, label, f"cannot be downloaded right now: {e}. {help_}")
            continue
        gb = sum(f["size"] for f in files) / 1e9
        h = gb * 1e9 / speed / 3600
        down += h
        add(OK if h < 30 else NOTE, label,
            f"available: {len(files)} file{'s' * (len(files) > 1)}, "
            f"{gb:.1f} GB, {speed / 1e6:.1f} MB/s here, about {h:.1f} h")
    return down, read_h


def services(exp, add) -> None:
    for env, what in ((config.OPENAI_API_KEY_ENV, "OpenAI"),
                      (config.SERPER_API_KEY_ENV, "Serper"),
                      ("OPENALEX_API_KEY", "OpenAlex")):
        if not os.environ.get(env):
            add(FIX, what, f"{env} is missing in .env")
    if os.environ.get(config.OPENAI_API_KEY_ENV):
        why = exp.sv.check_llm()
        add(FIX if why else OK, "OpenAI", why or
            f"{config.LLM_MODEL} answers")
    if os.environ.get(config.SERPER_API_KEY_ENV):
        why = exp.sv.check_search()
        add(FIX if why else OK, "Serper", why or "key accepted")
    if os.environ.get("OPENALEX_API_KEY"):
        left = exp.sv.usage_left()
        if left is None:
            add(NOTE, "OpenAlex", "the usage page did not answer")
        else:
            st = exp.status()
            size = max(exp.P["cohort_size"], st["listed"]) - st["run"]
            n = int(left / 0.07)
            add(OK if n >= size else NOTE, "OpenAlex",
                f"${left:.2f} of usage left now, enough for about {n} papers"
                + ("" if n >= size else f"; {size} are to be run. The free "
                   "allowance is $1 a day and the experiment waits for each "
                   f"reset. About ${size * 0.07 - left + 1:.0f} more prepaid "
                   "removes the waiting"))
    _oa, ep = exp.sv.selection_indexes()
    tgt = exp2d.Target(title="PLINK", doi="10.1086/519795", pmid="17701901")
    src, page = ep.fetch_page(tgt, "17701901", ep.first_cursor, 1,
                              exp.P["cutoff"], "check")
    add(OK if page and page.total else FIX, "Europe PMC",
        f"answers ({page.total:,} citers of the test paper)"
        if page and page.total else f"did not answer ({src.status})")


def messages(exp, add) -> None:
    if not exp.note.topic:
        add(NOTE, "Phone messages", "off. To be told about problems on your "
            "phone: install the free app 'ntfy', subscribe to a long random "
            "topic name, and add NTFY_TOPIC=that_name to .env")
    elif exp.note._phone("Test message: phone notifications work.", "info"):
        add(OK, "Phone messages", "a test message was sent; check your phone")
    else:
        add(NOTE, "Phone messages", "ntfy.sh did not accept the test message")


def past_work(exp, add) -> None:
    base = config.DATA_DIR / "experiments" / "exp2c"
    have = len([p for p in (base / "runs").glob("exp2c_cite_v*.sqlite")
                if ".crashed" not in p.name])
    add(OK if have >= 5 else NOTE, "Earlier runs",
        f"{have} ledgers of the earlier cohorts found; they are reported "
        "beside the new cohort" + ("" if have >= 5 else ". The five pilot "
                                   "ledgers are missing in "
                                   "data/experiments/exp2c/runs"))
    st = exp.status()
    if st["frozen"]:
        add(OK, "Progress", f"{st['run']} of {st['listed']} papers run, "
            f"{st['certified']} certified")


def check(exp=None, echo=print) -> bool:
    """-> True if nothing has to be fixed."""
    exp = exp or exp2d.Experiment()
    results = []

    def add(level, name, text):
        results.append(level)
        echo(f"  {level:4s}  {name:15s} {text}")

    echo("Checking this machine for Experiment 2-D ...")
    hardware(exp, add)
    services(exp, add)
    down, read = oracle(exp, add)
    past_work(exp, add)
    messages(exp, add)
    st = exp.status()
    left = max(0, max(st["listed"], exp.P["cohort_size"]) - st["run"])
    runs_h = left * MIN_PER_RUN / 60 / exp.workers
    echo(f"\n  Time: about {max(down, read) + 2 * (not st['frozen'] or exp.extension_due()):.0f} h "
         f"to build the answer key, then up to {runs_h:.0f} h of agent runs "
         f"({left} papers, {exp.workers} at a time)"
         " if OpenAlex usage does not run out.")
    n = results.count(FIX)
    echo("\n  Ready." if not n else
         f"\n  {n} thing{'s' * (n > 1)} to fix first (marked FIX above).")
    return n == 0


if __name__ == "__main__":
    sys.exit(0 if check() else 1)
