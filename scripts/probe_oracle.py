"""Diagnose one oracle download: print every request the driver makes.

    python scripts/probe_oracle.py 10.1186/gb-2013-14-4-r36

Reads nothing from and writes nothing to the experiment. Safe to run at
any time: it does not count as a selection attempt."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from webaggs import config                          # noqa: E402,F401 (loads .env)
from webaggs.oracle_opencitations import (OpenCitationsDriver,  # noqa: E402
                                          OracleError)


def main() -> None:
    doi = sys.argv[1] if len(sys.argv) > 1 else "10.1186/gb-2013-14-4-r36"
    drv = OpenCitationsDriver(attempts=1)
    t0 = time.time()
    drv.trace = lambda m: print(f"  [{time.time() - t0:6.1f}s] {m}")
    try:
        rows, rep = drv.citers(doi, "2023-12-31")
        print(f"OK: {len(rows)} citers at the cutoff, report {rep}")
    except OracleError as e:
        print(f"FAILED: {str(e)[:300]}")


if __name__ == "__main__":
    main()
