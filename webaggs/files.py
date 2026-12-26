"""File operations that wait when Windows says "access denied".

Windows refuses to replace or delete a file while any other program has it
open. Virus scanners, search indexers and editors open every new file for a
moment, so in a run of several days this is certain to happen. It is no
fault of the experiment and is over in seconds: wait, then try again.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

PATIENCE_S = 180.0          # a scanner needs seconds; a real problem stays


def firmly(op, *args, seconds: float | None = None, **kw):
    """Call op(*args). On PermissionError retry for up to `seconds`, then
    let the error out: by then the file is really locked or protected."""
    left = PATIENCE_S if seconds is None else seconds
    pause = 0.05
    while True:
        try:
            return op(*args, **kw)
        except PermissionError:
            if left <= 0:
                raise
            time.sleep(min(pause, left))
            left -= pause
            pause = min(pause * 1.6, 5.0)


def swap(tmp, dest, *, seconds: float | None = None) -> None:
    """Put the finished file tmp in the place of dest, in one step."""
    firmly(os.replace, tmp, dest, seconds=seconds)


def remove(path, *, missing_ok: bool = False) -> None:
    firmly(Path(path).unlink, missing_ok=missing_ok)
