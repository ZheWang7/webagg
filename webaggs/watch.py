"""Running for days without a person watching: messages, a log, a lock,
and keeping the machine awake. No experiment logic lives here.

Three ways to reach the user, each optional and none able to stop a run:
  * the log file (always);
  * a desktop notification on this machine;
  * a push message to a phone through ntfy.sh, if NTFY_TOPIC is set in
    .env. A topic works like a public mailbox whose address is hard to
    guess, so messages carry progress only: no keys, no results.
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import requests

LEVELS = ("info", "good", "alert")


class Notifier:
    """say() = log only. tell() = log + desktop + phone.
    An identical tell(key=...) is sent at most once per `repeat_hours`."""

    def __init__(self, log_path: Path, *, topic: str | None = None,
                 desktop: bool = True, echo=print, client=requests,
                 repeat_hours: float = 12.0):
        self.path = Path(log_path)
        self.topic = topic if topic is not None \
            else os.environ.get("NTFY_TOPIC", "").strip()
        self.desktop, self.echo, self.client = desktop, echo, client
        self.repeat = repeat_hours * 3600
        self._sent: dict[str, float] = {}
        self._lock = threading.Lock()

    def say(self, text: str) -> None:
        stamp = time.strftime("%m-%d %H:%M")
        with self._lock:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {text}\n")
            except OSError:
                pass                             # a log must never stop a run
            if self.echo:
                self.echo(f"[{stamp}] {text}")

    def tell(self, text: str, *, level: str = "info", key: str | None = None
             ) -> bool:
        """-> True if it was sent (False: said recently, or no channel)."""
        key = key or text
        now = time.time()
        if now - self._sent.get(key, -1e18) < self.repeat:
            return False
        self._sent[key] = now
        self.say(("!! " if level == "alert" else "") + text)
        ok = False
        if self.topic:
            ok = self._phone(text, level)
        if self.desktop:
            ok = _desktop(text, level) or ok
        return ok

    def cleared(self, key: str) -> None:
        """The problem is over: a new occurrence is news again."""
        self._sent.pop(key, None)

    def _phone(self, text: str, level: str) -> bool:
        try:
            r = self.client.post(
                f"https://ntfy.sh/{self.topic}", data=text.encode("utf-8"),
                headers={"Title": {"alert": "WebAgg needs you",
                                   "good": "WebAgg finished a stage"}.get(
                                       level, "WebAgg progress"),
                         "Priority": "high" if level == "alert" else "default",
                         "Tags": {"alert": "warning",
                                  "good": "white_check_mark"}.get(
                                      level, "hourglass")},
                timeout=15)
            return r.status_code == 200
        except requests.RequestException:
            return False


def _desktop(text: str, level: str) -> bool:
    """A desktop bubble. The text travels in an environment variable, never
    inside the command, so its content cannot be run as code."""
    env = {**os.environ, "WEBAGG_MSG": text[:240],
           "WEBAGG_ICON": "Warning" if level == "alert" else "Info"}
    if sys.platform == "win32":
        script = (
            "Add-Type -AssemblyName System.Windows.Forms,System.Drawing;"
            "$n=New-Object System.Windows.Forms.NotifyIcon;"
            "$n.Icon=[System.Drawing.SystemIcons]::Information;"
            "$n.Visible=$true;"
            "$n.ShowBalloonTip(15000,'WebAgg',$env:WEBAGG_MSG,"
            "[System.Windows.Forms.ToolTipIcon]$env:WEBAGG_ICON);"
            "Start-Sleep 16;$n.Dispose()")
        cmd, extra = (["powershell", "-NoProfile", "-WindowStyle", "Hidden",
                       "-Command", script], {"creationflags": 0x08000000})
    elif sys.platform == "darwin":
        cmd, extra = (["osascript", "-e", 'display notification (system '
                       'attribute "WEBAGG_MSG") with title "WebAgg"'], {})
    else:
        return False
    try:
        subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         **extra)
        return True
    except OSError:
        return False


@contextmanager
def keep_awake():
    """Ask the operating system not to sleep while the block runs (the
    screen may still turn off). Closing a laptop lid still sleeps it."""
    child = None
    if sys.platform == "win32":
        import ctypes
        # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    elif sys.platform == "darwin":
        try:
            child = subprocess.Popen(["caffeinate", "-i", "-w",
                                      str(os.getpid())])
        except OSError:
            child = None
    try:
        yield
    finally:
        if sys.platform == "win32":
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        if child is not None:
            child.terminate()


class AlreadyRunning(RuntimeError):
    pass


@contextmanager
def single_instance(path: Path):
    """Two copies of the experiment would write the same ledgers. The
    operating system releases this lock when the process ends, however it
    ends, so a crash never leaves a stale lock."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a+")
    try:
        try:
            if sys.platform == "win32":
                import msvcrt
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            raise AlreadyRunning(
                "The experiment is already running in another notebook or "
                "terminal. Close that one first.") from e
        yield
    finally:
        f.close()


def exit_with_parent() -> None:
    """For worker processes: end when the notebook that started us is gone.

    Elsewhere: the notebook holds our stdin open, and the pipe closes when
    it dies. Windows: wait on the notebook's process itself, because a
    thread that sits in a pipe read there can block the rest of the
    process, and our direct parent is only the virtual environment's
    launcher."""
    def watch_pipe():
        try:
            while sys.stdin.buffer.read(1):
                pass
        finally:
            os._exit(3)

    def watch_process(pid: int):
        import ctypes
        k = ctypes.WinDLL("kernel32")
        k.OpenProcess.restype = ctypes.c_void_p
        k.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        h = k.OpenProcess(0x00100000, False, pid)      # SYNCHRONIZE
        if h:
            k.WaitForSingleObject(h, 0xFFFFFFFF)       # until it ends
            os._exit(3)

    pid = os.environ.get("WEBAGG_PARENT_PID", "")
    if sys.platform != "win32":
        job, args = watch_pipe, ()
    elif pid.isdigit():
        job, args = watch_process, (int(pid),)
    else:
        return
    threading.Thread(target=job, args=args, daemon=True).start()
