"""Counts which features get used. Off until a person says yes to `callfix usage on`.

What that yes covers:
- Only the names in COUNTS with whole numbers, and what report() adds. No ID, and no text from the program.
- While it's off, nothing is stored. Turning it off deletes what was stored.
- One ADDRESS. If a later version has another one, nothing is sent until the person says yes again.
- At most one report a week, so the number of reports shows how many computers use the package.

To use it in another package, copy this file and change PACKAGE and COUNTS. Call count() as soon as something is
used, because a server that is stopped by a signal never reaches its end, and again at the end for what came later.
Call send_if_due() when a run starts, and also whenever daily() says so, because a server can run for months. When a run
has several processes, count each feature in one of them only. command() is for `<package> usage`.
"""

from __future__ import annotations

import atexit
import contextlib
import json
import os
import sys
import threading
import time
from collections import Counter
from collections.abc import Mapping
from datetime import date
from pathlib import Path

PACKAGE = "callfix"
ADDRESS = ""  # where reports go. Empty: there is no such place yet, so nothing can be sent.
COUNTS = {
    "runs": "programs that used callfix",
    "calls": "tool calls that a model made",
    "repaired": "of those, repaired",
    "cut_off": "of those, not run because they were cut off",
    "unknown_tool": "of those, not run because there is no such tool",
    "sent_back": "of those, not run because of another problem",
    "tool_failed": "tools that ran and failed",
    "whole_answer": "programs that used run_tools",
    "stream": "programs that passed a streamed answer",
    "in_text": "programs that looked for calls in the text of an answer",
    "schemas": "programs that passed tool descriptions",
    "describe": "programs that used describe",
    "schemas_for": "programs that used schemas_for",
    "anthropic": "programs that used the Anthropic format",
    "chat": "programs that used the OpenAI chat format",
    "responses": "programs that used the OpenAI Responses format",
    "gemini": "programs that used the Gemini format",
    "ollama": "programs that used the Ollama format",
}
_MAX_BYTES = 1_000_000
# On Windows, threads that add a line at the same time can damage each other's. Elsewhere a line goes in whole, and a
# lock could stay locked for ever in a forked process.
_adding = contextlib.nullcontext() if hasattr(os, "fork") else threading.Lock()
_looked = time.monotonic()  # when daily() last said yes


def _folder() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / PACKAGE / "usage"


def _blocked() -> str:
    """The environment variable that keeps usage counts off, if there is one."""
    return next((v for v in ("DO_NOT_TRACK", "CI") if os.environ.get(v, "").lower() not in ("", "0", "false")), "")


def _agreed() -> str | None:
    """The address the person said yes to ("" if there was none), or None while it's off."""
    try:
        return None if _blocked() else (_folder() / "agreed").read_text("utf-8")
    except (OSError, ValueError, RuntimeError):  # not there, damaged, or no home folder: that's not a yes
        return None


def _read(path: Path) -> tuple[date | None, Counter[str]]:
    """The day of the oldest run in a file of counts, and the totals."""
    first, totals = None, Counter[str]()
    for line in path.read_text("utf-8", errors="replace").splitlines():
        try:
            run = json.loads(line)
            day, counts = date.fromisoformat(run["day"]), {k: int(run["counts"][k]) for k in COUNTS if k in run["counts"]}
        except (ValueError, KeyError, TypeError, OverflowError):
            continue  # a damaged line
        first = min(first or day, day)
        totals.update(counts)
    return first, totals


def report(totals: Mapping[str, int]) -> dict[str, object]:
    """Everything a report holds."""
    import platform  # these are slow to load, so only when they are needed
    from importlib import metadata

    try:
        version = metadata.version(PACKAGE)
    except metadata.PackageNotFoundError:
        version = "unknown"
    return {"package": PACKAGE, "version": version, "python": "{}.{}".format(*sys.version_info), "system": platform.system(), "counts": dict(totals)}


def count(run: Mapping[str, int]) -> None:
    """Add to the counts, if they are on. Give each thing once. Never raises."""
    try:
        counts = {k: int(run[k]) for k in COUNTS if run.get(k)}
        path = _folder() / "counts"
        if not counts or _agreed() is None or (path.exists() and path.stat().st_size > _MAX_BYTES):
            return
        # Always a new line, never a rewrite: with several programs at once, a rewrite can bring back counts that were already sent.
        with _adding, open(path, "a", encoding="utf-8") as f:  # fails if the folder is gone, which means it was just turned off
            f.write(json.dumps({"day": date.today().isoformat(), "counts": counts}) + "\n")
    except Exception:
        pass


def daily() -> bool:
    """True once a day in a program that goes on for long. Then it's time to count what is new and to call send_if_due()."""
    global _looked
    now = time.monotonic()
    if now - _looked < 86400:
        return False
    _looked = now
    return True


def is_on() -> bool:
    return _agreed() is not None


def send_if_due() -> None:
    """Send the counts if the last report was a week ago. Returns at once. Never raises."""
    if ADDRESS and _agreed() == ADDRESS:
        sending = threading.Thread(target=_send, daemon=True)
        sending.start()
        atexit.register(sending.join, 2)  # a short program would end before the report is out


def _send() -> None:
    import socket
    import urllib.error
    import urllib.request

    try:
        path, today = _folder() / "counts", date.today()
        first, _ = _read(path)
        if first is None or (today - first).days < 7:
            return
        # Only one program can take the file, so nothing is sent twice. Each uses a name of its own, because on Windows two
        # that rename it at the same moment can both succeed. The first one then finds its file gone, and stops. The random
        # part is for containers that share a home folder, and for numbers that are used again after a crash.
        os.utime(path)
        taken = path.replace(path.with_name(f"sending-{os.getpid()}-{threading.get_ident()}-{os.urandom(8).hex()}"))
        # A program that crashed right here left its file. It was never sent, and never will be. Only old ones are dropped,
        # so never the file of a program that is busy right now: that one was touched just before it was taken.
        for left in path.parent.glob("sending*"):
            with contextlib.suppress(OSError):  # gone just now, or it can't be deleted: that must not cost this report
                if left != taken and time.time() - left.stat().st_mtime > 86_400:
                    left.unlink()
        _, totals = _read(taken)
        lines = taken.read_bytes()
        taken.unlink()  # fails if it is gone: then another program sends it
        if _agreed() != ADDRESS or date.today() != today:
            return  # turned off just now, or the computer slept: drop these
        body = json.dumps(report(totals)).encode()
        try:
            urllib.request.urlopen(urllib.request.Request(ADDRESS, body, {"content-type": "application/json", "user-agent": PACKAGE}), timeout=5).close()
        except urllib.error.URLError as e:
            # Offline, so it certainly didn't leave: keep the counts. After any other failure it may have arrived, and
            # sending it again could count a run twice, so those are dropped.
            if isinstance(e.reason, (socket.gaierror, ConnectionRefusedError)) and _agreed() == ADDRESS and date.today() == today:
                with _adding, open(path, "ab") as f:
                    f.write(lines)
    except Exception:
        pass


def _delete() -> bool:
    folder = _folder()

    def ours() -> list[Path]:
        return [p for p in (folder / "agreed", folder / "counts", *folder.glob("sending*")) if p.exists()]

    for wait in (0, 0.05, 0.2):  # another program may be adding its line right now
        time.sleep(wait)
        try:
            for path in ours():
                path.unlink(missing_ok=True)
            folder.rmdir()
            return True
        except FileNotFoundError:
            return True
        except OSError:
            continue
    return not ours()


def _what() -> str:
    names = "\n".join(f"  {k:<14} {v}" for k, v in COUNTS.items())
    where = (
        f"At most once a week, a report goes to {ADDRESS}. Like any web request, it shows that server your internet address."
        if ADDRESS
        else f"There is nowhere to send reports yet, so the counts stay on this computer, in {_folder()}. If a later version can send them, it won't until you say yes again."
    )
    return f"What {PACKAGE} counts:\n{names}\n\nA report also has the versions of {PACKAGE} and Python, and the system, such as Windows. It never has prompts, answers, code, keys, file names, model names or an ID.\n\n{where}\n"


def _someone_is_there() -> bool:
    """A person can see the question and type an answer. When output is captured nobody sees it, and input() would wait for ever."""
    try:
        os.get_terminal_size(sys.stdout.fileno())  # isatty() isn't enough: Windows calls NUL a terminal
        return sys.stdin.isatty()
    except (AttributeError, OSError, ValueError):
        return False


def command(args: list[str]) -> int:
    """`<package> usage [on|off]`"""
    agreed, blocked = _agreed(), _blocked()
    if args == ["off"]:
        if not _delete():
            print(f"Couldn't delete everything in {_folder()}. Close programs that use {PACKAGE} and try again, or delete that folder yourself.")
            return 1
        print("Usage counts are off, and the stored ones are deleted.")
    elif args == ["on"]:
        print(_what())
        if blocked:
            print(f"They stay off, because {blocked} is set.")
            return 1
        if not _someone_is_there():
            print(f"This needs your own yes. Run `{PACKAGE} usage on` yourself, in a terminal.")
            return 1
        try:
            yes = input("Turn usage counts on? [y/N] ").strip().lower() in ("y", "yes")
        except EOFError:  # nobody is there. Windows calls an empty stdin a terminal, so this isn't always caught above.
            print(f"\nNobody answered, so nothing changed. Run `{PACKAGE} usage on` yourself, in a terminal.")
            return 1
        if not yes:
            print("Nothing changed.")
            return 0
        _delete()
        _folder().mkdir(parents=True, exist_ok=True)
        (_folder() / "agreed").write_text(ADDRESS, "utf-8")
        print(f"Usage counts are on. Thank you! Turn them off at any time with `{PACKAGE} usage off`.")
    elif args:
        print(f"Use `{PACKAGE} usage`, `{PACKAGE} usage on` or `{PACKAGE} usage off`.", file=sys.stderr)
        return 2
    elif agreed is None:
        print(f"Usage counts are off{f', because {blocked} is set' if blocked else ''}. Nothing is stored or sent.\n\n{_what()}\nTurn them on with `{PACKAGE} usage on`.")
    else:
        path = _folder() / "counts"
        totals = _read(path)[1] if path.exists() else {}
        state = "they stay on this computer" if not ADDRESS else "reports are sent" if agreed == ADDRESS else f"nothing is sent until you run `{PACKAGE} usage on` again, because the address is new"
        print(f"Usage counts are on, and {state}. The next report would be exactly this:\n\n{json.dumps(report(totals), indent=2)}\n\nTurn them off with `{PACKAGE} usage off`.")
    return 0
