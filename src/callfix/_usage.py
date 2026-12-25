"""Counts which features get used. Off until a person says yes to `callfix usage on`.

What that yes covers:
- Only the names in COUNTS with whole numbers, and what report() adds. No ID, and no text from the program.
- While it's off, nothing is stored. Turning it off deletes what was stored.
- One ADDRESS. If a later version has another one, nothing is sent until the person says yes again.
- At most one report a week, so the number of reports shows how many computers use the package.

The code is shared with babysit, where only PACKAGE and COUNTS differ. A run is one program, see _tally.py.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import threading
import urllib.request
from collections import Counter
from collections.abc import Mapping
from datetime import date
from importlib import metadata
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
    "in_text": "programs that looked for calls in the text of an answer",
    "schemas": "programs that passed tool descriptions",
    "anthropic": "programs that used the Anthropic format",
    "chat": "programs that used the OpenAI chat format",
    "responses": "programs that used the OpenAI Responses format",
    "gemini": "programs that used the Gemini format",
    "ollama": "programs that used the Ollama format",
}
_MAX_BYTES = 1_000_000


def _folder() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / PACKAGE / "usage"


def _blocked() -> str:
    """The environment variable that keeps usage counts off, if there is one."""
    return next((v for v in ("DO_NOT_TRACK", "CI") if os.environ.get(v, "").lower() not in ("", "0", "false")), "")


def _agreed() -> str | None:
    """The address the person said yes to ("" if there was none), or None while it's off."""
    try:
        return None if _blocked() else (_folder() / "agreed").read_text("utf-8")
    except OSError:
        return None


def _read(path: Path) -> tuple[date | None, Counter[str]]:
    """The day of the first run in a file of counts, and the totals."""
    first, totals = None, Counter[str]()
    for line in path.read_text("utf-8").splitlines():
        try:
            run = json.loads(line)
            first = first or date.fromisoformat(run["day"])
            totals.update({k: int(run["counts"][k]) for k in COUNTS if k in run["counts"]})
        except (ValueError, KeyError, TypeError):
            continue
    return first, totals


def report(totals: Mapping[str, int]) -> dict[str, object]:
    """Everything a report holds."""
    try:
        version = metadata.version(PACKAGE)
    except metadata.PackageNotFoundError:
        version = "unknown"
    return {"package": PACKAGE, "version": version, "python": "{}.{}".format(*sys.version_info), "system": platform.system(), "counts": dict(totals)}


def count(run: Mapping[str, int]) -> None:
    """Add one run to the counts, if they are on. Never raises."""
    try:
        counts = {k: int(run[k]) for k in COUNTS if run.get(k)}
        path = _folder() / "counts"
        if not counts or _agreed() is None or (path.exists() and path.stat().st_size > _MAX_BYTES):
            return
        # One line for each run, never a rewrite: with several programs at once, a rewrite can bring back counts that were already sent.
        with open(path, "a", encoding="utf-8") as f:  # fails if the folder is gone, which means it was just turned off
            f.write(json.dumps({"day": date.today().isoformat(), "counts": counts}) + "\n")
    except Exception:
        pass


def send_if_due() -> None:
    """Send the counts if the last report was a week ago. Returns at once. Never raises."""
    if ADDRESS and _agreed() == ADDRESS:
        threading.Thread(target=_send, daemon=True).start()


def _send() -> None:
    try:
        path, today = _folder() / "counts", date.today()
        first, _ = _read(path)
        if first is None or (today - first).days < 7:
            return
        taken = path.replace(path.with_name("sending"))  # only one program can do this, so nothing is sent twice
        _, totals = _read(taken)
        taken.unlink()
        if _agreed() != ADDRESS or date.today() != today:
            return  # turned off just now, or the computer slept: drop these
        body = json.dumps(report(totals)).encode()
        urllib.request.urlopen(urllib.request.Request(ADDRESS, body, {"content-type": "application/json", "user-agent": PACKAGE}), timeout=5).close()
    except Exception:
        pass


def _delete() -> None:
    folder = _folder()
    for _ in range(5):  # another program may be adding its line right now
        for name in ("agreed", "counts", "sending"):
            (folder / name).unlink(missing_ok=True)
        try:
            return folder.rmdir()
        except FileNotFoundError:
            return None
        except OSError:
            continue


def _what() -> str:
    names = "\n".join(f"  {k:<14} {v}" for k, v in COUNTS.items())
    where = (
        f"At most once a week, a report goes to {ADDRESS}. Like any web request, it shows that server your internet address."
        if ADDRESS
        else f"There is nowhere to send reports yet, so the counts stay on this computer, in {_folder()}. If a later version can send them, it won't until you say yes again."
    )
    return f"What {PACKAGE} counts:\n{names}\n\nA report also has the versions of {PACKAGE} and Python, and the system, such as Windows. It never has prompts, answers, code, keys, file names, model names or an ID.\n\n{where}\n"


def command(args: list[str]) -> int:
    """`<package> usage [on|off]`"""
    agreed, blocked = _agreed(), _blocked()
    if args == ["off"]:
        _delete()
        print("Usage counts are off, and the stored ones are deleted.")
    elif args == ["on"]:
        print(_what())
        if blocked:
            print(f"They stay off, because {blocked} is set.")
            return 1
        if not (sys.stdin and sys.stdin.isatty()):
            print(f"This needs your own yes. Run `{PACKAGE} usage on` yourself, in a terminal.")
            return 1
        try:
            yes = input("Turn usage counts on? [y/N] ").strip().lower() in ("y", "yes")
        except EOFError:
            yes = False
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
        print(
            f"Usage counts are off{f', because {blocked} is set' if blocked else ''}. Nothing is stored or sent.\n\n{_what()}\nTurn them on with `{PACKAGE} usage on`."
        )
    else:
        path = _folder() / "counts"
        totals = _read(path)[1] if path.exists() else {}
        state = (
            "they stay on this computer"
            if not ADDRESS
            else "reports are sent"
            if agreed == ADDRESS
            else f"nothing is sent until you run `{PACKAGE} usage on` again, because the address is new"
        )
        print(
            f"Usage counts are on, and {state}. The next report would be exactly this:\n\n{json.dumps(report(totals), indent=2)}\n\nTurn them off with `{PACKAGE} usage off`."
        )
    return 0
