"""What this program uses of callfix. Only if the person turned usage counts on, see _usage.py."""

from __future__ import annotations

import atexit
import os
from collections import Counter

_new: Counter[str] | None = None  # counted, but not written yet. None: usage counts are off.
_written: Counter[str] = Counter()
_process: int | None = None  # the one that was asked about: a forked copy of a program counts for itself


def add(*names: str) -> None:
    if not _on() or _new is None:
        return
    _new.update(names)
    from . import _usage

    # A program can make thousands of calls, or be killed at any time. So write a count as soon as it isn't
    # zero, and again each time it has doubled. The rest is written once a day, and when the program ends.
    due = _usage.daily()
    if due or any(_new[name] > _written[name] for name in names):
        _write()
    if due:
        _usage.send_if_due()


def mark(name: str) -> None:
    """Count something once for each program, however often it happens."""
    if name and _on() and not _written[name]:
        add(name)


def _on() -> bool:
    global _new, _process
    if _process != os.getpid():
        _process, _new = os.getpid(), None
        try:
            from . import _usage

            _usage.send_if_due()
            if _usage._agreed() is not None:
                _written.clear()
                _new = Counter(["runs"])
                atexit.register(_write)
        except Exception:  # noqa: S110  Counting may never get in the way of the program.
            pass
    return _new is not None


def _write() -> None:
    global _new
    if _new and _process == os.getpid():
        from . import _usage

        counts, _new = _new, Counter()
        _written.update(counts)
        _usage.count(counts)
