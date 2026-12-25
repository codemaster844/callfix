"""What this program uses of callfix, kept until it ends. Only if the person turned usage counts on, see _usage.py."""

from __future__ import annotations

import atexit
import os
from collections import Counter

_counts: Counter[str] | None = None
_process: int | None = None  # the one that was asked about: a forked copy of a program counts for itself


def add(*names: str) -> None:
    if _on() and _counts is not None:
        _counts.update(names)


def mark(name: str) -> None:
    """Count something once for each program, however often it happens."""
    if name and _on() and _counts is not None:
        _counts[name] = 1


def _on() -> bool:
    global _counts, _process
    if _process != os.getpid():
        _process, _counts = os.getpid(), None
        try:
            from . import _usage

            _usage.send_if_due()
            if _usage._agreed() is not None:
                _counts = Counter()
                atexit.register(_finish)
        except Exception:  # noqa: S110  Counting may never get in the way of the program.
            pass
    return _counts is not None


def _finish() -> None:
    global _counts
    taken, _counts = _counts, None
    if taken and _process == os.getpid():
        from . import _usage

        _usage.count({**taken, "runs": 1})
