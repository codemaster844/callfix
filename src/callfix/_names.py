"""Decide when two names mean the same thing."""

from __future__ import annotations

import re
from collections.abc import Iterable

# Names that mean the same argument. A model often picks another one from the same row.
_SAME = [
    {"path", "file", "filename", "filepath"},
    {"query", "q", "search", "searchquery", "searchterm", "searchtext"},
    {"url", "uri", "link", "href"},
    {"command", "cmd", "shellcommand"},
    {"content", "contents", "text", "filecontent", "filecontents"},
    {"message", "msg"},
    {"city", "cityname", "location", "place"},
    {"limit", "maxresults", "numresults", "topk", "count"},
    {"language", "lang"},
    {"directory", "dir", "folder"},
    {"recipient", "to"},
]
# Words that say what kind of value it is, and not which one.
_FILLER = {"name", "value", "string", "str", "text", "param", "arg", "input"}

# No name is longer than this. It keeps nonsense from a model quick to turn down.
LONGEST = 200


def plain(name: str) -> str:
    """The name without case and separators: getWeather, get-weather and get_weather are the same.

    A separator between two digits stays, so 1.0 is never 10."""
    return re.sub(r"(?<=\d)([\s_.-]+)(?=\d)|[\s_.-]+(?=\w)", lambda m: m[1] or "", name.strip().strip("_- ")).lower()


def words(name: str) -> set[str]:
    return {w.lower() for w in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", name)}


def same_meaning(given: str, known: str) -> bool:
    a, b = plain(given), plain(known)
    if a == b or any(a in row and b in row for row in _SAME):
        return True
    a_words, b_words = words(given), words(known)
    smaller, larger = sorted((a_words, b_words), key=len)
    return bool(smaller - _FILLER) and smaller < larger and larger - smaller <= _FILLER


def only_match(given: str, known: Iterable[str]) -> str | None:
    """The one known name that means the same, or None if there are none or several."""
    names = list(known) if len(given) <= LONGEST else []
    found = [n for n in names if plain(n) == plain(given)] or [n for n in names if same_meaning(given, n)]
    return found[0] if len(found) == 1 else None
