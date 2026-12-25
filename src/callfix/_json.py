"""Read JSON the way models write it, and notice when it was cut off."""

from __future__ import annotations

import json
import re
from typing import Any


class Unreadable(ValueError):
    """The text isn't JSON, and there is more than one way to read it."""


class CutOff(Unreadable):
    """The text stops before the JSON is complete."""


_WORDS = {"true": True, "false": False, "null": None, "True": True, "False": False, "None": None}
_NUMBER = re.compile(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?(?![\w.])")
_WORD = re.compile(r"[A-Za-z_$][\w$-]*")
_SPACE = re.compile(r"(?:\s+|//[^\n]*(?:\n|$)|/\*.*?\*/)*", re.DOTALL)
_ESCAPES = {'"': '"', "'": "'", "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
_FENCE = re.compile(r"\s*```[\w-]*[ \t]*\n")
_TAIL = re.compile(r"(?:\s|[}\].;]|```|</?[\w|]+>)*")
_DEEPEST = 100


def read(text: str) -> tuple[Any, bool]:
    """Return the value in the text, and whether the text had to be repaired."""
    try:
        return json.loads(text), False
    except (ValueError, RecursionError):
        pass
    fence = _FENCE.match(text)
    reader = _Reader(text, fence.end() if fence else 0)
    values = [reader.value()]
    while not reader.finished():
        if reader.peek() not in "{[":
            raise Unreadable("there is more text after it")
        values.append(reader.value())
    # Some models send the same arguments twice, or an empty object first.
    full = [v for v in values if v != {}] or values[:1]
    if any(v != full[0] for v in full):
        raise Unreadable("it holds more than one set of arguments; make a separate call for each")
    return full[0], True


def read_all(text: str) -> list[Any]:
    """Return every value in a text that holds nothing but JSON values, one after another."""
    reader = _Reader(text, 0)
    values = []
    while True:
        values.append(reader.value())
        if reader.finished():
            return values
        if reader.peek() in ",;":
            reader.at += 1


class _Reader:
    def __init__(self, text: str, at: int) -> None:
        self.text = text
        self.at = at
        self.depth = 0

    def skip(self) -> None:
        match = _SPACE.match(self.text, self.at)
        self.at = match.end() if match else self.at

    def finished(self) -> bool:
        """Whether nothing is left but spaces, comments, closing brackets, a full stop and tags."""
        self.skip()
        return bool(_TAIL.fullmatch(self.text, self.at))

    def peek(self) -> str:
        self.skip()
        if self.at >= len(self.text):
            raise CutOff("it stops before the end")
        return self.text[self.at]

    def value(self) -> Any:
        char = self.peek()
        if char in "{[":
            self.depth += 1
            if self.depth > _DEEPEST:
                raise Unreadable("it is nested too deeply")
            result = self.object() if char == "{" else self.array()
            self.depth -= 1
            return result
        if char in "\"'":
            return self.string(char)
        if number := _NUMBER.match(self.text, self.at):
            self.at = number.end()
            try:
                return json.loads(number[0])
            except ValueError:  # Python stops at 4,300 digits.
                raise Unreadable("it has a number that is too long") from None
        if word := _WORD.match(self.text, self.at):
            if word[0] in _WORDS:
                self.at = word.end()
                return _WORDS[word[0]]
            if word.end() == len(self.text) and any(w.startswith(word[0]) for w in _WORDS):
                raise CutOff("it stops before the end")
        elif self.text[self.at :] == "-":
            raise CutOff("it stops before the end")
        raise Unreadable(f"it can't be read at {self.text[self.at : self.at + 20]!r}")

    def object(self) -> dict[str, Any]:
        self.at += 1
        result: dict[str, Any] = {}
        while (char := self.peek()) != "}":
            if char in "\"'":
                key = self.string(char)
            elif word := _WORD.match(self.text, self.at):
                key = word[0]
                self.at = word.end()
            else:
                raise Unreadable(f"it can't be read at {self.text[self.at : self.at + 20]!r}")
            if self.peek() != ":":
                raise Unreadable(f"there is no colon after {key!r}")
            self.at += 1
            value = self.value()
            if key in result and result[key] != value:
                raise Unreadable(f"it gives {key!r} twice, with different values")
            result[key] = value
            self.comma("}")
        self.at += 1
        return result

    def array(self) -> list[Any]:
        self.at += 1
        result = []
        while self.peek() != "]":
            result.append(self.value())
            self.comma("]")
        self.at += 1
        return result

    def comma(self, end: str) -> None:
        char = self.peek()
        if char == ",":
            self.at += 1
        elif char != end:
            raise Unreadable(f"a comma or a bracket is missing before {self.text[self.at : self.at + 20]!r}")

    def string(self, quote: str) -> str:
        text, at, out = self.text, self.at + 1, []
        control = unknown = False
        while True:
            if at >= len(text):
                raise CutOff("it stops in the middle of a text")
            char = text[at]
            if char == quote:
                break
            if char != "\\":
                out.append(char)
                at += 1
                continue
            escape = text[at + 1 : at + 2]
            if not escape:
                raise CutOff("it stops in the middle of a text")
            if escape == "u":
                code = text[at + 2 : at + 6]
                if len(code) < 4:
                    raise CutOff("it stops in the middle of a text")
                if re.fullmatch(r"[0-9a-fA-F]{4}", code):
                    out.append(chr(int(code, 16)))
                    at += 6
                    continue
            # An unknown escape is usually a pattern such as \d or a Windows path: keep it as written.
            control = control or escape in "bfnrt"
            unknown = unknown or escape not in _ESCAPES
            out.append(_ESCAPES.get(escape, "\\" + escape))
            at += 2
        if control and unknown:  # In C:\Users\new, \n could be a new line or the start of a folder's name.
            raise Unreadable("every backslash in a text has to be written twice")
        self.at = at + 1
        self.skip()
        if self.at < len(text) and text[self.at] not in ",:}]`":
            raise Unreadable(f"a quote inside a text needs a backslash, before {text[self.at : self.at + 20]!r}")
        joined = "".join(out)
        # Two halves of one character, written as \ud83d\ude00, have to be joined up.
        return joined.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
