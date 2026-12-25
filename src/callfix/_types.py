"""Fit a value a model sent to a type hint, changing it only when there is one way to read it."""

from __future__ import annotations

import dataclasses
import datetime as dt
import decimal
import enum
import functools
import inspect
import math
import pathlib
import re
import types
import typing
import uuid
from collections import abc
from typing import Any, Literal, NamedTuple, Union

from ._json import Unreadable, read
from ._names import LONGEST, only_match, plain

_LISTS = {list, tuple, set, frozenset, abc.Sequence, abc.MutableSequence, abc.Iterable, abc.Collection, abc.Set}
_DICTS = {dict, abc.Mapping, abc.MutableMapping}
_WHOLE = re.compile(r"[+-]?\d+(\.0+)?")
_NUMBER = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")
_YES = {"true": True, "false": False, "yes": True, "no": False, "1": True, "0": False}
_NOTHING = {"", "null", "none"}
_WRAPPERS = {"arguments", "args", "parameters", "params", "input", "kwargs", "properties"}
BLANK = "..."
_EXAMPLES = {dt.date: "2026-12-24", dt.datetime: "2026-12-24T18:30:00", dt.time: "18:30:00"}
_WRITTEN = {**_EXAMPLES, uuid.UUID: str(uuid.UUID(int=0)), decimal.Decimal: "12.50"}


class Misfit(Exception):
    """A value can't be fitted. Each problem is a line the model can act on."""

    def __init__(self, *problems: str) -> None:
        super().__init__(*problems)
        self.problems = list(problems)


class Field(NamedTuple):
    name: str
    hint: Any
    required: bool
    default: Any = None


class Shape(type):
    """A dict with known fields, made from a JSON schema."""

    fields: list[Field]
    extra: bool


def show(value: Any, limit: int = 60) -> str:
    try:
        text = repr(value)
    except Exception:
        text = f"a {type(value).__name__}"
    return text if len(text) <= limit else text[: limit - 3] + "..."


def spell(hint: Any, inside: tuple[Any, ...] = ()) -> str:
    """The type hint as short Python, such as list[str] or 'a' | 'b'. A type that is a part of itself is spelled once."""
    hint = _bare(hint)
    if any(hint is one for one in inside):
        return "..."
    inside = (*inside, hint)
    if hint in (Any, inspect.Parameter.empty):
        return "Any"
    if hint in (None, type(None)):
        return "None"
    origin, args = typing.get_origin(hint), typing.get_args(hint)
    if origin in (Union, types.UnionType):
        return " | ".join(spell(a, inside) for a in args)
    if origin is Literal:
        return _options(args)
    if isinstance(hint, type) and origin is None:
        if issubclass(hint, enum.Enum):
            return _options([m.value for m in hint])
        if fields := fields_of(hint):
            return "{" + ", ".join(f"{f.name}{'' if f.required else '?'}: {spell(f.hint, inside)}" for f in fields) + "}"
        return hint.__name__
    name = getattr(origin or hint, "__name__", str(origin or hint))
    return name if not args else f"{name}[{', '.join('...' if a is ... else spell(a, inside) for a in args)}]"


def _options(options: Any) -> str:
    texts = [repr(o) for o in options]
    return " | ".join(texts[:30] + ([f"... ({len(texts)} in all)"] if len(texts) > 30 else []))


def _bare(hint: Any) -> Any:
    """Take off Annotated, Required, NewType, type aliases and the like."""
    while True:
        origin = typing.get_origin(hint)
        if origin in (typing.Annotated, typing.Required, typing.NotRequired, typing.Final):
            hint = typing.get_args(hint)[0]
        elif isinstance(hint, typing.NewType):
            hint = hint.__supertype__
        elif type(hint).__name__ == "TypeAliasType":
            hint = hint.__value__
        elif isinstance(hint, (typing.TypeVar, str)):
            return Any
        else:
            return hint


def hints_of(thing: Any) -> dict[str, Any]:
    while isinstance(thing, functools.partial):
        thing = thing.func
    try:
        return typing.get_type_hints(thing, include_extras=True)
    except Exception:  # A hint that can't be looked up is treated as no hint.
        return {}


def fields_of(kind: Any) -> list[Field] | None:
    """The fields of a TypedDict, dataclass, Pydantic model or JSON schema, or None for anything else."""
    if isinstance(kind, Shape):
        return kind.fields
    if typing.is_typeddict(kind):
        return [Field(n, h, n in kind.__required_keys__) for n, h in hints_of(kind).items()]
    if dataclasses.is_dataclass(kind):
        hints, missing = hints_of(kind), dataclasses.MISSING
        return [
            Field(f.name, hints.get(f.name, Any), f.default is missing and f.default_factory is missing, f.default) for f in dataclasses.fields(kind) if f.init
        ]
    if isinstance(kind, type) and isinstance(model := getattr(kind, "model_fields", None), dict):
        return [Field(f.alias or n, typing.Annotated[f.annotation, f], f.is_required(), f.default) for n, f in model.items()]
    return None


def allows_extra(kind: Any) -> bool:
    """Whether an object of this kind takes fields that it doesn't list."""
    config = getattr(kind, "model_config", None)
    return kind.extra if isinstance(kind, Shape) else isinstance(config, dict) and config.get("extra") == "allow"


def fit_fields(given: dict[str, Any], fields: list[Field], at: str, notes: list[str], extra: bool = False) -> dict[str, Any]:
    """Match names and fit values. All problems are reported together."""
    known = {f.name: f for f in fields}
    given = {str(n): v for n, v in given.items()}
    given = _unwrap(given, known, notes) if not extra else given
    problems: list[str] = []
    found = {n: v for n, v in given.items() if n in known}
    unknown = {n: v for n, v in given.items() if n not in known}
    matches = {n: only_match(n, known) for n in unknown} if not extra else {}
    result: dict[str, Any] = {}
    for name, value in unknown.items():
        match = matches.get(name)
        if extra:
            result[name] = value
        elif match and (match not in found or found[match] == value) and list(matches.values()).count(match) == 1:
            found[match] = value
            notes.append(f"read {at}{name} as {at}{match}")
        elif value is None:
            notes.append(f"left out {at}{name}, which was null and isn't an argument")
        else:
            also = f". Did you mean {at}{match}?" if match and match not in found else ""
            problems.append(f"{at}{name[:LONGEST]} isn't an argument{also}")
    for name, field in known.items():
        if name not in found:
            if field.required:
                kind = spell(field.hint)
                problems.append(f"{at}{name} is missing" + (f"; it should be {kind}" if kind != "Any" else ""))
            continue
        value = found[name]
        if value is None and not field.required and not _takes_none(field.hint):
            if field.default is None:
                result[name] = None
            else:
                notes.append(f"left out {at}{name}, which was null, so its default is used")
            continue
        try:
            result[name] = fit(value, field.hint, at + name, notes)
        except Misfit as misfit:
            problems += misfit.problems
    if problems:
        raise Misfit(*problems)
    return result


def draft_fields(given: dict[str, Any], fields: list[Field], extra: bool = False) -> dict[str, Any]:
    """What the model sent, under the right names, with BLANK for each part that is missing or doesn't fit."""
    known = {f.name: f for f in fields}
    given = {str(n): v for n, v in given.items()}
    given = given if extra else _unwrap(given, known, [])
    result: dict[str, Any] = {}
    for name, value in given.items():
        target = name if name in known or extra else only_match(name, known)
        if target in known:
            if target not in result or name == target:
                result[target] = _draft(value, known[target].hint)
        elif extra:
            result[name] = value
    return result | {f.name: BLANK for f in fields if f.required and f.name not in result}


def _draft(value: Any, hint: Any, depth: int = 0) -> Any:
    try:
        fit(value, hint, "", [])
        return value
    except Misfit:
        hint = _bare(hint)
    if depth > 4:  # A type can be a list of itself.
        return BLANK
    origin, args = typing.get_origin(hint), typing.get_args(hint)
    if origin in (Union, types.UnionType):
        drafts = [_draft(value, a, depth + 1) for a in args if a not in (None, type(None))]
        return BLANK if any(draft is value for draft in drafts) else drafts[0]  # It fits two of them, or none.
    kind = origin or hint
    if kind in _LISTS and not (kind is tuple and args and args[-1] is not ...):
        item = args[0] if args else Any
        return [_draft(v, item) for v in value] if isinstance(value, list) and value else [_draft(None, item, depth + 1)]
    if isinstance(kind, type) and (inside := fields_of(kind)) is not None:
        return draft_fields(value if isinstance(value, dict) else {}, inside, isinstance(kind, Shape) and kind.extra)
    return BLANK


def _unwrap(given: dict[str, Any], known: dict[str, Field], notes: list[str]) -> dict[str, Any]:
    """Take the arguments out of a wrapper such as {"arguments": {...}} or {"type": "object", "properties": {...}}."""
    if any(n in known for n in given):
        return given
    names = [n for n in given if n not in ("type", "required")] if "properties" in given else list(given)
    if len(names) != 1 or names[0] not in _WRAPPERS:
        return given
    inner = given[names[0]]
    if isinstance(inner, str):
        try:
            inner = read(inner)[0]
        except Unreadable:
            return given
    if not isinstance(inner, dict) or (inner and not any(only_match(n, known) for n in inner)):
        return given
    if names[0] == "properties" and any(isinstance(v, dict) and "type" in v for v in inner.values()):
        return given
    notes.append(f"took the arguments out of {names[0]!r}")
    return inner


def _takes_none(hint: Any) -> bool:
    hint = _bare(hint)
    if hint in (Any, None, object, type(None), inspect.Parameter.empty):
        return True
    if typing.get_origin(hint) is Literal:
        return None in typing.get_args(hint)
    return typing.get_origin(hint) in (Union, types.UnionType) and any(_takes_none(a) for a in typing.get_args(hint))


def fit(value: Any, hint: Any, at: str, notes: list[str]) -> Any:
    hint = _bare(hint)
    origin, args = typing.get_origin(hint), typing.get_args(hint)
    kind = origin or hint
    if hint in (Any, object, inspect.Parameter.empty):
        return value
    if origin in (Union, types.UnionType):
        return _fit_union(value, args, at, notes)
    if hint in (None, type(None)):
        if value is None:
            return None
        if isinstance(value, str) and value.strip().lower() in _NOTHING:
            notes.append(f"read {at}={value!r} as null")
            return None
        raise Misfit(f"{at} should be null, but you sent {show(value)}")
    if origin is Literal:
        return _fit_choice(value, {}, list(args), at, notes)
    if not isinstance(kind, type):
        return value
    if issubclass(kind, enum.Enum):
        return kind(_fit_choice(value, {m.name: m.value for m in kind}, [m.value for m in kind], at, notes))
    if value is None:
        raise Misfit(f"{at} is null, but should be {spell(hint)}")
    if kind in (bool, int, float, str):
        return _fit_simple(value, kind, at, notes)
    if kind in _LISTS:
        return _fit_list(value, kind, args, at, notes)
    inside = fields_of(kind)
    if kind in _DICTS or inside is not None:
        return _fit_dict(value, kind, args, inside, at, notes)
    return _fit_written(value, kind, at)


def _fit_simple(value: Any, kind: type, at: str, notes: list[str]) -> Any:
    fixed: Any = None
    if kind is bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (str, int)):
            fixed = _YES.get(_short_text(value).strip().lower())
    elif isinstance(value, bool):
        pass
    elif kind is str:
        if isinstance(value, str):
            return value
        if isinstance(value, int):
            fixed = _short_text(value) or None
    elif isinstance(value, int) or (kind is float and isinstance(value, float)):
        return value
    elif kind is int:
        if isinstance(value, str) and _WHOLE.fullmatch(value.strip()) and len(value) < 1000:
            fixed = int(value.strip().split(".")[0])
        elif isinstance(value, float) and value.is_integer():
            fixed = int(value)
    elif isinstance(value, str) and _NUMBER.fullmatch(value.strip()):
        fixed = float(value)
        if math.isinf(fixed):
            fixed = None
    if fixed is None:
        raise Misfit(f"{at} should be {spell(kind)}, but you sent {show(value)}")
    notes.append(f"changed {at} from {show(value)} to {show(fixed)}")
    return fixed


def _short_text(value: Any) -> str:
    """A text or whole number as text, or nothing if it is too long to be a name or a choice."""
    if isinstance(value, int) and abs(value) < 10**LONGEST:
        return str(value)
    return value if isinstance(value, str) and len(value) <= LONGEST else ""


def _fit_choice(value: Any, names: dict[str, Any], options: list[Any], at: str, notes: list[str]) -> Any:
    for option in options:
        if option == value and isinstance(option, bool) == isinstance(value, bool):
            return option
    if text := _short_text(value):
        wanted = plain(text)
        found = [o for o in options if plain(str(o)) == wanted] or [v for n, v in names.items() if plain(n) == wanted]
        if wanted and len(found) == 1:
            notes.append(f"changed {at} from {value!r} to {found[0]!r}")
            return found[0]
    raise Misfit(f"{at} should be one of {_options(options)}, but you sent {show(value)}")


def _fit_union(value: Any, members: tuple[Any, ...], at: str, notes: list[str]) -> Any:
    results: list[tuple[int, Any, list[str]]] = []
    for member in members:
        tried: list[str] = []
        try:
            fitted = fit(value, member, at, tried)
        except Misfit:
            continue
        # An untouched value is best, then one that only took its Python form, then the fewest repairs.
        cost = 0 if fitted is value else 1 + len(tried)
        results.append((cost, fitted, tried))
    shape = " | ".join(spell(m) for m in members)
    if not results:
        raise Misfit(f"{at} should be {shape}, but you sent {show(value)}")
    cost, best, tried = min(results, key=lambda r: r[0])
    if tried and any(c == cost and (type(r) is bool, r) != (type(best) is bool, best) for c, r, _ in results):
        raise Misfit(f"{at} could be read in more than one way; send {shape}, not {show(value)}")
    notes += tried
    return best


def _fit_list(value: Any, kind: Any, args: tuple[Any, ...], at: str, notes: list[str]) -> Any:
    item = args[0] if args else Any
    pair = kind is tuple and args and args[-1] is not ...
    if isinstance(value, str) and value.strip().startswith("["):
        try:
            value = read(value)[0]
            notes.append(f"read {at} as a list, not as text")
        except Unreadable as problem:
            raise Misfit(f"{at} should be a list, but it is text that can't be read: {problem}") from None
    if not isinstance(value, (list, tuple)):
        # A list in a list is never made from one value. A type can be a list of itself, so that would not end.
        allowed = _not_lists(item)
        item = Union[tuple(allowed)] if allowed else list  # noqa: UP007
        value = [_only_item(value, item, bool(pair) or not allowed, at)]
        notes.append(f"put {at} in a list")
    if pair:
        if len(value) != len(args):
            raise Misfit(f"{at} should have {len(args)} items, but you sent {len(value)}")
        return tuple(fit(v, a, f"{at}[{i}]", notes) for i, (v, a) in enumerate(zip(value, args)))
    fitted, problems = [], []
    for i, v in enumerate(value):
        try:
            fitted.append(fit(v, item, f"{at}[{i}]", notes))
        except Misfit as misfit:
            problems += misfit.problems
    if problems:
        raise Misfit(*problems)
    if kind in (tuple, set, frozenset):
        return kind(fitted)
    return value if all(a is b for a, b in zip(value, fitted)) else fitted


def _only_item(value: Any, item: Any, pair: bool, at: str) -> Any:
    """One value where a list belongs is a list of one, unless it could be several written as one text."""
    several = isinstance(value, str) and (re.search(r"[,;\n]", value) or value.strip().lower() in _NOTHING)
    if not pair and not several and value != {}:
        try:
            fit(value, item, at, [])
            return value
        except Misfit:
            pass
    raise Misfit(f"{at} should be a list such as [...], but you sent {show(value)}")


def _not_lists(hint: Any) -> list[Any]:
    """What the hint allows, other than lists."""
    hint = _bare(hint)
    origin = typing.get_origin(hint)
    if origin in (Union, types.UnionType):
        return [one for member in typing.get_args(hint) for one in _not_lists(member)]
    return [] if (origin or hint) in _LISTS else [hint]


def _fit_dict(value: Any, kind: Any, args: tuple[Any, ...], fields: list[Field] | None, at: str, notes: list[str]) -> Any:
    as_dict = typing.is_typeddict(kind) or isinstance(kind, Shape)
    if fields is not None and not as_dict and isinstance(value, kind):
        return value
    if isinstance(value, str) and value.strip().startswith("{"):
        try:
            value = read(value)[0]
            notes.append(f"read {at} as an object, not as text")
        except Unreadable as problem:
            raise Misfit(f"{at} should be an object, but it is text that can't be read: {problem}") from None
    if not isinstance(value, dict):
        raise Misfit(f"{at} should be an object {{...}}, but you sent {show(value)}")
    if fields is None:
        if not args:
            return value
        fitted = {fit(k, args[0], f"{at} key", []): fit(v, args[1], f"{at}[{k!r}]", notes) for k, v in value.items()}
        same = all(k in value and value[k] is v for k, v in fitted.items())
        return value if same else fitted
    fitted = fit_fields(value, fields, f"{at}.", notes, allows_extra(kind))
    if as_dict:
        return value if fitted.keys() == value.keys() and all(value[k] is v for k, v in fitted.items()) else fitted
    try:
        return kind.model_validate(fitted) if hasattr(kind, "model_validate") else kind(**fitted)
    except Exception as error:
        raise Misfit(f"{at} was refused: {error}") from None


def _fit_written(value: Any, kind: Any, at: str) -> Any:
    """Types that JSON has to write as text, such as dates and paths. Unknown types are left alone."""
    if isinstance(value, kind):
        return value
    try:
        if kind in _EXAMPLES:
            return kind.fromisoformat(value.strip())
        if kind is decimal.Decimal and not isinstance(value, bool):
            return decimal.Decimal(str(value).strip())
        if kind is uuid.UUID:
            return uuid.UUID(value.strip())
        if issubclass(kind, pathlib.PurePath):
            return kind(value)
    except (ValueError, TypeError, AttributeError, ArithmeticError):
        example = _WRITTEN.get(kind, "folder/file.txt")
        raise Misfit(f'{at} should be a {kind.__name__} written like "{example}", but you sent {show(value)}') from None
    return value
