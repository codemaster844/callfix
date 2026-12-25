"""Write the tool descriptions (JSON schemas) that a provider wants, from your functions."""

from __future__ import annotations

import enum
import functools
import inspect
import math
import types
import typing
from typing import Any, Literal, Union

from . import _tally
from ._call import Schemas, Tools, _by_name, _fields
from ._schema import raw_by_tool
from ._types import _DICTS, _LISTS, _WRITTEN, Field, _bare, allows_extra, fields_of, spell

Provider = Literal["openai", "responses", "anthropic", "gemini", "ollama"]
_PROVIDERS = typing.get_args(Provider)
_PLAIN = {str: "string", int: "integer", float: "number", bool: "boolean", type(None): "null"}


def schemas_for(tools: Tools, provider: Provider = "openai", schemas: Schemas = None) -> list[Any]:
    """Write the tool descriptions to send to the model, from your functions' names, docstrings and type hints.

    tools: your functions, as a list or as a dict of name to function.
    provider: "openai" (also for services that copy it), "responses" (OpenAI's Responses API), "anthropic", "gemini" or "ollama".
    schemas: descriptions that you already have, such as those of MCP tools. They are used as they are, in this provider's form.

    To explain an argument, write about it in the docstring, or as Annotated[str, "the name of a city"].
    """
    if provider not in _PROVIDERS:
        raise ValueError(f"provider should be one of {', '.join(map(repr, _PROVIDERS))}, not {provider!r}")
    _tally.mark("schemas_for")
    given, made = raw_by_tool(schemas), []
    for name, function in _by_name(tools).items():
        text, parameters = given.get(name, ("", {}))
        fields, extra = _fields(function)
        if fields and fields[0].name == "self" and inspect.isfunction(function):
            raise TypeError(f"{function.__qualname__} belongs to a class, so make an object first, and pass its {name}")
        if not parameters:
            parameters = _object(fields, extra, ())
            if provider == "ollama":
                _spell_out(parameters, fields)
        about = {"name": name}
        if text := text or inspect.getdoc(function.func if isinstance(function, functools.partial) else function) or "":
            about["description"] = text
        made.append(_in_form(provider, about, parameters))
    return [{"function_declarations": made}] if made and provider == "gemini" else made


def _in_form(provider: str, about: dict[str, Any], parameters: dict[str, Any]) -> dict[str, Any]:
    if provider == "anthropic":
        return {**about, "input_schema": parameters}
    if provider == "gemini":  # It refuses an object without properties.
        return {**about, "parameters_json_schema": parameters} if parameters.get("properties") else about
    if provider == "responses":  # Without strict, OpenAI may rewrite the description, so that every argument is required.
        return {"type": "function", **about, "parameters": parameters, "strict": False}
    return {"type": "function", "function": {**about, "parameters": parameters}}


def _spell_out(parameters: dict[str, Any], fields: list[Field]) -> None:
    """Say in words what is in an object, because Ollama's package leaves that out of the description."""
    for field in fields:
        described = parameters["properties"][field.name]
        if "properties" in described or "anyOf" in described:
            form = f"Its form: {spell(field.hint)}"
            described["description"] = f"{described['description']}. {form}" if "description" in described else form


def _object(fields: list[Field], extra: bool, inside: tuple[Any, ...]) -> dict[str, Any]:
    properties = {f.name: _field(f, inside) for f in fields}
    required = [f.name for f in fields if f.required]
    return {"type": "object", "properties": properties, **({"required": required} if required else {}), "additionalProperties": extra}


def _field(field: Field, inside: tuple[Any, ...]) -> dict[str, Any]:
    default = field.default.value if isinstance(field.default, enum.Enum) else field.default
    if field.required:
        return _describe(field.hint, inside)
    described = _describe(field.hint, inside, optional=default is None)
    if isinstance(default, (str, int)) or (isinstance(default, float) and math.isfinite(default)):
        described["default"] = default
    return described


def _describe(hint: Any, inside: tuple[Any, ...], optional: bool = False) -> dict[str, Any]:
    described = _shape(_bare(hint), inside, optional)
    if about := _about(hint):
        described["description"] = about
    return described


def _about(hint: Any) -> str:
    """What Annotated says about an argument, as text, or with Pydantic's Field or typing's Doc."""
    while typing.get_origin(hint) in (typing.Required, typing.NotRequired, typing.Final):
        hint = typing.get_args(hint)[0]
    for note in getattr(hint, "__metadata__", ()):
        text = note if isinstance(note, str) else getattr(note, "description", None) or getattr(note, "documentation", None)
        if isinstance(text, str):
            return inspect.cleandoc(text)
    return ""


def _shape(hint: Any, inside: tuple[Any, ...], optional: bool = False) -> dict[str, Any]:
    """The JSON schema of a type hint. An empty one means that anything goes."""
    origin, args = typing.get_origin(hint), typing.get_args(hint)
    kind = origin or hint
    if any(hint is one for one in inside):  # A type can be a part of itself, such as a tree. It is described once.
        return {"type": "object", "description": f"another {kind.__name__}"} if fields_of(kind) is not None else {}
    inside = (*inside, hint)
    if hint is None:
        return {"type": "null"}
    if origin in (Union, types.UnionType):
        # An argument that is None when left out can simply be left out, so the model needn't hear about null.
        return _either([_describe(a, inside) for a in args if not (optional and a is type(None))])
    if origin is Literal:
        return _choice(list(args))
    if not isinstance(kind, type):
        return {}
    if issubclass(kind, enum.Enum):
        return _choice([m.value for m in kind])
    if kind in _PLAIN:
        return {"type": _PLAIN[kind]}
    if kind in _LISTS:
        return _list(kind, args, inside)
    if (fields := fields_of(kind)) is not None:
        return _object(fields, allows_extra(kind), inside)
    if kind in _DICTS:
        values = _describe(args[1], inside) if len(args) == 2 else {}
        return {"type": "object", **({"additionalProperties": values} if values else {})}
    for written, example in _WRITTEN.items():
        if kind is written:
            return {"type": "string", "description": f"a {kind.__name__}, such as {example}"}
    return {"type": "string"} if hasattr(kind, "__fspath__") else {}


def _list(kind: Any, args: tuple[Any, ...], inside: tuple[Any, ...]) -> dict[str, Any]:
    if kind is tuple and args and args[-1] is not ...:
        items = _either([_describe(a, inside) for a in args])
        return {"type": "array", "items": items, "minItems": len(args), "maxItems": len(args)}
    return {"type": "array", "items": _describe(args[0], inside) if args else {}}


def _choice(options: list[Any]) -> dict[str, Any]:
    """One of a few values. Each type gets a list of its own, because Gemini takes only texts or numbers in it."""
    groups: dict[str, list[Any]] = {}
    for option in options:
        if type(option) not in _PLAIN:
            return {}
        groups.setdefault(_PLAIN[type(option)], []).append(option)
    return _either([{"type": kind} if kind in ("null", "boolean") else {"type": kind, "enum": found} for kind, found in groups.items()])


def _taken_apart(member: dict[str, Any]) -> list[dict[str, Any]]:
    """The members of a choice in a choice."""
    if member.keys() == {"anyOf"}:
        return list(member["anyOf"])
    if member.keys() == {"type"} and isinstance(member["type"], list):
        return [{"type": kind} for kind in member["type"]]
    return [member]


def _either(members: list[dict[str, Any]]) -> dict[str, Any]:
    members = [one for m in members for one in _taken_apart(m)]
    different = [m for i, m in enumerate(members) if m not in members[:i]]
    if len(different) == 1:
        return different[0]
    if {} in different or not different:
        return {}
    if all(m.keys() == {"type"} for m in different):
        return {"type": [m["type"] for m in different]}
    return {"anyOf": different}
