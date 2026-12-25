"""Turn the JSON schemas that a model is shown into type hints, for tools without hints of their own."""

from __future__ import annotations

import inspect
from collections.abc import Iterable, Mapping
from typing import Any, Literal, Union

from ._types import Field, Shape

_PLAIN = {"string": str, "integer": int, "number": float, "boolean": bool, "null": None}
# These spellings turn up in schemas written for Gemini and for some small models.
_ALSO = {"float": "number", "double": "number", "int": "integer", "str": "string", "bool": "boolean", "dict": "object", "list": "array"}


def fields_by_tool(schemas: Iterable[Any] | None) -> dict[str, tuple[list[Field], bool]]:
    """What each tool takes, from its description for OpenAI, Anthropic, Gemini or Ollama, or from an MCP tool.

    The second value says whether the description allows arguments that it doesn't list.
    """
    result = {}
    for schema in schemas or ():
        if members := _get(schema, "function_declarations") or _get(schema, "functionDeclarations"):  # Gemini
            result.update(fields_by_tool(members))
            continue
        tool = _get(schema, "function") or schema
        name = _get(tool, "name")
        if not isinstance(name, str):
            if isinstance(schema, str):
                raise TypeError(f"schemas should be a list of the tool descriptions you send to the model, but one of them is {schema!r}")
            continue  # Ollama also takes functions, and providers have tools of their own.
        if found := _parameters(tool):
            result[name] = _fields(found, found, 0), _allows_more(found)
    return result


def texts_by_tool(schemas: Iterable[Any] | None) -> dict[str, str]:
    """What each description says about its tool, and about each argument."""
    result = {}
    for schema in schemas or ():
        if members := _get(schema, "function_declarations") or _get(schema, "functionDeclarations"):  # Gemini
            result.update(texts_by_tool(members))
            continue
        tool = _get(schema, "function") or schema
        name, text = _get(tool, "name"), _get(tool, "description")
        if not isinstance(name, str):
            continue
        lines = [text] if isinstance(text, str) else []
        for argument, inner in (_parameters(tool).get("properties") or {}).items():
            if isinstance(about := _get(inner, "description"), str):
                lines.append(f"{argument}: {about}")
        result[name] = "\n".join(lines)
    return result


def _parameters(tool: Any) -> Mapping[str, Any]:
    for key in ("parameters", "input_schema", "inputSchema", "parameters_json_schema"):
        found = _get(tool, key)
        if hasattr(found, "model_dump"):
            found = found.model_dump(mode="json", exclude_none=True)
        if isinstance(found, Mapping):
            return found
    return {}


def _get(thing: Any, name: str) -> Any:
    return thing.get(name) if isinstance(thing, Mapping) else getattr(thing, name, None)


def _fields(schema: Mapping[str, Any], root: Mapping[str, Any], depth: int) -> list[Field]:
    required = schema.get("required") or []
    properties = schema.get("properties") or {}
    return [Field(n, _hint(s, root, depth + 1), n in required, _default(s)) for n, s in properties.items()]


def _allows_more(schema: Mapping[str, Any]) -> bool:
    more = schema.get("additionalProperties", "properties" not in schema)
    return more is not None and more is not False


def _default(schema: Any) -> Any:
    return schema.get("default", inspect.Parameter.empty) if isinstance(schema, Mapping) else inspect.Parameter.empty


def _hint(schema: Any, root: Mapping[str, Any], depth: int) -> Any:
    if not isinstance(schema, Mapping) or depth > 20:
        return Any
    if isinstance(ref := schema.get("$ref"), str):
        found: Any = root
        for part in ref.removeprefix("#/").split("/"):
            found = found.get(part) if isinstance(found, Mapping) else None
        return _hint(found, root, depth + 1)
    if "const" in schema:
        return _choice([schema["const"]])
    kind = schema.get("type")
    if isinstance(options := schema.get("enum"), list) and kind not in ("array", "object"):
        return _choice([*options, None] if schema.get("nullable") else options)
    for key in ("anyOf", "oneOf", "any_of"):
        if isinstance(members := schema.get(key), list) and members:
            return Union[tuple(_hint(m, root, depth + 1) for m in members)]  # noqa: UP007
    if isinstance(members := schema.get("allOf"), list) and len(members) == 1 and kind is None:
        return _hint(members[0], root, depth + 1)
    if isinstance(kind, list):
        return Union[tuple(_hint({**schema, "type": k}, root, depth + 1) for k in kind)] if kind else Any  # noqa: UP007
    result = _one(schema, str(kind).lower(), root, depth)
    return Union[result, None] if schema.get("nullable") and result is not Any else result  # noqa: UP007


def _choice(options: list[Any]) -> Any:
    plain = all(isinstance(o, (str, int, float, type(None))) for o in options)
    return Literal[tuple(options)] if options and plain else Any


def _one(schema: Mapping[str, Any], kind: str, root: Mapping[str, Any], depth: int) -> Any:
    kind = _ALSO.get(kind, kind)
    if kind == "array":
        return list[_hint(schema["items"], root, depth + 1)] if "items" in schema else list  # type: ignore[misc]
    if kind == "object":
        if not schema.get("properties"):
            more = schema.get("additionalProperties")
            return dict[str, _hint(more, root, depth + 1)] if isinstance(more, Mapping) and more else dict  # type: ignore[misc]
        return Shape("object", (dict,), {"fields": _fields(schema, root, depth), "extra": _allows_more(schema)})
    return _PLAIN.get(kind, Any)
