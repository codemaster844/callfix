"""Turn the JSON schemas that a model is shown into type hints, for tools without hints of their own."""

from __future__ import annotations

import inspect
from collections.abc import Iterable, Mapping
from typing import Any, Literal, NewType, Union, get_args, get_origin

from ._types import Field, Shape

_PLAIN = {"string": str, "integer": int, "number": float, "boolean": bool, "null": None}
# These spellings turn up in schemas written for Gemini and for some small models.
_ALSO = {"float": "number", "double": "number", "int": "integer", "str": "string", "bool": "boolean", "dict": "object", "list": "array"}


def fields_by_tool(schemas: Iterable[Any] | None) -> dict[str, tuple[list[Field], bool]]:
    """What each tool takes, from its description for OpenAI, Anthropic, Gemini or Ollama, or from an MCP tool.

    The second value says whether the description allows arguments that it doesn't list.
    """
    return {name: (_Reader(found).fields(found), _allows_more(found)) for name, (_, found) in raw_by_tool(schemas).items() if found}


def raw_by_tool(schemas: Iterable[Any] | None) -> dict[str, tuple[str, dict[str, Any]]]:
    """The text about each tool, and the JSON schema of its arguments, as they were written."""
    result = {}
    for schema in schemas or ():
        if members := _get(schema, "function_declarations") or _get(schema, "functionDeclarations"):  # Gemini
            result.update(raw_by_tool(members))
            continue
        tool = _get(schema, "function") or schema
        name, text = _get(tool, "name"), _get(tool, "description")
        if isinstance(name, str):
            result[name] = text if isinstance(text, str) else "", dict(_parameters(tool))
        elif isinstance(schema, str):
            raise TypeError(f"schemas should be a list of the tool descriptions you send to the model, but one of them is {schema!r}")
        # Anything else is skipped: Ollama also takes functions, and providers have tools of their own.
    return result


def texts_by_tool(schemas: Iterable[Any] | None) -> dict[str, str]:
    """What each description says about its tool, and about each argument."""
    result = {}
    for name, (text, parameters) in raw_by_tool(schemas).items():
        lines = [text] if text else []
        for argument, inner in (parameters.get("properties") or {}).items():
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


class _Reader:
    """Reads one schema. Each part that it refers to is read once, so that a part can hold itself, such as a tree."""

    def __init__(self, root: Mapping[str, Any]) -> None:
        self.root = root
        self.parts: dict[str, Any] = {}

    def fields(self, schema: Mapping[str, Any]) -> list[Field]:
        required = schema.get("required") or []
        properties = schema.get("properties") or {}
        return [Field(n, self.hint(s), n in required, _default(s)) for n, s in properties.items()]

    def hint(self, schema: Any, depth: int = 0) -> Any:
        if not isinstance(schema, Mapping) or depth > 50:
            return Any
        if isinstance(ref := schema.get("$ref"), str):
            return self.part(ref)
        if "const" in schema:
            return _choice([schema["const"]])
        kind = schema.get("type")
        if isinstance(options := schema.get("enum"), list) and kind not in ("array", "object"):
            return _choice([*options, None] if schema.get("nullable") else options)
        for key in ("anyOf", "oneOf", "any_of"):
            if isinstance(members := schema.get(key), list) and members:
                return Union[tuple(self.hint(m, depth + 1) for m in members)]  # noqa: UP007
        if isinstance(members := schema.get("allOf"), list) and len(members) == 1 and kind is None:
            return self.hint(members[0], depth + 1)
        if isinstance(kind, list):
            return Union[tuple(self.hint({**schema, "type": k}, depth + 1) for k in kind)] if kind else Any  # noqa: UP007
        result = self.one(schema, str(kind).lower(), depth)
        return Union[result, None] if schema.get("nullable") and result is not Any else result  # noqa: UP007

    def part(self, ref: str) -> Any:
        """What a reference points to. It gets a name first and its meaning later, because it can be a part of itself."""
        if ref in self.parts:
            return self.parts[ref]
        found: Any = self.root
        for step in ref.removeprefix("#").strip("/").split("/") if ref != "#" else ():
            found = found.get(step.replace("~1", "/").replace("~0", "~")) if isinstance(found, Mapping) else None
        named = self.parts[ref] = NewType(ref, object)
        meaning = self.hint(found)
        named.__supertype__ = Any if _is_only(named, meaning) else meaning
        return named

    def one(self, schema: Mapping[str, Any], kind: str, depth: int) -> Any:
        kind = _ALSO.get(kind, kind)
        if kind == "array":
            return list[self.hint(schema["items"], depth + 1)] if "items" in schema else list  # type: ignore[misc]
        if kind == "object":
            if not schema.get("properties"):
                more = schema.get("additionalProperties")
                return dict[str, self.hint(more, depth + 1)] if isinstance(more, Mapping) and more else dict  # type: ignore[misc]
            return Shape("object", (dict,), {"fields": self.fields(schema), "extra": _allows_more(schema)})
        return _PLAIN.get(kind, Any)


def _is_only(named: Any, meaning: Any) -> bool:
    """Whether a reference leads back to itself, with no list or object in between."""
    if isinstance(meaning, NewType):
        return meaning is named or _is_only(named, meaning.__supertype__)
    return get_origin(meaning) is Union and any(_is_only(named, member) for member in get_args(meaning))


def _allows_more(schema: Mapping[str, Any]) -> bool:
    more = schema.get("additionalProperties", "properties" not in schema)
    return more is not None and more is not False


def _default(schema: Any) -> Any:
    return schema.get("default", inspect.Parameter.empty) if isinstance(schema, Mapping) else inspect.Parameter.empty


def _choice(options: list[Any]) -> Any:
    plain = all(isinstance(o, (str, int, float, type(None))) for o in options)
    return Literal[tuple(options)] if options and plain else Any
