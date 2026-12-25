"""Find tool calls that a model wrote in its answer as text, as small local models often do."""

from __future__ import annotations

import ast
import re
import warnings
from typing import Any

from . import _tally
from ._call import Schemas, Tools, _by_name, _fields, _find
from ._json import Unreadable, read_all
from ._schema import fields_by_tool

_THINKING = re.compile(r"\s*<think(?:ing)?>.*?</think(?:ing)?>", re.DOTALL)
_TAG = re.compile(
    r"<(tool_call|function_call|toolcall)\b[^>]*>(.*?)(?=</?\1\b|$)|<\|(?:python_tag|tool_call_start)\|>(.*?)(?=<\||$)|\[TOOL_CALLS\](.*)",
    re.DOTALL,
)
_FUNCTION = re.compile(r"<function=([^>\s]+)>(.*?)(?:</function>|$)", re.DOTALL)
_FENCE = re.compile(r"```[\w-]*[ \t]*\n")
_NAME = re.compile(r"""["'](?:name|tool|tool_name|function)["']\s*:\s*["']([^"']+)["']""")
_ARGS = re.compile(r"""["'](?:arguments|parameters|args|input)["']\s*:\s*""")
# The arguments of each tool, in order.
Order = dict[str, list[str]]
_CONSTANTS = {"true": True, "false": False, "null": None, "none": None}


def find_calls(text: str, tools: Tools, schemas: Schemas = None) -> list[dict[str, Any]]:
    """Return the tool calls written in a model's answer, each ready for run_tool, or [] if there are none.

    A call counts when it is inside a tag such as <tool_call>, or when the whole answer is nothing
    but calls. A call that is only mentioned in a sentence, or shown as an example, is not returned.
    """
    if not isinstance(text, str):
        return []
    _tally.mark("in_text")
    if thinking := _THINKING.match(text):
        text = text[thinking.end() :]
    by_name, described = _by_name(tools), fields_by_tool(schemas)
    order = {name: [f.name for f in _fields(tool, described.get(name))[0]] for name, tool in by_name.items()}
    if functions := _FUNCTION.findall(text):
        return [_from_function_tag(name, body) for name, body in functions]
    if chunks := ["".join(groups[1:]) for groups in _TAG.findall(text)]:
        return [call for chunk in chunks if chunk.strip() for call in _from_tag(chunk, order)]
    return _from_whole(text, order)


def _from_function_tag(name: str, body: str) -> dict[str, Any]:
    args = {}
    for piece in body.split("<parameter=")[1:]:
        key, _, rest = piece.partition(">")
        value, closed, _ = rest.partition("</parameter>")
        if not closed:  # Cut off. Unfinished JSON makes run_tool say so.
            return {"name": name, "arguments": "{"}
        args[key.strip()] = value.removeprefix("\n").removesuffix("\n")
    return {"name": name, "arguments": args or body.strip()}


def _from_tag(chunk: str, order: Order) -> list[dict[str, Any]]:
    if calls := _from_whole(chunk, order, tagged=True):
        return calls
    # It was meant as a call but can't be read. Pass it on, so that run_tool can tell the model why.
    name, args = _NAME.search(chunk), _ARGS.search(chunk)
    return [{"name": name[1], "arguments": chunk[args.end() :] if args else "{"}] if name else []


def _from_whole(text: str, order: Order, tagged: bool = False) -> list[dict[str, Any]]:
    text = text.strip()
    if (fence := _FENCE.match(text)) and text.endswith("```"):
        text = text[fence.end() : -3].strip()
    if text[:1] in ("{", "["):
        try:
            values = read_all(text)
        except Unreadable:
            values = [None]
        items = values[0] if len(values) == 1 and isinstance(values[0], list) else values
        calls = [call for item in items for call in _from_json(item, order, tagged)]
        if calls and None not in calls:
            return [c for c in calls if c]
    return _from_python(text, order)


def _from_json(item: Any, order: Order, tagged: bool) -> list[dict[str, Any] | None]:
    if not isinstance(item, dict) or not item:
        return [None]
    if isinstance(item.get("function"), dict):
        item = item["function"]
    key = next((k for k in ("name", "tool", "tool_name", "function") if isinstance(item.get(k), str)), None)
    if key and (tagged or _find(item[key], order)):
        given = next((k for k in ("arguments", "parameters", "args", "input") if k in item), None)
        if given or len(item) == 1:
            return [{"name": item[key], "arguments": item[given] if given else {}}]
    if all(_find(k, order) and isinstance(v, dict) for k, v in item.items()):
        return [{"name": k, "arguments": v} for k, v in item.items()]
    return [None]


def _from_python(text: str, order: Order) -> list[dict[str, Any]]:
    """Calls written as Python, such as [get_weather(city="Paris")]."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            body = ast.parse(text).body
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return []
    calls = []
    for line in body:
        if not isinstance(line, ast.Expr):
            return []
        for node in line.value.elts if isinstance(line.value, (ast.List, ast.Tuple)) else [line.value]:
            name = _find(ast.unparse(node.func), order) if isinstance(node, ast.Call) else None
            if name is None or not isinstance(node, ast.Call):
                return []
            names = order[name]
            try:
                given = [ast.literal_eval(_Constants().visit(a)) for a in node.args]
                named = {k.arg: ast.literal_eval(_Constants().visit(k.value)) for k in node.keywords if k.arg}
            except (ValueError, TypeError, RecursionError, MemoryError):
                return []
            if len(given) == 1 and not named and isinstance(given[0], dict) and given[0].keys() & set(names):
                given, named = [], given[0]  # All the arguments in one dict: get_weather({"city": "Paris"})
            by_order = dict(zip(names, given))
            if len(given) > len(names) or by_order.keys() & named.keys() or len(named) < len(node.keywords):
                return []
            calls.append({"name": name, "arguments": {**by_order, **named}})
    return calls


class _Constants(ast.NodeTransformer):
    def visit_Name(self, node: ast.Name) -> ast.AST:
        return ast.Constant(_CONSTANTS[node.id]) if node.id in _CONSTANTS else node
