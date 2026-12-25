"""Find tool calls that a model wrote in its answer as text, as small local models often do."""

from __future__ import annotations

import ast
import json
import re
import warnings
from typing import Any

from . import _tally
from ._call import Schemas, Tools, _by_name, _fields, _find
from ._json import Unreadable, read, read_all
from ._schema import fields_by_tool

_THINKING = re.compile(r"\s*(<think(?:ing)?>)?(.*?)</think(?:ing)?>", re.DOTALL)
_OPENED, _CLOSED = re.compile(r"<(?:tool_call|function_call|toolcall|function=)"), re.compile(r"</(?:tool_call|function_call|toolcall|function)>")
_TAG = re.compile(
    r"<(tool_call|function_call|toolcall)\b[^>]*>(.*?)(?=</?\1\b|$)|<\|(?:python_tag|tool_call_start|tool_call|tools_prefix|plugin)\|>(.*?)(?=<\||$)|\[TOOL_CALLS\](.*?)(?=\[TOOL_CALLS\]|$)",
    re.DOTALL,
)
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
    _tally.mark("in_text")
    return search(text, tools, schemas)


def search(text: Any, tools: Tools, schemas: Schemas = None) -> list[dict[str, Any]]:
    if not isinstance(text, str):
        return []
    by_name, described = _by_name(tools), fields_by_tool(schemas)
    order = {name: [f.name for f in _fields(tool, described.get(name))[0]] for name, tool in by_name.items()}
    if thinking := _THINKING.match(text):
        # Many models leave out the opening tag. Then make sure that the closing one isn't part of a call.
        opened, thought = thinking.groups()
        if opened or len(_OPENED.findall(thought)) <= len(_CLOSED.findall(thought)):
            text = text[thinking.end() :]
            return _search(text, order) or ([] if opened else _from_whole(thought, order))
    return _search(text, order)


def _search(text: str, order: Order) -> list[dict[str, Any]]:
    if (made_up := text.find("<tool_response>")) > 0:  # The model went on with results of its own, and calls based on them.
        text = text[:made_up]
    if calls := _one_by_one(text) or _glm(text, order) or _deepseek(text) or _json_after_name(text) or _gemma(text):
        return calls
    if tag := _TAG.search(text):
        chunks = ["".join(groups[1:]) for groups in _TAG.findall(text)]
        # Some models leave the tag out in front of the first call only.
        first = _from_whole(text[: tag.start()], order)
        return first + [call for chunk in chunks if chunk.strip() for call in _from_tag(chunk, order)]
    if text.lstrip().startswith("functools["):  # Phi-4-mini
        return _from_tag(text.lstrip().removeprefix("functools"), order)
    return _from_whole(text, order)


# The forms below don't have the name and the arguments together in one piece of JSON. Each function returns
# the calls it finds in one form. Unfinished JSON as the arguments makes run_tool say that the call was cut off.
_CUT_OFF = "{"
_TOOL = r"([^\s=<>\[\]{}()\"',:]{1,200})"
_ONE_BY_ONE = re.compile(rf"""<(function|invoke)(?:=| name=)["']?{_TOOL}["']?>(.*?)(</\1>|$)""", re.DOTALL)
_PARAMETER = re.compile(r"""<param(?:eter)?(?:=| name=)["']?([^<>"']{1,200})["']?[^<>]{0,50}>""")
_GLM = re.compile(rf"<tool_call>\s*{_TOOL}\s*(<arg_key>.*?)?(</tool_call>|$)", re.DOTALL)
_DEEPSEEK = re.compile(r"<｜tool▁call▁begin｜>(.*?)(?=<｜tool▁calls?▁|$)", re.DOTALL)
_DEEPSEEK_CALL = re.compile(rf"(?:function<｜tool▁sep｜>{_TOOL}\s*```(?:json)?|{_TOOL}<｜tool▁sep｜>)(.*)", re.DOTALL)
_MISTRAL = re.compile(rf"\[TOOL_CALLS\]\s*{_TOOL}(?:\[CALL_ID\]\w+)?(?:\[ARGS\])?\s*(\{{.*?)(?=\[TOOL_CALLS\]|$)", re.DOTALL)
_GEMMA = re.compile(rf"(?:<\|tool_call>|<start_function_call>)\s*call:{_TOOL}\s*(\{{.*?)(?:<tool_call\|>|<end_function_call>|$)", re.DOTALL)
_GPT_OSS = re.compile(rf"\bto=(?:functions\.)?{_TOOL}[^{{}}\n]{{0,100}}?<\|message\|>(.*?)(?=<\|(?:call|end|return|start)\|>|$)", re.DOTALL)


def _one_by_one(text: str) -> list[dict[str, Any]]:
    """Qwen3-Coder, MiniMax, MiniCPM: <function=get_weather><parameter=city>Paris</parameter></function>"""
    calls = []
    for _, name, body, closed in _ONE_BY_ONE.findall(text):
        pieces = _PARAMETER.split(body)
        values = [rest.partition("</param") for rest in pieces[2::2]]
        whole = closed and all(end for _, end, _ in values)
        args = {key.strip(): _value(value) for key, (value, _, _) in zip(pieces[1::2], values)}
        calls.append({"name": name, "arguments": (args or body.strip()) if whole else _CUT_OFF})
    return calls


def _glm(text: str, order: Order) -> list[dict[str, Any]]:
    """GLM: <tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>"""
    calls = []
    for name, body, closed in _GLM.findall(text):
        if not body and order.get(name) != []:  # Without arguments it can also be a name in front of some JSON.
            continue
        pairs = [piece.partition("</arg_key>") for piece in body.split("<arg_key>")[1:]]
        args = {key.strip(): _value(rest.partition("<arg_value>")[2].partition("</arg_value>")[0]) for key, _, rest in pairs}
        calls.append({"name": name, "arguments": args if closed else _CUT_OFF})
    return calls


def _value(text: str) -> str:
    return text.removeprefix("\n").removesuffix("\n")


def _deepseek(text: str) -> list[dict[str, Any]]:
    """DeepSeek: <｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{"city": "Paris"}<｜tool▁call▁end｜>, or an older form of it."""
    found = [_DEEPSEEK_CALL.match(chunk.strip()) for chunk in _DEEPSEEK.findall(text)]
    return [{"name": m[1] or m[2], "arguments": m[3].strip().removesuffix("```") or _CUT_OFF} for m in found if m]


def _json_after_name(text: str) -> list[dict[str, Any]]:
    """Mistral: [TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}. gpt-oss: to=functions.get_weather<|message|>{"city": "Paris"}<|call|>"""
    return [{"name": name, "arguments": args.strip() or _CUT_OFF} for form in (_MISTRAL, _GPT_OSS) for name, args in form.findall(text)]


def _gemma(text: str) -> list[dict[str, Any]]:
    """Gemma: <|tool_call>call:get_weather{city:<|"|>Paris<|"|>}<tool_call|>. FunctionGemma has other marks."""
    calls = []
    for name, args in _GEMMA.findall(text):
        for quote in ('<|"|>', "<escape>"):
            pieces = args.split(quote)
            args = "".join(json.dumps(piece) if n % 2 else piece for n, piece in enumerate(pieces)) if len(pieces) % 2 else _CUT_OFF
        try:
            calls.append({"name": name, "arguments": read(args)[0]})
        except Unreadable:
            calls.append({"name": name, "arguments": args})
    return calls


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
