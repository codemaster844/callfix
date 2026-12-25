"""Take one tool call in any provider's shape, check it, run it, and shape the reply."""

from __future__ import annotations

import dataclasses
import difflib
import functools
import inspect
import json
import logging
from collections.abc import Callable, Iterable, Mapping
from typing import Any, NamedTuple

from . import _tally
from ._json import CutOff, Unreadable, read
from ._names import LONGEST, plain
from ._schema import fields_by_tool
from ._types import BLANK, Field, Misfit, draft_fields, fit, fit_fields, hints_of, show, spell

# A model may copy what a message shows, so a long call is not shown again.
_LONGEST_DRAFT = 1000

log = logging.getLogger("callfix")

Tools = Mapping[str, Callable[..., Any]] | Iterable[Callable[..., Any]]
Schemas = Iterable[Any] | None


class Reply(dict[str, Any]):
    """The message to send back to the model. It is a plain dict, with a few extras for you.

    ok: whether the tool ran and gave a result.
    value: what the tool returned.
    text: what the model is told.
    fixes: what was repaired before the tool ran, in plain words.
    error: the exception the tool raised, if it did.
    """

    ok: bool
    value: Any
    text: str
    fixes: list[str]
    error: Exception | None


@dataclasses.dataclass
class Checked:
    """A call that was checked, but not run."""

    name: str
    args: dict[str, Any]
    function: Callable[..., Any] | None
    fixes: list[str]
    problem: str | None

    @property
    def ok(self) -> bool:
        return self.problem is None

    def run(self) -> Any:
        """Call the function with the checked arguments. The problem is raised as a ValueError if there is one."""
        if self.function is None or self.problem is not None:
            raise ValueError(self.problem)
        args = dict(self.args)
        first = [args.pop(n) for n in _positional(self.function) if n in args]
        return self.function(*first, **args)


class _Half(Misfit):
    """The arguments were cut off."""


class _Call(NamedTuple):
    name: str
    args: Any
    shape: Callable[[str, bool], dict[str, Any]]
    format: str = ""


def run_tool(call: Any, tools: Tools, schemas: Schemas = None) -> Reply:
    """Run the tool a model asked for, and return the message to send back to it.

    call: one tool call, as OpenAI, Anthropic, Gemini or Ollama gives it, or a dict with "name" and "arguments".
    tools: your functions, as a list or as a dict of name to function.
    schemas: the tool descriptions you send to the model. Only needed if your functions have no type hints.

    Small mistakes in the call are repaired when there is only one way to read them. If the call
    can't be repaired, nothing runs and the message tells the model what to change. If the tool
    raises an exception, the message says so. Either way your program carries on.
    """
    opened, checked = _open(call), fix(call, tools, schemas)
    if checked.function is not None and inspect.iscoroutinefunction(checked.function):
        raise TypeError(_waits(checked.name))
    if not checked.ok:
        return _reply(opened, checked)
    try:
        value = _whole(checked.run())
        waits = inspect.isawaitable(value)
        text = "" if waits else _as_text(value)
    except Exception as error:
        return _reply(opened, checked, error=error)
    if waits:
        if inspect.iscoroutine(value):
            value.close()
        raise TypeError(_waits(checked.name))
    return _reply(opened, checked, value, text)


def _waits(name: str) -> str:
    return f"{name} is an async function. Use await run_tools_async instead of run_tools, or await run_tool_async instead of run_tool"


async def run_tool_async(call: Any, tools: Tools, schemas: Schemas = None) -> Reply:
    """The same as run_tool, for async functions. Ordinary functions work too."""
    opened, checked = _open(call), fix(call, tools, schemas)
    if not checked.ok:
        return _reply(opened, checked)
    try:
        value = checked.run()
        if inspect.isawaitable(value):
            value = await value
        value = _whole(value)
        text = _as_text(value)
    except Exception as error:
        return _reply(opened, checked, error=error)
    return _reply(opened, checked, value, text)


def fix(call: Any, tools: Tools, schemas: Schemas = None) -> Checked:
    """Check and repair a call without running it, for example to show it to a person first."""
    opened, by_name = _open(call), _by_name(tools)
    fixes: list[str] = []
    name = _find(opened.name, by_name)
    if schemas:
        _tally.mark("schemas")
    if name is None:
        _tally.add("calls", "unknown_tool")
        return Checked(str(opened.name)[:LONGEST], {}, None, fixes, _no_such_tool(opened.name, by_name))
    if name != opened.name:
        fixes.append(f"read the tool name {opened.name!r} as {name!r}")
    function = by_name[name]
    if _get(call, "status") == "incomplete":
        _tally.add("calls", "cut_off")
        return Checked(name, {}, function, [], cut_off(name))
    fields, extra = _fields(function, fields_by_tool(schemas).get(name))
    given: dict[str, Any] = {}
    try:
        given = _read_args(opened.args, fields, fixes)
        args = fit_fields(given, fields, "", fixes, extra)
    except Misfit as misfit:
        _tally.add("calls", "cut_off" if isinstance(misfit, _Half) else "sent_back")
        lines = "\n".join(f"- {p}" for p in misfit.problems)
        problem = f"{name} was not run, because the call has a problem:\n{lines}\n{_again(name, given, fields, extra)}"
        log.info("%s", problem)
        return Checked(name, {}, function, [], problem)
    _tally.add("calls", *(["repaired"] if fixes else []))
    for line in fixes:
        log.info("%s: %s", name, line)
    return Checked(name, args, function, fixes, None)


def _again(name: str, given: dict[str, Any], fields: list[Field], extra: bool) -> str:
    """How to call the tool: the model's own arguments with the wrong parts left blank, because small models copy what they see."""
    draft = draft_fields(given, fields, extra)
    if any(value != BLANK for value in draft.values()):
        try:
            text = json.dumps(draft, ensure_ascii=False)
        except (ValueError, TypeError, RecursionError):
            text = ""
        if 0 < len(text) <= _LONGEST_DRAFT:
            blanks = f' and fill in every "{BLANK}"' if f'"{BLANK}"' in text else ""
            return f"Call it again with arguments of this form{',' if blanks else ''}{blanks}: {text}"
    return f"Call it again as: {usage(name, fields, extra)}"


def cut_off(name: str) -> str:
    return (
        f"{name} was not run, because your answer was cut off, so the call may be incomplete. "
        "Send the whole call again. If it is long, do the work in smaller parts."
    )


def _by_name(tools: Tools) -> dict[str, Callable[..., Any]]:
    if isinstance(tools, Mapping):
        return dict(tools)
    if callable(tools):
        tools = [tools]
    if not isinstance(tools, Iterable):
        raise TypeError(f"tools should be a list of your functions, such as [get_weather], not {tools!r}")
    result: dict[str, Callable[..., Any]] = {}
    for tool in tools:
        named = tool.func if isinstance(tool, functools.partial) else tool
        name = getattr(named, "__name__", None) or getattr(named, "name", None)
        if name == "<lambda>":
            raise TypeError('a lambda has no name of its own, so pass a dict of name to function, such as {"add": lambda a, b: a + b}')
        if not callable(tool) or not isinstance(name, str):
            raise TypeError(f"tools should be your functions, such as [get_weather], but one of them is {show(tool)}")
        if name in result:
            raise ValueError(f"two tools are called {name!r}")
        result[name] = tool
    return result


def _find(name: Any, by_name: dict[str, Any]) -> str | None:
    """Only case, separators and a prefix such as functions. may differ. A near miss could be a different tool."""
    if not isinstance(name, str) or len(name) > LONGEST:
        return None
    if name in by_name:
        return name
    for wanted in (name, name.rpartition(".")[2], name.rpartition(":")[2]):
        found = [n for n in by_name if plain(n) == plain(wanted)]
        if len(found) == 1 and plain(wanted):
            return found[0]
    return None


def _no_such_tool(name: Any, by_name: dict[str, Any]) -> str:
    name = str(name)[:LONGEST]
    close = difflib.get_close_matches(name, by_name, n=1)
    guess = f" Did you mean {close[0]}?" if close else ""
    names = list(by_name)
    listed = ", ".join(names[:50]) + (", ..." if len(names) > 50 else "")
    return f"There is no tool called {name!r}, so nothing was run.{guess} The tools are: {listed or 'none'}."


def _fields(function: Callable[..., Any], described: tuple[list[Field], bool] | None = None) -> tuple[list[Field], bool]:
    """What the function takes. A schema fills in what the function itself doesn't say."""
    try:
        parameters = inspect.signature(function).parameters.values()
    except (ValueError, TypeError):  # Some built-in functions don't say what they take.
        return described or ([], True)
    hints = hints_of(function)
    fields = [
        Field(p.name, hints.get(p.name, p.annotation), p.default is p.empty, p.default) for p in parameters if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    ]
    extra = any(p.kind is p.VAR_KEYWORD for p in parameters)
    if described is not None:
        from_schema = {f.name: f for f in described[0]}
        fields = [f._replace(hint=from_schema[f.name].hint) if f.hint is inspect.Parameter.empty and f.name in from_schema else f for f in fields]
        if extra:
            own = {f.name for f in fields}
            return fields + [f for f in described[0] if f.name not in own], described[1]
    return fields, extra


def _positional(function: Callable[..., Any]) -> list[str]:
    try:
        parameters = inspect.signature(function).parameters.values()
    except (ValueError, TypeError):
        return []
    return [p.name for p in parameters if p.kind is p.POSITIONAL_ONLY]


def usage(name: str, fields: list[Field], extra: bool) -> str:
    """The tool as Python would show it, such as get_weather(city: str, days: int = 3)."""
    return f"{name}({', '.join([_usage(f) for f in fields] + ['...'] * extra)})"


def _usage(field: Field) -> str:
    kind = spell(field.hint)
    typed = field.name if kind == "Any" else f"{field.name}: {kind}"
    if field.required:
        return typed
    if field.default is inspect.Parameter.empty:
        return f"{typed} (optional)"
    return f"{typed} = {field.default!r}" if isinstance(field.default, (str, int, float, type(None))) else f"{typed} = ..."


def _read_args(args: Any, fields: list[Field], notes: list[str]) -> dict[str, Any]:
    if args is None or (isinstance(args, str) and not args.strip()):
        return {}
    first = args
    # Twice, for arguments that were turned into JSON two times.
    for _ in range(2):
        if not isinstance(args, str):
            break
        try:
            args, repaired = read(args)
        except CutOff as problem:
            raise _Half(
                f"the arguments were cut off, because {problem}: ...{args[-40:]!r}. Send the whole call again. If it is long, do the work in smaller parts"
            ) from None
        except Unreadable as problem:
            # Bare text, such as print("hi") for a tool that takes one piece of code, isn't meant as JSON.
            if (args is not first or _is_one_text(fields)) and args.strip()[:1] not in ("{", "[", '"', "'", "`"):
                break
            raise Misfit(f"the arguments aren't valid JSON: {problem}") from None
        if repaired:
            notes.append("repaired the JSON of the arguments")
    if isinstance(args, Mapping):
        return dict(args)
    needed = [f for f in fields if f.required] or fields
    if len(needed) == 1 and args is not None:
        tried: list[str] = []
        try:
            fit(args, needed[0].hint, needed[0].name, tried)
        except Misfit:
            tried = ["it doesn't fit"]
        if not tried:
            notes.append(f"used the whole input as {needed[0].name}")
            return {needed[0].name: args}
    raise Misfit("the arguments should be a JSON object, such as {...}")


def _is_one_text(fields: list[Field]) -> bool:
    return len(fields) == 1 and fields[0].hint is str


def _get(thing: Any, name: str) -> Any:
    return thing.get(name) if isinstance(thing, Mapping) else getattr(thing, name, None)


def has(thing: Any, name: str) -> bool:
    return name in thing if isinstance(thing, Mapping) else hasattr(thing, name)


def _open(call: Any) -> _Call:
    kind, id = _get(call, "type"), _get(call, "id")
    # A part of a Gemini answer. Without Google's package, the name is spelled the second way.
    if (inner := _get(call, "function_call") or _get(call, "functionCall")) is not None:
        return _gemini(inner) if has(inner, "args") or not has(inner, "arguments") else _open(inner)
    function = _get(call, "function")
    if has(function, "name"):
        name, args = _get(function, "name"), _get(function, "arguments")
        if id is None:  # Ollama
            return _Call(name, args, lambda text, ok: {"role": "tool", "tool_name": name, "content": text}, "ollama")
        return _Call(name, args, lambda text, ok: {"role": "tool", "tool_call_id": id, "content": text}, "chat")
    name = _get(call, "name")
    if kind == "tool_use":  # Anthropic
        result = {"type": "tool_result", "tool_use_id": id}
        return _Call(name, _get(call, "input"), lambda text, ok: {**result, "content": text, **({} if ok else {"is_error": True})}, "anthropic")
    if kind == "function_call" and (call_id := _get(call, "call_id")) is not None:  # OpenAI, the Responses API
        output = {"type": "function_call_output", "call_id": call_id}
        return _Call(name, _get(call, "arguments"), lambda text, ok: {**output, "output": text}, "responses")
    if kind == "function_call" and id is not None:  # Gemini, the Interactions API
        output = {"type": "function_result", "call_id": id, "name": name}
        return _Call(name, _get(call, "arguments"), lambda text, ok: {**output, "result": text, **({} if ok else {"is_error": True})}, "gemini")
    if isinstance(name, str):
        given = [a for a in ("arguments", "args", "parameters", "input") if _get(call, a) is not None]
        args = _get(call, given[0]) if given else None
        if isinstance(call, Mapping):
            back = {"role": "tool", "tool_call_id": id} if id is not None else {"role": "tool", "tool_name": name}
            return _Call(name, args, lambda text, ok: {**back, "content": text})
        if has(call, "args"):
            return _gemini(call)
    hint = " For the model's whole answer, use run_tools." if not isinstance(call, (list, tuple)) else " Pass one call at a time, in a loop."
    raise TypeError(f"This isn't a tool call: {type(call).__name__}. It should have a name and arguments.{hint}")


def _gemini(call: Any) -> _Call:
    id, name = _get(call, "id"), _get(call, "name")
    back = {"name": name} if id is None else {"id": id, "name": name}
    return _Call(name, _get(call, "args"), lambda text, ok: {"function_response": {**back, "response": {"result" if ok else "error": text}}}, "gemini")


def _reply(opened: _Call, checked: Checked, value: Any = None, text: str = "", error: Exception | None = None) -> Reply:
    ok = checked.ok and error is None and not _mcp_error(value)
    if checked.problem is not None:
        text = checked.problem
    elif error is not None:
        text = f"{checked.name} failed with {type(error).__name__}: {_message(error)}"
    _tally.mark(opened.format)
    if checked.ok and not ok:
        _tally.add("tool_failed")
        log.warning("%s%s. The model was told, and the program carries on.", text[:LONGEST].rstrip("."), _place(error))
    text = text.encode("utf-8", "replace").decode("utf-8")  # Half a character would break the next request.
    reply = Reply(opened.shape(text, ok))
    if ok and "tool_use_id" in reply and _is_content(value):
        reply["content"] = value
    reply.ok, reply.value, reply.text, reply.fixes, reply.error = ok, value, text, checked.fixes, error
    return reply


def _place(error: Exception | None) -> str:
    """Where a tool raised an error, for the person who wrote it."""
    trace = error.__traceback__ if error is not None else None
    while trace is not None and trace.tb_next is not None:
        trace = trace.tb_next
    return f" ({trace.tb_frame.f_code.co_filename}, line {trace.tb_lineno})" if trace is not None else ""


def _message(error: Exception) -> str:
    try:
        return str(error)
    except Exception:
        return "(it has no readable message)"


def _is_content(value: Any) -> bool:
    """Whether it is a list of Anthropic content blocks, such as an image, which can be sent as it is."""
    kinds = {"text", "image", "document", "search_result"}
    return isinstance(value, list) and bool(value) and all(isinstance(v, dict) and v.get("type") in kinds for v in value)


def _mcp_error(value: Any) -> bool | None:
    """Whether an MCP tool says that it failed. None if this isn't the result of an MCP tool."""
    if not isinstance(getattr(value, "content", None), list):
        return None
    failed = getattr(value, "is_error", getattr(value, "isError", None))
    return failed if isinstance(failed, bool) else None


def _whole(value: Any) -> Any:
    """A list of everything that a function gives with yield."""
    return list(value) if inspect.isgenerator(value) else value


def _as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if _mcp_error(value) is not None:
        blocks = [_get(b, "text") if _get(b, "type") == "text" else f"({_get(b, 'type')}, not shown)" for b in value.content]
        return "\n".join(map(str, blocks)) or _as_text(None)
    if value is None:
        return "Done. There was no output."
    if not isinstance(value, (dict, list, tuple, int, float)) and isinstance(value := _plain_form(value), str):
        return value  # Without the quotes that JSON would put around it.
    try:
        return json.dumps(value, default=_plain_form, ensure_ascii=False)
    except (TypeError, ValueError, RecursionError):
        return str(value)


def _plain_form(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=str)
    return str(value)
