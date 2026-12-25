"""Take a model's whole answer, run every tool it asks for, and return the messages to add."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

from . import _tally
from ._call import Checked, Reply, Schemas, Tools, _by_name, _get, _open, _read_args, _reply, cut_off, has, log, run_tool, run_tool_async
from ._names import LONGEST
from ._text import find_calls, search
from ._types import Misfit

# Why an answer stopped, when the last call in it may be incomplete.
_CUT = {"length", "max_tokens", "model_context_window_exceeded", "server_timeout", "content_filter", "error"}

_MALFORMED = "Nothing was run, because your tool call could not be read. Send it again. If it is long, do the work in smaller parts."


Find = Callable[[Any], list[dict[str, Any]]]


class _Answer(NamedTuple):
    calls: list[Any]
    refused: int  # How many calls, counted from the end, must not run.
    messages: Callable[[list[Reply]], list[Any]]


def run_tools(response: Any, tools: Tools, schemas: Schemas = None, *, in_text: bool = False) -> list[Any]:
    """Run every tool the model asked for, and return the messages to add to the conversation.

    response: the whole answer, as OpenAI, Anthropic, Gemini or Ollama gives it, not a stream.
    tools: your functions, as a list or as a dict of name to function.
    schemas: the tool descriptions you send to the model. Only needed if your functions have no type hints.
    in_text: also look for calls that a small model wrote in its text.

    The list holds the model's own message and the results, in the order the provider wants. It is
    empty when the model asked for no tool, which means that its answer is final.
    """
    tools, schemas = _by_name(tools), list(schemas or ())
    answer = _read(response, lambda text: _in_text(text, tools, schemas, in_text))
    whole = len(answer.calls) - answer.refused
    replies = [run_tool(call, tools, schemas) for call in answer.calls[:whole]]
    return answer.messages(replies + [_refuse(call) for call in answer.calls[whole:]])


async def run_tools_async(response: Any, tools: Tools, schemas: Schemas = None, *, in_text: bool = False) -> list[Any]:
    """The same as run_tools, for async functions. The tools of one answer run at the same time."""
    tools, schemas = _by_name(tools), list(schemas or ())
    answer = _read(response, lambda text: _in_text(text, tools, schemas, in_text))
    whole = len(answer.calls) - answer.refused
    replies = await asyncio.gather(*(run_tool_async(call, tools, schemas) for call in answer.calls[:whole]))
    return answer.messages([*replies, *(_refuse(call) for call in answer.calls[whole:])])


def _in_text(text: Any, tools: Tools, schemas: Schemas, wanted: bool) -> list[dict[str, Any]]:
    if wanted:
        return find_calls(text, tools, schemas)
    if search(text, tools, schemas):
        log.warning("The model wrote a tool call in its text, and it was not run. To run such calls, use run_tools(..., in_text=True).")
    return []


def _refuse(call: Any) -> Reply:
    _tally.add("calls", "cut_off")
    opened = _open(call)
    name = str(opened.name)[:LONGEST]
    log.warning("%s was not run, because the answer was cut off. If this happens often, raise the limit on its length.", name)
    return _reply(opened, Checked(name, {}, None, [], cut_off(name)))


def _read(response: Any, find: Find) -> _Answer:
    _tally.mark("whole_answer")
    if has(response, "choices"):  # OpenAI chat, and the many services that copy it
        choice = (_get(response, "choices") or [None])[0]
        return _from_chat(_get(choice, "message"), _get(choice, "finish_reason"), find, True)
    if _get(response, "message") is not None:  # Ollama
        return _from_chat(_get(response, "message"), _get(response, "done_reason"), find, False)
    content, stop = _get(response, "content"), _get(response, "stop_reason")
    if isinstance(content, list) and _get(response, "role") == "assistant":  # Anthropic
        return _from_anthropic(content, stop)
    if isinstance(output := _get(response, "output"), list):  # OpenAI, the Responses API
        calls = [item for item in output if _get(item, "type") == "function_call"]
        cut = _get(response, "status") == "incomplete"
        said = [_with_json(item) for item in output]
        return _Answer(calls, _last(cut, calls, output), lambda replies: [*said, *replies] if replies else [])
    if has(response, "candidates"):  # Gemini
        return _from_gemini((_get(response, "candidates") or [None])[0])
    raise TypeError(f"run_tools takes the whole answer from the model, not {type(response).__name__}. For a single call, use run_tool")


def _last(cut: bool, calls: list[Any], items: list[Any]) -> int:
    """1 if the last call has to be refused: the answer was cut off, and nothing came after the call."""
    return int(cut and bool(calls) and calls[-1] is items[-1])


def _from_anthropic(content: list[Any], stop: Any) -> _Answer:
    # After a refusal, a call may be incomplete, and Claude won't go on with this conversation.
    calls = [block for block in content if _get(block, "type") == "tool_use"] if stop != "refusal" else []
    said = {"role": "assistant", "content": content}
    refused = len(calls) if stop == "schema_enforcement_failed" else _last(stop in _CUT, calls, content)

    def messages(replies: list[Reply]) -> list[Any]:
        if replies:
            return [said, {"role": "user", "content": replies}]
        return [said] if stop == "pause_turn" else []  # Claude goes on when it gets its own message back.

    return _Answer(calls, refused, messages)


def _from_gemini(candidate: Any) -> _Answer:
    content = _get(candidate, "content")
    parts = list(_get(content, "parts") or []) if content is not None else []
    calls = [part for part in parts if (_get(part, "function_call") or _get(part, "functionCall")) is not None]
    stop = _get(candidate, "finish_reason") or _get(candidate, "finishReason")
    stop = str(getattr(stop, "value", stop)).lower()
    if stop == "malformed_function_call" and not calls:
        # Gemini leaves out a call it can't read. Without this, the answer looks final and is empty.
        _tally.add("calls", "sent_back")
        log.warning("Gemini made a call that it could not read itself, so the model is asked to send it again.")
        return _Answer([], 0, lambda replies: [{"role": "user", "parts": [{"text": _MALFORMED}]}])
    return _Answer(calls, _last(stop in _CUT, calls, parts), lambda replies: [content, {"role": "user", "parts": replies}] if replies else [])


def _from_chat(message: Any, stop: Any, find: Find, openai: bool) -> _Answer:
    asked = list(_get(message, "tool_calls") or [])
    calls = [call for call in asked if has(_get(call, "function"), "name")]
    found = [] if asked else find(_get(message, "content"))
    if found:
        # Written as real calls, so that the results have something to answer, and the model sees how it is done.
        calls = asked = [_written_call(call) if openai else {"function": call} for call in found]
    said = {"role": "assistant", "content": "", "tool_calls": asked} if found else message
    if any(_unreadable(_get(call, "function")) for call in calls):
        new = [_as_dict(call) for call in asked]
        new = [{**call, "function": _as_dict(_with_json(call["function"]))} if "function" in call else call for call in new]
        said = {**_as_dict(said), "tool_calls": new}
    return _Answer(calls, _last(stop in _CUT, calls, asked), lambda replies: [said, *replies] if replies else [])


def _unreadable(function: Any) -> bool:
    args = _get(function, "arguments")
    try:
        return isinstance(args, str) and not isinstance(json.loads(args), dict)
    except (ValueError, RecursionError):
        return True


def _written_call(call: dict[str, Any]) -> dict[str, Any]:
    args = call["arguments"]
    function = {**call, "arguments": args if isinstance(args, str) else json.dumps(args, default=str)}
    return {"id": f"call_{uuid.uuid4().hex[:12]}", "type": "function", "function": function}


def _with_json(function: Any) -> Any:
    """The call with valid JSON as its arguments, because some servers refuse a conversation without it."""
    if not _unreadable(function):
        return function
    try:
        args = _read_args(_get(function, "arguments"), [], [])
    except Misfit:
        args = {}
    return {**_as_dict(function), "arguments": json.dumps(args, default=str)}


def _as_dict(thing: Any) -> dict[str, Any]:
    return dict(thing) if isinstance(thing, Mapping) else thing.model_dump(exclude_none=True)
