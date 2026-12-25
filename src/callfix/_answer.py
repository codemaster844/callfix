"""Take a model's whole answer, run every tool it asks for, and return the messages to add."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any, NamedTuple

from . import _tally
from ._call import Checked, Reply, Schemas, Tools, _by_name, _get, _open, _read_args, _reply, cut_off, has, log, run_tool, run_tool_async
from ._names import LONGEST
from ._stream import as_dict, joined
from ._text import find_calls, search
from ._types import Misfit

# What a message has besides the words and calls for the user.
_NOT_SAID = {"role", "id", "type", "status", "phase", "thinking", "reasoning", "reasoning_content", "reasoning_details"}
# An answer that is really empty still takes a few tokens.
_NEARLY_NOTHING = 10

# Why an answer stopped, when the last call in it may be incomplete.
_CUT = {"length", "max_tokens", "model_context_window_exceeded", "server_timeout", "content_filter", "error"}

_MALFORMED = "Nothing was run, because your tool call could not be read. Send it again. If it is long, do the work in smaller parts."
_LOST = (
    "Your last answer arrived empty. If you called a tool, nothing was run, because the call was not valid JSON or had a wrong name. "
    'Call it again, and write every " inside a text as \\" and every new line as \\n. If you are done, answer in words.'
)
_CUT_EMPTY = "Your last answer was cut off before anything arrived, and nothing was run. Do the work in smaller parts, or give a shorter answer."

Find = Callable[[Any], list[dict[str, Any]]]


class _Answer(NamedTuple):
    calls: list[Any]
    refused: int  # How many calls, counted from the end, must not run.
    messages: Callable[[list[Reply]], list[Any]]


def run_tools(response: Any, tools: Tools, schemas: Schemas = None, *, in_text: bool = False) -> list[Any]:
    """Run every tool the model asked for, and return the messages to add to the conversation.

    response: the whole answer, as OpenAI, Anthropic, Gemini or Ollama gives it. For a stream, a list of all its pieces.
    tools: your functions, as a list or as a dict of name to function.
    schemas: the tool descriptions you send to the model. Only needed if your functions have no type hints.
    in_text: also run calls that a model wrote in its text, for example because of describe(tools).

    The list holds the model's own message and the results, in the order the provider wants. It is
    empty when the model asked for no tool, which means that its answer is final.
    """
    tools, schemas = _by_name(tools), list(schemas or ())
    answer = _read_all(response, lambda text: _in_text(text, tools, schemas, in_text))
    whole = len(answer.calls) - answer.refused
    replies = [run_tool(call, tools, schemas) for call in answer.calls[:whole]]
    return answer.messages(replies + [_refuse(call) for call in answer.calls[whole:]])


async def run_tools_async(response: Any, tools: Tools, schemas: Schemas = None, *, in_text: bool = False) -> list[Any]:
    """The same as run_tools, for async functions. The tools of one answer run at the same time."""
    tools, schemas = _by_name(tools), list(schemas or ())
    answer = _read_all(response, lambda text: _in_text(text, tools, schemas, in_text))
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


def _read_all(response: Any, find: Find) -> _Answer:
    if isinstance(response, (list, tuple)):
        _tally.mark("stream")
        response = joined(response)
    answer = _read(response, find)
    if answer.calls or not (lost := _lost(response)):
        return answer
    _tally.add("calls", "sent_back")
    log.warning("The model's answer arrived empty, though it wrote something. A broken tool call may be lost, so the model is asked to send it again.")
    return _Answer([], 0, lambda replies: [{"role": "user", "content": lost}])


def _lost(response: Any) -> str | None:
    """What to tell a model that wrote something which isn't in its answer. Ollama leaves out a call that it can't read, without a word."""
    usage = _get(response, "usage")
    written = _get(response, "eval_count") or _get(usage, "completion_tokens") or _get(usage, "output_tokens")
    details = _get(usage, "completion_tokens_details") or _get(usage, "output_tokens_details")
    thought = _get(details, "reasoning_tokens")
    if not isinstance(written, int) or written - (thought if isinstance(thought, int) else 0) <= _NEARLY_NOTHING:
        return None
    choices = _get(response, "choices")
    choice = choices[0] if isinstance(choices, list) and choices else None
    message = _get(choice, "message") if choice is not None else _get(response, "message")
    stop = _get(response, "stop_reason") or _get(choice, "finish_reason") or _get(response, "done_reason")
    if stop in ("refusal", "content_filter"):
        return None
    parts = [message] if message is not None else _get(response, "content") or _get(response, "output") or []
    if not all(_says_nothing(part) for part in parts):
        return None
    return _CUT_EMPTY if stop in _CUT or _get(response, "status") == "incomplete" else _LOST


def _says_nothing(part: Any) -> bool:
    """Whether a message, or a part of one, holds nothing but thoughts."""
    if _get(part, "type") in ("thinking", "redacted_thinking", "reasoning"):
        return True
    fields = {key: value for key, value in as_dict(part).items() if key not in _NOT_SAID}
    if isinstance(content := fields.get("content"), list):
        return all(_says_nothing(piece) for piece in content)
    return not any(value.strip() if isinstance(value, str) else value for value in fields.values())


def _read(response: Any, find: Find) -> _Answer:
    _tally.mark("whole_answer")
    if has(response, "choices"):  # OpenAI chat, and the many services that copy it
        choice = (_get(response, "choices") or [None])[0]
        return _from_chat(_get(choice, "message"), _get(choice, "finish_reason"), find)
    if _get(response, "message") is not None:  # Ollama
        return _from_chat(_get(response, "message"), _get(response, "done_reason"), find)
    content, stop = _get(response, "content"), _get(response, "stop_reason")
    if (isinstance(content, list) or content is None) and _get(response, "role") == "assistant":  # Anthropic
        return _from_anthropic(content or [], stop)
    if isinstance(output := _get(response, "output"), list):  # OpenAI, the Responses API
        calls = [item for item in output if _get(item, "type") == "function_call"]
        cut = _get(response, "status") not in (None, "completed")
        said = [_with_json(item) for item in output]
        return _Answer(calls, _last(cut, calls, output), lambda replies: [*said, *replies] if replies else [])
    if has(response, "candidates"):  # Gemini
        return _from_gemini((_get(response, "candidates") or [None])[0])
    raise TypeError(
        f"run_tools takes the whole answer from the model, not {type(response).__name__}. "
        "For a stream, collect its pieces in a list and pass that. For a single call, use run_tool"
    )


def _last(cut: bool, calls: list[Any], items: list[Any]) -> int:
    """1 if the last call has to be refused: the answer was cut off, and nothing came after the call."""
    return int(cut and bool(calls) and calls[-1] is items[-1])


def _from_anthropic(content: list[Any], stop: Any) -> _Answer:
    # After a refusal, a call may be incomplete, and Claude won't go on with this conversation.
    calls = [block for block in content if _get(block, "type") == "tool_use"] if stop != "refusal" else []
    said = {"role": "assistant", "content": [_with_input(block) for block in content]}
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


def _from_chat(message: Any, stop: Any, find: Find) -> _Answer:
    asked = list(_get(message, "tool_calls") or [])
    calls = [call for call in asked if has(_get(call, "function"), "name")]
    found = [] if asked else find(_get(message, "content"))
    if found:
        return _Answer(found, _last(stop in _CUT, found, found), lambda replies: [message, _in_words(replies)])
    said = message
    if any(_unreadable(_get(call, "function")) for call in calls):
        new = [as_dict(call) for call in asked]
        new = [{**call, "function": as_dict(_with_json(call["function"]))} if "function" in call else call for call in new]
        said = {**as_dict(said), "tool_calls": new}
    return _Answer(calls, _last(stop in _CUT, calls, asked), lambda replies: [said, *replies] if replies else [])


def _in_words(replies: list[Reply]) -> dict[str, Any]:
    """The results as a message from the user, because a model that writes calls as text may have no other place for them."""
    return {"role": "user", "content": "\n".join(f"<tool_response>\n{reply.text}\n</tool_response>" for reply in replies)}


def _unreadable(function: Any) -> bool:
    args = _get(function, "arguments")
    try:
        return isinstance(args, str) and not isinstance(json.loads(args), dict)
    except (ValueError, RecursionError):
        return True


def _with_input(block: Any) -> Any:
    """The block with a dict as its input. A stream can hold a broken one, which arrives as text."""
    if not isinstance(text := _get(block, "input"), str):
        return block
    return {**as_dict(block), "input": json.loads(_with_json({"arguments": text})["arguments"])}


def _with_json(function: Any) -> Any:
    """The call with valid JSON as its arguments, because some servers refuse a conversation without it."""
    if not _unreadable(function):
        return function
    try:
        args = _read_args(_get(function, "arguments"), [], [])
    except Misfit:
        args = {}
    return {**as_dict(function), "arguments": json.dumps(args, default=str)}
