"""Put the pieces of a streamed answer together, so that it can be read like any other."""

from __future__ import annotations

import inspect
import json
from collections.abc import AsyncIterable, Iterator, Mapping, Sequence
from typing import Any

from ._call import _get, has

# Parts of a message that arrive whole. Other texts arrive in pieces.
_WHOLE = {"id", "type", "role", "name", "index", "signature"}
# What a whole answer consists of.
_PARTS = {"text", "thinking", "tool_use", "message", "reasoning", "function_call"}
_ENDS = {"response.completed", "response.incomplete", "response.failed"}
# A stream without an end broke off, so its last call may be half a call.
_BROKE_OFF = "length"


def as_dict(thing: Any) -> dict[str, Any]:
    if isinstance(thing, Mapping):
        return dict(thing)
    return thing.model_dump(exclude_none=True) if hasattr(thing, "model_dump") else dict(getattr(thing, "__dict__", {"text": thing}))


def joined(pieces: Sequence[Any]) -> Any:
    """The whole answer, made from everything that a stream gave."""
    for piece in pieces:
        kind = str(_get(piece, "type"))
        if has(piece, "choices"):
            return _chat(pieces)
        if has(piece, "candidates"):
            return _gemini(pieces)
        if kind.startswith("response."):
            return _responses(pieces)
        if kind == "message_start":
            return _anthropic(pieces)
        if has(piece, "message") and has(piece, "done"):
            return _ollama(pieces)
    if not pieces:
        return {"role": "assistant", "content": []}
    raise TypeError(not_whole(pieces[0], listed=True))


def not_whole(thing: Any, listed: bool = False) -> str:
    """What to pass to run_tools instead of this."""
    kind = type(thing).__name__
    what = f"run_tools takes the whole answer from the model, not {f'a list of {kind}' if listed else kind}. "
    whole = "Pass the response as the provider's package gave it"
    if inspect.isawaitable(thing):
        return f"{what}Put await in front of the call to the model"
    if listed and any(has(thing, part) for part in ("choices", "candidates", "output", "stop_reason")):
        return f"{what}Pass the answer by itself, not in a list"
    if any(has(thing, part) for part in ("tool_calls", "function", "arguments", "finish_reason", "role")) or _get(thing, "type") in _PARTS:
        return (
            f"{what}{whole}, not a part of it such as response.choices[0].message. "
            "A part doesn't say whether the answer was cut off. If you do want to run a single call, use run_tool"
        )
    if isinstance(thing, (Iterator, AsyncIterable)) or (hasattr(thing, "__iter__") and not isinstance(thing, (str, bytes, Mapping))):
        return f"{what}For a stream, collect its pieces in a list and pass that"
    return f"{what}{whole}, or a list of all the pieces of a stream"


def _add(message: dict[str, Any], piece: Any) -> None:
    for key, value in as_dict(piece).items():
        old = message.get(key)
        if value is None or (old and key in _WHOLE):
            continue
        both = type(old) is type(value) and isinstance(value, (str, list))
        message[key] = old + value if both else value


def _chat(pieces: Sequence[Any]) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": None}
    calls: list[dict[str, Any]] = []
    latest: dict[Any, dict[str, Any]] = {}  # The last call at each index.
    stop = usage = None
    for piece in pieces:
        usage = _get(piece, "usage") or usage
        choice = next((choice for choice in _get(piece, "choices") or [] if not _get(choice, "index")), None)
        if _get(choice, "message") is not None and _get(choice, "delta") is None:
            raise TypeError(not_whole(piece, listed=True))
        stop = _get(choice, "finish_reason") or stop
        delta = as_dict(_get(choice, "delta") or {})
        for part in delta.pop("tool_calls", None) or []:
            _add_to_call(calls, latest, as_dict(part))
        _add(message, delta)
    for call in calls:
        call.setdefault("type", "function")  # Some services leave it out, and refuse a conversation without it.
    if calls:
        message |= {"content": message["content"] or None, "tool_calls": calls}
    return {"choices": [{"message": message, "finish_reason": stop or _BROKE_OFF}], "usage": usage}


def _add_to_call(calls: list[dict[str, Any]], latest: dict[Any, dict[str, Any]], part: dict[str, Any]) -> None:
    index, new = part.pop("index", None), as_dict(part.pop("function", None) or {})
    call = latest.get(index)
    if call is None or _is_another(call, part.get("id"), new):
        call = {"function": {"name": "", "arguments": ""}}
        calls.append(call)
    latest[index] = latest[None] = call
    function = call["function"]
    name = new.pop("name", None) or ""
    if name != function["name"]:
        function["name"] += name
    _add(function, new)
    _add(call, {key: value for key, value in part.items() if value})


def _is_another(call: dict[str, Any], id: Any, new: dict[str, Any]) -> bool:
    """Whether this piece starts another call. Some services give every call the same index, or none."""
    if not new.get("name"):
        return False
    if id and call.get("id"):
        return bool(id != call["id"])
    name, args = call["function"]["name"], call["function"]["arguments"]
    return bool(args and (new["name"] != name or (new.get("arguments") and _is_whole(args))))


def _is_whole(args: Any) -> bool:
    try:
        return not isinstance(args, str) or isinstance(json.loads(args), dict)
    except (ValueError, RecursionError):
        return False


def _ollama(pieces: Sequence[Any]) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": ""}
    answer: dict[str, Any] = {"message": message, "done_reason": _BROKE_OFF}
    for piece in pieces:
        _add(message, _get(piece, "message") or {})
        if _get(piece, "done"):
            answer |= {"done_reason": _get(piece, "done_reason") or "stop", "eval_count": _get(piece, "eval_count")}
    return answer


def _anthropic(events: Sequence[Any]) -> dict[str, Any]:
    blocks: dict[Any, dict[str, Any]] = {}
    inputs: dict[Any, str] = {}
    stop, usage = None, None
    for event in events:
        kind, index = _get(event, "type"), _get(event, "index")
        if kind == "content_block_start":
            blocks[index] = as_dict(_get(event, "content_block"))
        elif kind == "content_block_delta" and index in blocks:
            delta = as_dict(_get(event, "delta"))
            delta.pop("type", None)
            inputs[index] = inputs.get(index, "") + (delta.pop("partial_json", None) or "")
            if citation := delta.pop("citation", None):
                delta["citations"] = [citation]
            _add(blocks[index], delta)
        elif kind == "message_delta":
            stop, usage = _get(_get(event, "delta"), "stop_reason") or stop, _get(event, "usage") or usage
    for index, text in inputs.items():
        if text:
            blocks[index]["input"] = json.loads(text) if _is_whole(text) else text
    return {"role": "assistant", "content": list(blocks.values()), "stop_reason": stop or "max_tokens", "usage": usage}


def _responses(events: Sequence[Any]) -> Any:
    done: dict[Any, Any] = {}
    begun: dict[Any, Any] = {}
    for event in events:
        kind, index = _get(event, "type"), _get(event, "output_index")
        if kind in _ENDS:
            return _get(event, "response")
        if kind == "response.output_item.added":
            begun[index] = _get(event, "item")
        elif kind == "response.output_item.done":
            begun.pop(index, None)
            done[index] = _get(event, "item")
    return {"output": [*done.values(), *list(begun.values())[:1]], "status": "incomplete"}


def _gemini(pieces: Sequence[Any]) -> dict[str, Any]:
    parts: list[Any] = []
    stop = None
    for piece in pieces:
        candidate = next((one for one in _get(piece, "candidates") or [] if not _get(one, "index")), None)
        stop = _get(candidate, "finish_reason") or _get(candidate, "finishReason") or stop
        for part in _get(_get(candidate, "content"), "parts") or []:
            call = _get(part, "function_call") or _get(part, "functionCall")
            if any(_get(call, name) for name in ("partial_args", "partialArgs", "will_continue", "willContinue")):
                raise TypeError("callfix can't put a Gemini call together from pieces. Turn off stream_function_call_arguments")
            said = as_dict(part)
            if parts and _is_text(said) and _is_text(parts[-1]) and said.get("thought") == parts[-1].get("thought"):
                parts[-1] = {**parts[-1], "text": parts[-1]["text"] + said["text"]}
            elif any(said.values()):
                parts.append(said if _is_text(said) else part)
    return {"candidates": [{"content": {"role": "model", "parts": parts}, "finish_reason": stop or _BROKE_OFF}]}


def _is_text(part: Any) -> bool:
    return isinstance(part, dict) and "text" in part and part.keys() <= {"text", "thought"}
