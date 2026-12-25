"""A streamed answer, given as a list of its pieces, works like a whole one."""

import json
from types import SimpleNamespace

import pytest

from callfix import run_tools

ran = []


def write(path: str, content: str = "") -> str:
    ran.append((path, content))
    return f"wrote {path}"


def now() -> str:
    ran.append("now")
    return "noon"


TOOLS = [write, now]


@pytest.fixture(autouse=True)
def clear():
    ran.clear()


def results(new):
    return [message["content"] for message in new if message["role"] == "tool"]


# OpenAI chat


def chat(*deltas, stop="tool_calls"):
    chunks = [{"choices": [{"index": 0, "delta": delta, "finish_reason": None}]} for delta in deltas]
    end = [{"choices": [{"index": 0, "delta": {}, "finish_reason": stop}]}] if stop else []
    return [*chunks, *end, {"choices": [], "usage": {"completion_tokens": 40}}]


def part(arguments="", name=None, index=0, id=None, **more):
    function = {"arguments": arguments, **({"name": name} if name else {})}
    place = {} if index is None else {"index": index}
    return {"tool_calls": [{**place, **({"id": id, "type": "function"} if id else {}), "function": function, **more}]}


def test_chat():
    stream = chat(
        {"role": "assistant", "content": "I will "},
        {"content": "write."},
        part(name="write", id="a"),
        part('{"path": "a.t'),
        part('xt", "content": 5,}'),
        part("{}", name="now", index=1, id="b"),
    )
    said, *replies = run_tools(stream, TOOLS)
    assert ran == [("a.txt", "5"), "now"]
    assert said["content"] == "I will write."
    first, second = said["tool_calls"]
    assert first["id"] == "a" and first["type"] == "function" and json.loads(first["function"]["arguments"])["path"] == "a.txt"
    assert "index" not in first and second["function"] == {"name": "now", "arguments": "{}"}
    assert [(r["tool_call_id"], r["content"]) for r in replies] == [("a", "wrote a.txt"), ("b", "noon")]


A, B = '{"path": "a"}', '{"path": "b"}'


@pytest.mark.parametrize(
    "deltas",
    [
        [part(A, "write", 0, "a"), part(B, "write", 0, "b")],  # every call has index 0
        [part(A, "write", None, "a"), part(B, "write", None, "b")],  # no index
        [part(A, "write", 0), part(B, "write", 0)],  # no id either
        [part(A[:5], "write", 0, "a"), part(A[5:], None, None), part(B, "write", 1, "b")],  # an index only at the start
        [part(A[:5], "write", 0, "a"), part(A[5:], "write", 0, "a"), part(B, "write", 1, "b")],  # the name again and again
        [part(A[:5], "write", 0, "a"), part(A[5:], None, 0, "x"), part(B, "write", 1, "b")],  # a new id in every piece
        [part("", "wri", 0, "a"), part("", "te", 0), part(A, None, 0), part(B, "write", 1, "b")],  # a name in pieces
        [{"tool_calls": part(A, "write", 0, "a")["tool_calls"] + part(B, "write", 1, "b")["tool_calls"]}],
    ],
)
def test_the_ways_in_which_services_number_calls(deltas):
    said, *_ = run_tools(chat(*deltas), TOOLS)
    assert ran == [("a", ""), ("b", "")]
    assert len(said["tool_calls"]) == 2 and said["tool_calls"][0].get("id") in ("a", None)
    assert all(call["type"] == "function" for call in said["tool_calls"])


def test_what_else_a_service_adds_is_kept():
    deltas = [{"reasoning_content": "Hm"}, {"reasoning_content": "m."}, {"reasoning_details": [1]}, {"reasoning_details": [2]}]
    said = run_tools(chat(*deltas, part("{}", "now", 0, "a", extra_content={"google": {"thought_signature": "s"}})), TOOLS)[0]
    assert said["reasoning_content"] == "Hmm." and said["reasoning_details"] == [1, 2]
    assert said["tool_calls"][0]["extra_content"] == {"google": {"thought_signature": "s"}}


@pytest.mark.parametrize("stop", ["length", None])
def test_a_call_that_was_cut_off(stop):
    for arguments in ('{"path": "a.txt", "content": "half', '{"path": "a.txt"}'):
        (reply,) = results(run_tools(chat(part(arguments, "write", 0, "a"), stop=stop), TOOLS))
        assert ran == [] and "cut off" in reply


def test_the_final_answer():
    assert run_tools(chat({"content": "All "}, {"content": "done."}, stop="stop"), TOOLS) == []
    assert run_tools([], TOOLS) == []


def test_an_empty_answer_that_took_tokens():
    assert "arrived empty" in run_tools(chat({"content": ""}, stop="stop"), TOOLS)[0]["content"]


def test_a_call_written_in_the_text():
    stream = chat({"content": "<tool_call>\n"}, {"content": '{"name": "now", "argu'}, {"content": 'ments": {}}\n</tool_call>'}, stop="stop")
    assert "noon" in run_tools(stream, TOOLS, in_text=True)[1]["content"] and ran == ["now"]


# The others


def claude(*events, stop="tool_use"):
    end = {"type": "message_delta", "delta": {"stop_reason": stop}, "usage": {"output_tokens": 40}}
    return [{"type": "message_start", "message": {"role": "assistant", "content": []}}, *events, *([end, {"type": "message_stop"}] if stop else [])]


def block(index, start, *deltas):
    yield {"type": "content_block_start", "index": index, "content_block": start}
    yield from ({"type": "content_block_delta", "index": index, "delta": delta} for delta in deltas)
    yield {"type": "content_block_stop", "index": index}


def asked(index, id, name, *pieces):
    start = {"type": "tool_use", "id": id, "name": name, "input": {}}
    return block(index, start, *({"type": "input_json_delta", "partial_json": piece} for piece in pieces))


THOUGHT = block(
    0,
    {"type": "thinking", "thinking": "", "signature": ""},
    {"type": "thinking_delta", "thinking": "Let me "},
    {"type": "thinking_delta", "thinking": "see."},
    {"type": "signature_delta", "signature": "sig"},
)


def test_anthropic():
    stream = claude(*THOUGHT, *asked(1, "a", "write", "", '{"path": "a.', 'txt"}'), *asked(2, "b", "now", ""), *asked(3, "c", "write", '{"path": "c",}'))
    said, replies = run_tools(stream, TOOLS)
    assert ran == [("a.txt", ""), "now", ("c", "")]
    assert said["content"][0] == {"type": "thinking", "thinking": "Let me see.", "signature": "sig"}
    assert [block["input"] for block in said["content"][1:]] == [{"path": "a.txt"}, {}, {"path": "c"}]
    assert [reply["tool_use_id"] for reply in replies["content"]] == ["a", "b", "c"]


@pytest.mark.parametrize("stop", ["max_tokens", None])
def test_half_a_call_from_anthropic(stop):
    said, replies = run_tools(claude(*asked(0, "a", "write", '{"path": "a.txt", "content": "ha'), stop=stop), TOOLS)
    assert ran == [] and "cut off" in replies["content"][0]["content"]
    assert isinstance(said["content"][0]["input"], dict)


def test_broken_json_from_anthropic():
    said, replies = run_tools(claude(*asked(0, "a", "write", '{"path": "a" "b"}')), TOOLS)
    assert ran == [] and replies["content"][0]["is_error"] and said["content"][0]["input"] == {}


def item(**more):
    return {"type": "function_call", "call_id": "a", "name": "write", "arguments": '{"path": "a.txt"}', **more}


def test_openai_responses():
    begun = {"type": "response.output_item.added", "output_index": 0, "item": item(arguments="")}
    done = {"type": "response.output_item.done", "output_index": 0, "item": item()}
    end = {"type": "response.completed", "response": {"output": [item()], "status": "completed"}}
    start = {"type": "response.created", "response": {"output": [], "status": "in_progress"}}
    assert run_tools([start, begun, done, end], TOOLS)[1]["output"] == "wrote a.txt"
    assert ran == [("a.txt", "")]
    for broken in ([start, begun], [start, begun, done]):
        assert "cut off" in run_tools(broken, TOOLS)[1]["output"]
    assert len(ran) == 1


def test_ollama():
    call = {"function": {"name": "write", "arguments": {"path": "a.txt"}}}
    pieces = [{"message": {"role": "assistant", **m}, "done": False} for m in ({"thinking": "Hm"}, {"content": "I "}, {"content": "will"})]
    pieces += [{"message": {"role": "assistant", "content": "", "tool_calls": [c]}, "done": False} for c in (call, {"function": {"name": "now"}})]
    end = {"message": {"role": "assistant", "content": ""}, "done": True, "done_reason": "stop", "eval_count": 40}
    said, *_ = run_tools([*pieces, end], TOOLS)
    assert ran == [("a.txt", ""), "now"]
    assert (said["thinking"], said["content"], len(said["tool_calls"])) == ("Hm", "I will", 2)
    assert "cut off" in results(run_tools(pieces, TOOLS))[1]
    assert "arrived empty" in run_tools([end], TOOLS)[0]["content"]


def test_gemini():
    def piece(*parts, **more):
        return {"candidates": [{"content": {"role": "model", "parts": list(parts)}, **more}]}

    call = {"functionCall": {"name": "write", "args": {"path": "a.txt"}}, "thoughtSignature": "s"}
    stream = [piece({"text": "I "}), piece({"text": "will"}), piece(call), piece({"text": ""}, finishReason="STOP")]
    said, _ = run_tools(stream, TOOLS)
    assert ran == [("a.txt", "")]
    assert said == {"role": "model", "parts": [{"text": "I will"}, call]}
    run_tools(stream[:3], TOOLS)
    assert len(ran) == 1
    with pytest.raises(TypeError, match="stream_function_call_arguments"):
        run_tools([piece({"functionCall": {"name": "write", "willContinue": True}})], TOOLS)


def test_something_else():
    for wrong in ([{"type": "text", "text": "Hi"}], [1], [{"role": "user", "content": "Hi"}]):
        with pytest.raises(TypeError, match="takes the whole answer"):
            run_tools(wrong, TOOLS)
    with pytest.raises(TypeError, match="collect its pieces in a list"):
        run_tools(iter(chat()), TOOLS)


# With the types of the real packages


def test_the_real_types():
    types = pytest.importorskip("openai.types.chat")
    stream = chat({"role": "assistant"}, part(A[:4], "write", 0, "a"), part(A[4:]))
    chunks = [
        types.ChatCompletionChunk.model_validate({"id": "x", "created": 1, "model": "m", "object": "chat.completion.chunk", **c, "usage": None}) for c in stream
    ]
    assert run_tools(chunks, TOOLS) == run_tools(stream, TOOLS)
    assert ran == [("a", "")] * 2

    anthropic = pytest.importorskip("anthropic")
    pydantic = pytest.importorskip("pydantic")
    message = {"id": "m", "type": "message", "role": "assistant", "content": [], "model": "m", "stop_reason": None, "stop_sequence": None}
    message["usage"] = {"input_tokens": 1, "output_tokens": 1}
    events = [{"type": "message_start", "message": message}, *claude(*asked(0, "a", "write", A[:4], A[4:]))[1:]]
    kind = pydantic.TypeAdapter(anthropic.types.RawMessageStreamEvent)
    said, replies = run_tools([kind.validate_python(event) for event in events], TOOLS)
    pydantic.TypeAdapter(list[anthropic.types.MessageParam]).validate_python([said, replies])
    assert said["content"] == [{"type": "tool_use", "id": "a", "name": "write", "input": {"path": "a"}}]

    ollama = pytest.importorskip("ollama")
    call = {"function": {"name": "write", "arguments": {"path": "a"}}}
    said, _ = run_tools([ollama.ChatResponse(message={"role": "assistant", "tool_calls": [call]}, done=True, done_reason="stop")], TOOLS)
    assert ollama.Message(**said).tool_calls[0].function.arguments == {"path": "a"}

    genai = pytest.importorskip("google.genai.types")
    part_ = genai.Part(function_call=genai.FunctionCall(name="write", args={"path": "a"}), thought_signature=b"s")
    pieces = [genai.Content(role="model", parts=[genai.Part(text="Hi")]), genai.Content(role="model", parts=[part_])]
    answers = [genai.GenerateContentResponse(candidates=[genai.Candidate(content=c, finish_reason=s)]) for c, s in zip(pieces, (None, "STOP"), strict=True)]
    said, _ = run_tools(answers, TOOLS)
    assert genai.Content.model_validate(said).parts == [genai.Part(text="Hi"), part_]
    assert ran == [("a", "")] * 5


def test_plain_objects():
    call = SimpleNamespace(index=0, id="a", type="function", function=SimpleNamespace(name="write", arguments=A))
    delta = SimpleNamespace(role="assistant", content=None, tool_calls=[call])
    chunk = SimpleNamespace(choices=[SimpleNamespace(index=0, delta=delta, finish_reason="tool_calls")], usage=None)
    assert results(run_tools([chunk], TOOLS)) == ["wrote a"]
