"""run_tools takes a whole answer, in the types of the real packages."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from callfix import Reply, run_tools, run_tools_async

ran = []


def write(path: str, content: str = "") -> str:
    ran.append((path, content))
    return f"wrote {path}"


def add(a: int, b: int) -> int:
    return a + b


TOOLS = [write, add]


@pytest.fixture(autouse=True)
def _clean():
    ran.clear()


def chat(calls, stop="tool_calls", content=None):
    types = pytest.importorskip("openai.types.chat")
    calls = [{"id": f"c{n}", "type": "function", "function": {"name": name, "arguments": args}} for n, (name, args) in enumerate(calls)]
    message = {"role": "assistant", "content": content, "tool_calls": calls or None}
    choice = {"index": 0, "finish_reason": stop, "message": message}
    return types.ChatCompletion.model_validate({"id": "x", "created": 0, "model": "m", "object": "chat.completion", "choices": [choice]})


def test_openai_chat():
    response = chat([("add", '{"a": 1, "b": "2"}'), ("write", '{"path": "a.py"}')])
    said, first, second = run_tools(response, TOOLS)
    assert said is response.choices[0].message
    assert first == {"role": "tool", "tool_call_id": "c0", "content": "3"}
    assert second == {"role": "tool", "tool_call_id": "c1", "content": "wrote a.py"}
    assert isinstance(first, Reply) and first.fixes
    assert run_tools(response.model_dump(), TOOLS)[1:] == [first, second]


def test_openai_chat_final_answer():
    assert run_tools(chat([], "stop", "Hello"), TOOLS) == []


@pytest.mark.parametrize("stop", ["length", "content_filter"])
def test_openai_chat_cut_off(stop):
    # The JSON is whole, because some servers close it themselves.
    response = chat([("add", '{"a": 1, "b": 2}'), ("write", '{"path": "a.py", "content": "import o"}')], stop)
    _, first, second = run_tools(response, TOOLS)
    assert first["content"] == "3" and not ran
    assert not second.ok and "cut off" in second["content"] and second["tool_call_id"] == "c1"


def test_openai_chat_sends_back_valid_json():
    pydantic = pytest.importorskip("pydantic")
    types = pytest.importorskip("openai.types.chat")
    response = chat([("add", "{'a': 1, 'b': 2,}"), ("write", '{"path": "a.py", "content": "impo'), ("add", '{"a": 1, "b": 5}')])
    said, *replies = run_tools(response, TOOLS)
    pydantic.TypeAdapter(types.ChatCompletionAssistantMessageParam).validate_python(said)
    assert [json.loads(c["function"]["arguments"]) for c in said["tool_calls"]] == [{"a": 1, "b": 2}, {}, {"a": 1, "b": 5}]
    assert [c["id"] for c in said["tool_calls"]] == ["c0", "c1", "c2"]
    assert [r.ok for r in replies] == [True, False, True] and not ran


def test_openai_chat_leaves_other_kinds_of_call_to_you():
    response = chat([("add", "{'a': 1, 'b': 2}")]).model_dump()
    other = {"id": "c9", "type": "custom", "custom": {"name": "sql", "input": "select 1"}}
    response["choices"][0]["message"]["tool_calls"].append(other)
    said, reply = run_tools(response, TOOLS)
    assert reply["content"] == "3" and said["tool_calls"][1] == other and json.loads(said["tool_calls"][0]["function"]["arguments"])


def test_answers_without_anything_in_them():
    for empty in ({"choices": []}, {"choices": None}, {"choices": [{"message": None}]}, {"candidates": None}, {"candidates": [{}]}, {"output": []}):
        assert run_tools(empty, TOOLS) == []
    assert run_tools({"role": "assistant", "content": [], "stop_reason": "end_turn"}, TOOLS) == []


def test_openai_chat_calls_in_text(caplog):
    text = 'I will add.\n<tool_call>{"name": "add", "arguments": {"a": 1, "b": 2}}</tool_call>'
    assert run_tools(chat([], "stop", "I will add."), TOOLS) == [] and not caplog.records
    assert run_tools(chat([], "stop", text), TOOLS) == []
    assert "in_text=True" in caplog.text
    response = chat([], "stop", text + text.replace("1", "5"))
    said, reply = run_tools(response, TOOLS, in_text=True)
    assert said is response.choices[0].message
    assert reply == {"role": "user", "content": "<tool_response>\n3\n</tool_response>\n<tool_response>\n7\n</tool_response>"}
    assert run_tools(chat([], "stop", "Just text"), TOOLS, in_text=True) == []


def responses(output, status="completed"):
    types = pytest.importorskip("openai.types.responses")
    message = {"type": "message", "id": "m", "role": "assistant", "status": "completed", "content": []}
    calls = [{"type": "function_call", "id": f"f{n}", "call_id": f"c{n}", **call} for n, call in enumerate(output)]
    return types.Response.model_validate(
        {
            "id": "r",
            "created_at": 0,
            "model": "m",
            "object": "response",
            "output": [message, *calls],
            "status": status,
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }
    )


def test_openai_responses():
    response = responses([{"name": "add", "arguments": '{"a": 1, "b": 2}'}])
    message, call, reply = run_tools(response, TOOLS)
    assert [message, call] == response.output
    assert reply == {"type": "function_call_output", "call_id": "c0", "output": "3"}
    assert run_tools(responses([]), TOOLS) == []


@pytest.mark.parametrize("whole", [True, False])
def test_openai_responses_cut_off(whole):
    calls = [{"name": "add", "arguments": '{"a": 1, "b": 2}'}, {"name": "write", "arguments": '{"path": "a"}' if whole else '{"path": "a'}]
    _, _, call, first, second = run_tools(responses(calls, "incomplete"), TOOLS)
    assert first.ok and not second.ok and not ran
    assert isinstance(json.loads(call.arguments if whole else call["arguments"]), dict)
    # The call can say so itself, too.
    calls[1]["status"] = "incomplete"
    assert not run_tools(responses(calls), TOOLS)[-1].ok and not ran


def claude(blocks, stop="tool_use"):
    types = pytest.importorskip("anthropic.types")
    usage = {"input_tokens": 1, "output_tokens": 1}
    message = {"id": "m", "type": "message", "role": "assistant", "model": "m", "content": blocks, "stop_reason": stop, "usage": usage}
    return types.Message.model_validate(message)


def use(id, name, **input):
    return {"type": "tool_use", "id": id, "name": name, "input": input}


TEXT = {"type": "text", "text": "Hi"}


def test_anthropic():
    pydantic = pytest.importorskip("pydantic")
    response = claude([TEXT, use("t1", "add", a=1, b=2), use("t2", "add", a=1)])
    said, results = run_tools(response, TOOLS)
    assert said == {"role": "assistant", "content": response.content}
    assert results["role"] == "user" and results["content"][0] == {"type": "tool_result", "tool_use_id": "t1", "content": "3"}
    assert results["content"][1]["is_error"] and "b is missing" in results["content"][1]["content"]
    from anthropic.types import MessageParam

    pydantic.TypeAdapter(MessageParam).validate_python({**results, "content": [dict(r) for r in results["content"]]})
    assert run_tools(claude([TEXT], "end_turn"), TOOLS) == []


def test_anthropic_cut_off():
    # Anthropic gives the half call as a dict, so nothing in the call itself shows that it was cut off.
    blocks = [use("t1", "add", a=1, b=2), use("t2", "write", path="app.py", content="import o")]
    for stop in ("max_tokens", "model_context_window_exceeded"):
        first, second = run_tools(claude(blocks, stop), TOOLS)[1]["content"]
        assert first["content"] == "3" and second["is_error"] and "cut off" in second["content"] and not ran
    # Text after the call shows that the call was finished.
    assert run_tools(claude([use("t2", "write", path="a"), TEXT], "max_tokens"), TOOLS)[1]["content"][0].ok


def test_anthropic_other_reasons_to_stop():
    blocks = [use("t1", "write", path="a"), use("t2", "write", path="b")]
    results = run_tools(claude(blocks, "schema_enforcement_failed"), TOOLS)[1]["content"]
    assert [r["is_error"] for r in results] == [True, True] and not ran
    assert run_tools(claude(blocks, "refusal"), TOOLS) == [] and not ran
    paused = claude([TEXT], "pause_turn")
    assert run_tools(paused, TOOLS) == [{"role": "assistant", "content": paused.content}]


def test_ollama():
    ollama = pytest.importorskip("ollama")
    message = {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "add", "arguments": {"a": "1", "b": 2}}}]}
    response = ollama.ChatResponse(model="m", message=message, done=True, done_reason="stop")
    said, reply = run_tools(response, TOOLS)
    assert said is response.message and reply == {"role": "tool", "tool_name": "add", "content": "3"}
    response.done_reason = "length"
    assert not run_tools(response, TOOLS)[1].ok
    written = ollama.ChatResponse(model="m", message={"role": "assistant", "content": '{"name": "add", "arguments": {"a": 1, "b": 2}}'})
    said, reply = run_tools(written, TOOLS, in_text=True)
    assert said is written.message and "\n3\n" in reply["content"]


def gemini(parts, stop="STOP"):
    types = pytest.importorskip("google.genai.types")
    content = {"role": "model", "parts": parts} if parts is not None else None
    return types.GenerateContentResponse.model_validate({"candidates": [{"content": content, "finish_reason": stop}]})


def test_gemini():
    calls = [{"function_call": {"name": "add", "args": {"a": 1, "b": 2}}}, {"function_call": {"name": "write", "args": {"path": "a"}}}]
    response = gemini([{"text": "Hi"}, *calls])
    from google.genai import types

    said, results = run_tools(response, TOOLS)
    assert said is response.candidates[0].content
    answers = [p.function_response.response for p in types.Content(**results).parts]
    assert answers == [{"result": "3"}, {"result": "wrote a"}]
    ran.clear()
    assert [r.ok for r in run_tools(gemini(calls, "MAX_TOKENS"), TOOLS)[1]["parts"]] == [True, False] and not ran
    assert run_tools(gemini([{"text": "Hi"}]), TOOLS) == []


def test_gemini_as_plain_dicts():
    part = {"functionCall": {"id": "f1", "name": "write", "args": {"path": "a"}}}
    answer = {"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}
    expected = {"function_response": {"id": "f1", "name": "write", "response": {"result": "wrote a"}}}
    assert run_tools({"candidates": [answer]}, TOOLS) == [answer["content"], {"role": "user", "parts": [expected]}]
    assert not run_tools({"candidates": [{**answer, "finishReason": "MAX_TOKENS"}]}, TOOLS)[1]["parts"][0].ok
    call = {"function_call": {"name": "add", "args": {"a": 1, "b": 2}}}
    assert run_tools(gemini([call]).model_dump(), TOOLS)[1]["parts"] == [{"function_response": {"name": "add", "response": {"result": "3"}}}]


def test_a_call_without_a_name():
    response = {"choices": [{"message": {"tool_calls": [{"id": "c", "type": "function", "function": {"name": None, "arguments": "{}"}}]}}]}
    assert "no tool called" in run_tools(response, TOOLS)[1]["content"]


@pytest.mark.parametrize("parts", [None, [], [{"text": ""}]])
def test_gemini_call_that_gemini_could_not_read(parts):
    new = run_tools(gemini(parts, "MALFORMED_FUNCTION_CALL"), TOOLS)
    from google.genai import types

    assert "Send it again" in types.Content(**new[0]).parts[0].text and len(new) == 1
    assert run_tools(gemini(parts, "SAFETY"), TOOLS) == []


def test_async_tools_run_at_the_same_time():
    waiting = []

    async def meet(n: int) -> int:
        waiting.append(n)
        while len(waiting) < 2:
            await asyncio.sleep(0)
        return n

    response = chat([("meet", '{"n": 1}'), ("meet", '{"n": 2}')])
    new = asyncio.run(asyncio.wait_for(run_tools_async(response, [meet]), 5))
    assert [m["content"] for m in new[1:]] == ["1", "2"]


def test_wrong_use_is_an_error():
    with pytest.raises(TypeError, match="use run_tool"):
        run_tools({"name": "add", "arguments": {}}, TOOLS)
    with pytest.raises(TypeError, match="takes the whole answer"):
        run_tools(None, TOOLS)


def test_tools_and_schemas_can_be_iterators():
    response = chat([("loose", '{"n": "1"}'), ("loose", '{"n": "2"}')])

    def loose(n):
        return [n]

    schema = {"type": "function", "function": {"name": "loose", "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}}}}
    assert [m["content"] for m in run_tools(response, iter([loose]), iter([schema]))[1:]] == ["[1]", "[2]"]


THOUGHTS = {"thinking": "I should add.", "content": ""}
EMPTY = {
    "ollama": {"message": {"role": "assistant", "content": ""}, "done_reason": "stop", "eval_count": 37},
    "ollama, thinking": {"message": {"role": "assistant", **THOUGHTS}, "done_reason": "stop", "eval_count": 127},
    "openai": {"choices": [{"message": {"role": "assistant", "content": ""}, "finish_reason": "stop"}], "usage": {"completion_tokens": 37}},
    "responses": {"output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": ""}]}], "usage": {"output_tokens": 37}},
    "responses, nothing": {"output": [], "usage": {"output_tokens": 37}},
    "anthropic from ollama": {"role": "assistant", "content": None, "stop_reason": "end_turn", "usage": {"output_tokens": 37}},
    "anthropic": {"role": "assistant", "content": [], "stop_reason": "end_turn", "usage": {"output_tokens": 37}},
}


@pytest.mark.parametrize("kind", EMPTY)
def test_a_lost_call_is_asked_for_again(kind, caplog):
    (message,) = run_tools(EMPTY[kind], TOOLS)
    assert message["role"] == "user" and "nothing was run" in message["content"]
    assert "arrived empty" in caplog.text


@pytest.mark.parametrize("kind", EMPTY)
def test_an_answer_that_is_empty_on_purpose_is_final(kind):
    few = {**EMPTY[kind], **({"eval_count": 2} if kind.startswith("ollama") else {"usage": {"completion_tokens": 3, "output_tokens": 3}})}
    assert run_tools(few, TOOLS) == []


def test_other_answers_without_text_are_final():
    def openai(usage=None, stop="stop", **message):
        return {"choices": [{"message": {"role": "assistant", "content": None, **message}, "finish_reason": stop}], "usage": usage or {"completion_tokens": 90}}

    assert run_tools(openai(audio={"id": "a", "data": "xx"}), TOOLS) == []
    assert run_tools(openai(refusal="I can't."), TOOLS) == []
    assert run_tools(openai(stop="content_filter"), TOOLS) == []
    assert run_tools(openai({"completion_tokens": 90, "completion_tokens_details": {"reasoning_tokens": 88}}), TOOLS) == []
    assert run_tools({**EMPTY["anthropic"], "stop_reason": "refusal"}, TOOLS) == []
    searched = {"output": [{"type": "web_search_call", "action": {"query": "x"}, "status": "completed"}], "usage": {"output_tokens": 50}}
    assert run_tools(searched, TOOLS) == []


def test_an_answer_cut_off_before_anything_arrived():
    (message,) = run_tools({**EMPTY["ollama"], "done_reason": "length"}, TOOLS)
    assert "cut off" in message["content"]


def test_a_broken_call_in_text():
    text = '<tool_call>{"name": "add", "arguments": {"a": 1, "b": ]}}</tool_call>'
    said, reply = run_tools({"message": {"role": "assistant", "content": text}, "done_reason": "stop"}, TOOLS, in_text=True)
    assert said["content"] == text and "valid JSON" in reply["content"]


def test_an_answer_made_of_plain_objects():
    def answer(**message):
        usage = SimpleNamespace(completion_tokens=40)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(role="assistant", **message), finish_reason="stop")], usage=usage)

    assert run_tools(answer(content="Done", tool_calls=None), TOOLS) == []
    assert "arrived empty" in run_tools(answer(content="", tool_calls=None), TOOLS)[0]["content"]
    call = SimpleNamespace(id="c", type="function", function=SimpleNamespace(name="add", arguments='{"a": 1, "b": 2,}'))
    assert run_tools(answer(content=None, tool_calls=[call]), TOOLS)[1]["content"] == "3"
