"""The replies have to fit the types of the real packages."""

from typing import Literal

import pytest

from callfix import run_tool, schemas_for


def add(a: int, b: int) -> int:
    return a + b


TOOLS = [add]
GOOD, BAD = {"a": 1, "b": "2"}, {"a": 1}


def fits(kind, reply):
    pydantic = pytest.importorskip("pydantic")
    assert pydantic.TypeAdapter(kind).validate_python(dict(reply)) == reply


def test_openai_chat():
    chat = pytest.importorskip("openai.types.chat")
    for args in ('{"a": 1, "b": "2"}', '{"a": 1'):
        call = chat.ChatCompletionMessageFunctionToolCall(id="c1", type="function", function={"name": "add", "arguments": args})
        reply = run_tool(call, TOOLS)
        fits(chat.ChatCompletionToolMessageParam, reply)
        assert reply["tool_call_id"] == "c1"
    assert run_tool(call.model_dump(), TOOLS) == reply


def test_openai_responses():
    responses = pytest.importorskip("openai.types.responses")
    from openai.types.responses.response_input_param import FunctionCallOutput

    call = responses.ResponseFunctionToolCall(call_id="c1", name="add", arguments='{"a": 1, "b": "2"}', type="function_call", id="fc_1")
    reply = run_tool(call, TOOLS)
    fits(FunctionCallOutput, reply)
    assert reply == {"type": "function_call_output", "call_id": "c1", "output": "3"}


def test_anthropic():
    types = pytest.importorskip("anthropic.types")
    for args, extra in ((GOOD, {"content": "3"}), (BAD, {"is_error": True})):
        reply = run_tool(types.ToolUseBlock(id="t1", name="add", input=args, type="tool_use"), TOOLS)
        fits(types.ToolResultBlockParam, reply)
        assert reply["tool_use_id"] == "t1" and extra.items() <= reply.items()


def test_ollama():
    ollama = pytest.importorskip("ollama")
    call = ollama.Message.ToolCall(function=ollama.Message.ToolCall.Function(name="add", arguments=GOOD))
    reply = run_tool(call, TOOLS)
    assert ollama.Message(**reply).tool_name == "add"
    assert reply == {"role": "tool", "tool_name": "add", "content": "3"}


def test_gemini():
    types = pytest.importorskip("google.genai.types")
    for args, response in ((GOOD, {"result": "3"}), (BAD, None)):
        part = types.Part(function_call=types.FunctionCall(id="f1", name="add", args=args))
        for call in (part, part.function_call):
            reply = run_tool(call, TOOLS)
            answer = types.Content(role="user", parts=[reply]).parts[0].function_response
            assert answer.id == "f1" and answer.name == "add"
            assert answer.response == response if response else "b is missing" in answer.response["error"]


def test_gemini_interactions():
    steps = pytest.importorskip("google.genai.interactions")
    reply = run_tool(steps.FunctionCallStep(id="f1", name="add", arguments=GOOD), TOOLS)
    assert steps.FunctionResultStep(**reply).result == "3"
    assert reply == {"type": "function_result", "call_id": "f1", "name": "add", "result": "3"}


def forecast(city: str, days: int = 3, near: list[dict[str, float]] | None = None, unit: Literal["c", "f"] = "c") -> str:
    """Get the forecast."""
    return f"{city}, {days}"


def test_schemas_for_fits_each_package():
    pydantic = pytest.importorskip("pydantic")
    chat, responses = pytest.importorskip("openai.types.chat"), pytest.importorskip("openai.types.responses")
    anthropic, gemini, ollama = pytest.importorskip("anthropic.types"), pytest.importorskip("google.genai.types"), pytest.importorskip("ollama")
    tools = [forecast, add]
    for provider, kind in {"openai": chat.ChatCompletionToolParam, "responses": responses.FunctionToolParam, "anthropic": anthropic.ToolParam}.items():
        schemas = schemas_for(tools, provider)
        assert pydantic.TypeAdapter(list[kind]).validate_python(schemas) == schemas

    declared = gemini.GenerateContentConfig(tools=schemas_for(tools, "gemini")).tools[0].function_declarations
    assert [d.name for d in declared] == ["forecast", "add"]
    assert declared[0].parameters_json_schema["required"] == ["city"]

    for schema in schemas_for(tools, "ollama"):
        function = ollama.Tool.model_validate(schema).function
        assert set(function.parameters.properties) == set(schema["function"]["parameters"]["properties"])
        assert all(p.type for p in function.parameters.properties.values())
