"""Mistakes that people make in their own code. Each one says what to change, and none passes without a word."""

import asyncio
import functools
import logging
from types import SimpleNamespace

import pytest

from callfix import fix, run_tool, run_tools, run_tools_async, schemas_for


def get_weather(city: str) -> str:
    return f"{city}: sun"


CALL = {"id": "1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}
MESSAGE = {"role": "assistant", "content": None, "tool_calls": [CALL]}
CHAT = {"choices": [{"index": 0, "finish_reason": "tool_calls", "message": MESSAGE}]}
BLOCK = {"type": "tool_use", "id": "1", "name": "get_weather", "input": {"city": "Paris"}}
CLAUDE = {"role": "assistant", "content": [BLOCK], "stop_reason": "tool_use"}
ITEM = {"type": "function_call", "call_id": "1", "name": "get_weather", "arguments": '{"city": "Paris"}'}


@pytest.mark.parametrize("answer", [CHAT, CLAUDE, {"output": [ITEM]}])
def test_the_answers_themselves_are_good(answer):
    assert len(run_tools(answer, [get_weather])) == 2


@pytest.mark.parametrize(
    "part",
    [
        MESSAGE,
        SimpleNamespace(**MESSAGE),
        {"role": "assistant", "content": "It is sunny."},
        {"role": "assistant", "content": None},
        CALL,
        BLOCK,
        ITEM,
        [MESSAGE],
        [CALL],
        [BLOCK],
        [ITEM],
        CHAT["choices"],
    ],
)
def test_a_part_of_an_answer(part):
    """Without this, a program that passes response.choices[0].message would stop, as if the model had asked for nothing."""
    with pytest.raises(TypeError, match=r"not a part of it such as response\.choices\[0\]\.message"):
        run_tools(part, [get_weather])


@pytest.mark.parametrize("answer", [CHAT, CLAUDE, {"output": [ITEM]}])
def test_an_answer_in_a_list(answer):
    with pytest.raises(TypeError, match="by itself, not in a list"):
        run_tools([answer], [get_weather])


def test_one_choice_is_read_with_its_reason_to_stop():
    choice = CHAT["choices"][0]
    assert run_tools(choice, [get_weather])[1]["content"] == "Paris: sun"
    assert "cut off" in run_tools({**choice, "finish_reason": "length"}, [get_weather])[1]["content"]


def test_a_forgotten_await():
    async def create():
        return CHAT

    answer = create()
    with pytest.raises(TypeError, match="Put await in front of the call to the model"):
        run_tools(answer, [get_weather])
    answer.close()


@pytest.mark.parametrize(("thing", "says"), [((p for p in [CHAT]), "For a stream, collect"), (None, "not NoneType"), ("It is sunny.", "not str")])
def test_other_things(thing, says):
    with pytest.raises(TypeError, match=says):
        run_tools(thing, [get_weather])


def test_a_whole_answer_for_run_tool():
    with pytest.raises(TypeError, match="use run_tools"):
        run_tool(CHAT, [get_weather])
    with pytest.raises(TypeError, match="one call at a time"):
        run_tool([CALL], [get_weather])


@pytest.mark.parametrize(
    ("tools", "says"),
    [
        (None, "should be a list of your functions"),
        ("get_weather", "one of them is 'g'"),
        ([get_weather("Paris")], "one of them is 'Paris: sun'"),
        (schemas_for([get_weather]), "one of them is {'type': 'function'"),
        ([lambda city: city], 'a lambda has no name of its own, so pass a dict of name to function, such as {"add"'),
    ],
)
def test_tools_that_are_not_functions(tools, says):
    with pytest.raises(TypeError) as raised:
        run_tools(CHAT, tools)
    assert says in str(raised.value)


def test_an_async_tool_in_run_tools():
    async def get_weather(city: str) -> str:
        return city

    with pytest.raises(TypeError, match="get_weather is an async function. Use await run_tools_async instead of run_tools"):
        run_tools(CHAT, [get_weather])


def test_partial_functions():
    def look_up(database: dict[str, str], city: str) -> str:
        return database[city]

    tool = functools.partial(look_up, {"Paris": "sun"})
    call = {"name": "look_up", "arguments": {"City": "Paris"}}
    assert run_tool(call, [tool]).value == "sun"
    assert "city should be str" in fix({"name": "look_up", "arguments": {"city": 2.5}}, [tool]).problem
    assert len(asyncio.run(run_tools_async({"choices": [{"message": {"tool_calls": [{"id": "1", "function": call}]}}]}, [tool]))) == 2


def test_a_tool_that_fails_is_shown_to_the_person_who_wrote_it(caplog):
    def get_weather(city: str) -> str:
        return {}[city]

    run_tools(CHAT, [get_weather])
    (record,) = caplog.records
    assert record.levelno == logging.WARNING
    text = record.getMessage()
    assert text.startswith("get_weather failed with KeyError: 'Paris' (") and "test_mistakes.py, line " in text


def test_a_call_that_is_sent_back_is_logged(caplog):
    caplog.set_level("INFO", "callfix")
    run_tool({"name": "get_weather", "arguments": {}}, [get_weather])
    assert "city is missing" in caplog.text
