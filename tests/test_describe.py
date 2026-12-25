import pytest

from callfix import describe, find_calls, fix, run_tools


def get_weather(city: str, days: int = 3) -> str:
    """Get the weather forecast.

    days: how many days to look ahead
    """
    return f"Sunny in {city} for {days} days"


def now(): ...


def test_describe():
    text = describe([get_weather, now])
    assert "get_weather(city: str, days: int = 3)\n    Get the weather forecast.\n    days: how many days" in text
    assert "\n\nnow()\n\n" in text


def test_the_example_in_it_is_a_call_that_can_be_read():
    (call,) = find_calls(describe([now]).partition("like this:")[2], [now])
    assert fix(call, {"function_name": lambda argument: argument}).args == {"argument": "value"}


SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string", "description": "a city"}, "days": {"type": "integer", "default": 3}},
    "required": ["city"],
}


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "function", "function": {"name": "weather", "description": "The forecast.", "parameters": SCHEMA}},
        {"name": "weather", "description": "The forecast.", "input_schema": SCHEMA},
        {"function_declarations": [{"name": "weather", "description": "The forecast.", "parameters": SCHEMA}]},
    ],
)
def test_describe_with_schemas(schema):
    text = describe({"weather": lambda **args: args}, [schema])
    assert "weather(city: str, days: int = 3)\n    The forecast.\n    city: a city\n" in text


def test_a_whole_round():
    answer = {"message": {"role": "assistant", "content": '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Oslo"}}\n</tool_call>'}}
    said, results = run_tools(answer, [get_weather], in_text=True)
    assert said is answer["message"]
    assert results == {"role": "user", "content": "<tool_response>\nSunny in Oslo for 3 days\n</tool_response>"}
