import asyncio
import dataclasses
import datetime
import decimal
import enum
import functools
import json
import logging
import pathlib
import uuid
from typing import Annotated, Any, Literal, NotRequired, TypedDict

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from callfix import Reply, fix, run_tool, run_tool_async


def get_weather(city: str, days: int = 3, unit: Literal["celsius", "fahrenheit"] = "celsius") -> str:
    return f"{city} {days} {unit}"


def ask(function, args, name=None):
    return fix({"name": name or function.__name__, "arguments": args}, [function])


def args_of(function, args):
    checked = ask(function, args)
    assert checked.ok, checked.problem
    return checked.args


def one(hint):
    """A function with a single argument x of this type."""

    def tool(x):
        return x

    tool.__annotations__ = {"x": hint}
    return tool


def fitted(hint, value):
    checked = ask(one(hint), {"x": value})
    assert checked.ok, checked.problem
    return checked.args["x"]


def refused(hint, value):
    checked = ask(one(hint), {"x": value})
    assert not checked.ok, checked.args
    assert not checked.fixes
    return checked.problem


# --- the names of tools and arguments


@pytest.mark.parametrize("name", ["get_weather", "getWeather", "get-weather", "Get Weather", "functions.get_weather", "GET_WEATHER"])
def test_tool_name_in_another_style(name):
    assert ask(get_weather, {"city": "Paris"}, name).args == {"city": "Paris"}


@pytest.mark.parametrize("name", ["get_weathers", "weather", "", None, "get_weather_now"])
def test_near_miss_of_a_tool_name_never_runs(name):
    ran = []

    def get_weather(city):
        ran.append(city)

    reply = run_tool({"id": "1", "function": {"name": name or "x", "arguments": '{"city": "Paris"}'}}, [get_weather])
    assert not reply.ok and not ran
    assert "The tools are: get_weather" in reply.text


def test_suggests_the_closest_tool():
    assert "Did you mean get_weather?" in ask(get_weather, {}, "get_weathr").problem


def test_two_tools_that_differ_only_in_style_are_not_mixed_up():
    def get_user(): ...
    def getUser(): ...

    checked = fix({"name": "get-user", "arguments": {}}, [get_user, getUser])
    assert not checked.ok


@pytest.mark.parametrize("name", ["City", "location", "city_name", "cityName"])
def test_argument_name_repairs(name):
    checked = ask(get_weather, {name: "Paris"})
    assert checked.args == {"city": "Paris"}
    assert checked.fixes == [f"read {name} as city"]


def test_python_keyword_argument():
    def move(from_: str, to: str): ...

    assert args_of(move, {"from": "a", "to": "b"}) == {"from_": "a", "to": "b"}


def test_names_that_say_something_different_are_not_swapped():
    def buy(item: str, price: float): ...
    def plan(start_date: str, end_date: str = ""): ...
    def greet(user_id: str): ...

    assert "max_price isn't an argument" in ask(buy, {"item": "a", "max_price": 3}).problem
    assert "date isn't an argument" in ask(plan, {"date": "2026-12-24"}).problem
    assert "user isn't an argument" in ask(greet, {"user": "Ann"}).problem


def test_same_argument_twice_under_two_names():
    assert args_of(get_weather, {"city": "Paris", "City": "Paris"}) == {"city": "Paris"}
    assert not ask(get_weather, {"city": "Paris", "City": "Rome"}).ok


def test_an_extra_argument_is_never_dropped_silently():
    def delete(path: str): ...

    problem = ask(delete, {"path": "a", "dry_run": True}).problem
    assert "dry_run isn't an argument" in problem
    assert ask(delete, {"path": "a", "dry_run": None}).ok


def test_all_problems_are_reported_at_once():
    problem = ask(get_weather, {"days": "soon", "unit": "kelvin", "colour": 1}).problem
    assert problem.splitlines() == [
        "get_weather was not run, because the call has a problem:",
        "- colour isn't an argument",
        "- city is missing; it should be str",
        "- days should be int, but you sent 'soon'",
        "- unit should be one of 'celsius' | 'fahrenheit', but you sent 'kelvin'",
        "Call it again as: get_weather(city: str, days: int = 3, unit: 'celsius' | 'fahrenheit' = 'celsius')",
    ]


def again(function, args):
    """The arguments that the message shows to the model."""
    line = ask(function, args).problem.splitlines()[-1]
    assert line.startswith("Call it again with arguments of this form")
    assert ("fill in every" in line) == ('"..."' in line)
    return json.loads(line[line.index("{") :])


def test_the_model_sees_its_own_call_with_the_wrong_parts_left_blank():
    class Item(TypedDict):
        product: str
        quantity: int

    def order(items: list[Item], street: str, guests: list[str] | None = None, express: bool = False): ...

    items = [{"title": "lamp", "quantity": 2}, {"title": "bulb", "quantity": "6"}]
    assert again(order, {"items": items, "street": "12 Hill St", "express": True}) == {
        "items": [{"quantity": 2, "product": "..."}, {"quantity": "6", "product": "..."}],
        "street": "12 Hill St",
        "express": True,
    }
    good = {"items": [{"product": "lamp", "quantity": 1}], "street": "x"}
    assert again(order, {**good, "guests": {"Ann": "host"}}) == {**good, "guests": ["..."]}
    assert again(order, {**good, "guests": [{"name": "Ann"}, "Ben"]}) == {**good, "guests": ["...", "Ben"]}
    assert again(order, {**good, "colour": "red"}) == good
    assert again(order, {"Street": "x"}) == {"street": "x", "items": "..."}


def test_a_long_call_is_not_shown_again():
    def write(path: str, content: str): ...

    problem = ask(write, {"content": "x" * 2000}).problem
    assert problem.endswith("Call it again as: write(path: str, content: str)") and len(problem) < 200


@pytest.mark.parametrize(
    "args",
    [
        {"arguments": {"city": "Paris"}},
        {"parameters": '{"city": "Paris"}'},
        {"type": "object", "properties": {"city": "Paris"}},
        '{"input": {"city": "Paris"}}',
        '"{\\"city\\": \\"Paris\\"}"',
        "Paris",
        '"Paris"',
    ],
)
def test_wrapped_arguments(args):
    def look(city: str): ...

    assert args_of(look, args) == {"city": "Paris"}


def test_a_copied_schema_is_not_taken_for_arguments():
    assert not ask(get_weather, {"type": "object", "properties": {"city": {"type": "string", "value": "Paris"}}}).ok


def test_null_for_an_optional_argument_means_its_default():
    checked = ask(get_weather, {"city": "Paris", "days": None})
    assert checked.args == {"city": "Paris"} and checked.fixes
    assert not ask(get_weather, {"city": None}).ok

    def old_style(x: int = None): ...  # noqa: RUF013

    assert ask(old_style, {"x": None}).fixes == []


@pytest.mark.parametrize("args", [None, "", "  ", {}, "{}"])
def test_no_arguments(args):
    def now(): ...

    assert args_of(now, args) == {}


def test_names_that_are_not_text():
    assert "1 isn't an argument" in refused(Filter, {1: 2, "field": "a"})


# --- values


class Colour(enum.Enum):
    RED = "red"
    DARK_BLUE = "dark blue"


@dataclasses.dataclass
class Point:
    x: int
    y: int = 0


class Filter(TypedDict):
    field: str
    limit: NotRequired[int]


type_aliased = Annotated[list[int], "some numbers"]


@pytest.mark.parametrize(
    ("hint", "value", "expected"),
    [
        (int, "5", 5),
        (int, " -5 ", -5),
        (int, 5.0, 5),
        (int, "5.0", 5),
        (float, "2.5", 2.5),
        (float, "1e3", 1000.0),
        (bool, "true", True),
        (bool, "False", False),
        (bool, 1, True),
        (str, 90210, "90210"),
        (list[str], "Ann", ["Ann"]),
        (list[int], "[1, 2]", [1, 2]),
        (list[int], ["1", 2], [1, 2]),
        (type_aliased, "3", [3]),
        (dict, '{"a": 1}', {"a": 1}),
        (dict[str, int], {"a": "1"}, {"a": 1}),
        (int | None, "null", None),
        (int | None, "", None),
        (int | None, "7", 7),
        (int | float, "7", 7),
        (Literal[1, 2], "2", 2),
        (Literal["in_progress", "done"], "In Progress", "in_progress"),
        (Colour, "Dark-Blue", Colour.DARK_BLUE),
        (Colour, "DARK_BLUE", Colour.DARK_BLUE),
        (Point, {"X": "1"}, Point(1)),
        (Filter, '{"Field": "a", "limit": "3"}', {"field": "a", "limit": 3}),
        (list[Filter], {"field": "a"}, [{"field": "a"}]),
    ],
)
def test_repairs(hint, value, expected):
    checked = ask(one(hint), {"x": value})
    assert checked.args == {"x": expected}
    assert type(checked.args["x"]) is type(expected)
    assert checked.fixes


@pytest.mark.parametrize(
    ("hint", "value", "expected"),
    [
        (datetime.date, "2026-12-24", datetime.date(2026, 12, 24)),
        (datetime.datetime, "2026-12-24T18:30:00Z", datetime.datetime(2026, 12, 24, 18, 30, tzinfo=datetime.UTC)),
        (pathlib.Path, "a/b.txt", pathlib.Path("a/b.txt")),
        (decimal.Decimal, 1.1, decimal.Decimal("1.1")),
        (uuid.UUID, str(uuid.UUID(int=5)), uuid.UUID(int=5)),
        (tuple[int, str], [1, "a"], (1, "a")),
        (set[int], [1, 1], {1}),
        (Colour, "red", Colour.RED),
        (Point, {"x": 1, "y": 2}, Point(1, 2)),
        (dict[int, str], {"1": "a"}, {1: "a"}),
    ],
)
def test_types_json_does_not_have(hint, value, expected):
    checked = ask(one(hint), {"x": value})
    assert checked.args == {"x": expected}
    assert not checked.fixes


@pytest.mark.parametrize(
    ("hint", "value"),
    [
        (int, "5.5"),
        (int, 5.5),
        (int, True),
        (int, "five"),
        (int, "1,000"),
        (float, "5 km"),
        (float, "1e999"),
        (bool, "maybe"),
        (bool, 2),
        (str, 1.10),  # It could have been the version 1.10.
        (str, {"a": 1}),
        (str, ["a"]),
        (str, None),
        (list[str], "Ann, Bob"),
        (list[str], ""),
        (list[int], "x"),
        (list[dict], {}),
        (list[int], "[1, 2"),
        (tuple[int, int], [1]),
        (dict, "a"),
        (dict, [1]),
        (Literal["c++", "python"], "C"),
        (Literal["10"], "1.0"),
        (Literal["a b", "a_b"], "A-B"),
        (datetime.date, "24/12/2026"),
        (datetime.date, "tomorrow"),
        (Point, {"y": 1}),
        (int | bool, "1"),
        (int | list[str], {"a": 1}),
    ],
)
def test_more_than_one_reading_is_refused(hint, value):
    assert "Call it again " in refused(hint, value)


def test_pydantic_models():
    pydantic = pytest.importorskip("pydantic")

    class Item(pydantic.BaseModel):
        product_id: int
        amount: int = pydantic.Field(1, ge=1)

    class Order(pydantic.BaseModel):
        items: list[Item]

    order = fitted(Order, {"items": [{"productId": "4"}]})
    assert order == Order(items=[Item(product_id=4)])
    assert "greater than or equal to 1" in refused(Order, {"items": [{"product_id": 4, "amount": 0}]})
    assert "x.items[0].product_id is missing" in refused(Order, {"items": [{}]})


def test_unknown_types_and_missing_hints_are_left_alone():
    class Thing: ...

    value = {"a": object()}
    assert fitted(Thing, value) is value
    assert fitted(Any, value) is value

    def bare(x, y=1): ...

    assert args_of(bare, {"x": "5", "y": "2"}) == {"x": "5", "y": "2"}

    def broken(x: "NoSuchName"): ...  # noqa: F821

    assert args_of(broken, {"x": "5"}) == {"x": "5"}


def test_functions_of_every_shape():
    def catch_all(**kwargs): ...
    def first(a, /, b: int):
        return (a, b)

    assert args_of(catch_all, {"arguments": 1, "x": None}) == {"arguments": 1, "x": None}
    assert run_tool({"name": "first", "arguments": {"a": 1, "b": "2"}}, [first]).value == (1, 2)
    partial = functools.partial(get_weather, unit="fahrenheit")
    assert run_tool({"name": "w", "arguments": {"city": "Paris", "days": "1"}}, {"w": partial}).text == "Paris 1 fahrenheit"

    class Box:
        def look(self, n: int):
            return n

    assert run_tool({"name": "look", "arguments": {"n": "2"}}, [Box().look]).value == 2


# --- JSON the way models write it


@pytest.mark.parametrize(
    "text",
    [
        "{'city': 'Paris', 'days': 2,}",
        "{city: 'Paris', days: 2}",
        '```json\n{"city": "Paris", "days": 2}\n```',
        '{"city": "Paris", "days": 2}}',
        '{"city": "Paris", "days": 2}</tool_call>',
        '{}{"city": "Paris", "days": 2}',
        '{"city": "Paris", "days": 2}{"city": "Paris", "days": 2}',
        '{"city": "Paris", /* two */ "days": 2} // done',
    ],
)
def test_json_repairs(text):
    checked = ask(get_weather, text)
    assert checked.args == {"city": "Paris", "days": 2}
    assert checked.fixes == ["repaired the JSON of the arguments"]


def test_text_inside_json():
    def write(text: str): ...

    assert args_of(write, '{"text": "a\nb"}') == {"text": "a\nb"}
    assert args_of(write, r'{"text": "\d+\s"}') == {"text": r"\d+\s"}
    assert args_of(write, r"{'text': 'it\'s \ud83d\ude00'}") == {"text": "it's \U0001f600"}
    assert args_of(write, "{'text': True and None}".replace("True and None", "'True, None'")) == {"text": "True, None"}


@pytest.mark.parametrize(
    "text",
    [
        '{"city": "the "big" city"}',
        "{'city': 'it's here'}",
        '{"city": "Paris"}{"city": "Rome"}',
        "{'city': 'Paris', 'city': 'Rome'}",
        r'{"city": "C:\Users\new"}',
        '{"city": Paris}',
        '{"city" "Paris"}',
        '{"city": "Paris" "days": 2}',
        '{"city": "Paris"} and then some',
        "[1, 2]",
        "12",
        "[" * 100_000,
        '{"a":' * 5000,
    ],
)
def test_json_with_more_than_one_reading_is_refused(text):
    checked = ask(get_weather, text)
    assert not checked.ok
    assert "get_weather(city: str" in checked.problem


def test_a_call_that_was_cut_off_never_runs():
    ran = []

    def write_file(path: str, content: str = "", tags: list[str] | None = None):
        ran.append(path)

    whole = json.dumps({"path": "a.py", "content": 'def f():\n    return "é"', "tags": ["x", "y"], "n": {"a": [1, 2.5, True]}})
    for text in (whole, whole.replace('"', "'"), "```json\n" + whole):
        for end in range(1, len(text)):
            reply = run_tool({"name": "write_file", "arguments": text[:end]}, [write_file])
            assert not reply.ok, text[:end]
    assert not ran
    reply = run_tool({"name": "write_file", "arguments": whole[:40]}, [write_file])
    assert "cut off" in reply.text and "smaller parts" in reply.text


def test_a_very_long_number():
    def count(n: int, x: str = "", ok: bool = True, size: Literal[1, 2] = 1): ...

    assert "too long" in ask(count, '{"n": ' + "1" * 5000 + "}").problem
    huge = 10**5000
    assert not ask(count, {"n": 1, "x": huge, "ok": huge, "size": huge}).ok


# --- running


def call(args):
    return {"name": "get_weather", "arguments": args}


def test_a_tool_that_fails():
    def read_file(path: str):
        raise FileNotFoundError(path)

    reply = run_tool({"name": "read_file", "arguments": {"path": "a.txt"}}, [read_file])
    assert not reply.ok and isinstance(reply.error, FileNotFoundError)
    assert reply["content"] == "read_file failed with FileNotFoundError: a.txt"


def test_a_result_or_an_error_that_cannot_be_shown():
    class Odd(Exception):
        def __str__(self):
            raise ValueError

    def result():
        return Odd()

    def error():
        raise Odd

    def half():
        return "a\ud83d"

    texts = [run_tool({"name": f.__name__, "arguments": {}}, [f]).text for f in (result, error, half)]
    assert texts == ["result failed with ValueError: ", "error failed with Odd: (it has no readable message)", "a?"]


def test_ctrl_c_still_stops_the_program():
    def slow():
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_tool({"name": "slow", "arguments": {}}, [slow])


@pytest.mark.parametrize(
    ("value", "text"),
    [
        ("plain", "plain"),
        (None, "Done. There was no output."),
        ({"a": "é"}, '{"a": "é"}'),
        ([Point(1, 2)], '[{"x": 1, "y": 2}]'),
        ({"when": datetime.date(2026, 12, 24)}, '{"when": "2026-12-24"}'),
        (datetime.date(2026, 12, 24), "2026-12-24"),
        (pathlib.PurePosixPath("a/b.txt"), "a/b.txt"),
        (True, "true"),
        ({2, 1}, "[1, 2]"),
        ({(1, 2): 3}, "{(1, 2): 3}"),
    ],
)
def test_results_as_text(value, text):
    def tool():
        return value

    reply = run_tool({"name": "tool", "arguments": {}}, [tool])
    assert reply.ok and reply.value == value and reply.text == text


def test_images_go_back_to_anthropic_as_they_are():
    blocks = [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": ""}}]

    def screenshot():
        return blocks

    assert run_tool({"type": "tool_use", "id": "1", "name": "screenshot", "input": {}}, [screenshot])["content"] == blocks


def test_async_tools():
    async def double(n: int):
        return n * 2

    async def fail():
        raise ValueError("no")

    tools = [double, fail, get_weather]

    async def run(name, args):
        return await run_tool_async({"name": name, "arguments": args}, tools)

    assert asyncio.run(run("double", {"n": "4"})).value == 8
    assert asyncio.run(run("fail", {})).text == "fail failed with ValueError: no"
    assert asyncio.run(run("get_weather", {"city": "Paris"})).ok
    assert not asyncio.run(run("double", {})).ok
    with pytest.raises(TypeError, match="run_tool_async"):
        run_tool({"name": "f", "arguments": {}}, {"f": lambda: fail()})
    with pytest.raises(TypeError, match="run_tool_async"):
        run_tool({"name": "double", "arguments": {"n": 1}}, tools)


def test_reply_is_a_plain_dict():
    reply = run_tool(call('{"city": "Paris", "days": "2"}'), [get_weather])
    assert isinstance(reply, Reply) and isinstance(reply, dict)
    assert json.loads(json.dumps(reply)) == {"role": "tool", "tool_name": "get_weather", "content": "Paris 2 celsius"}
    assert reply.fixes == ["changed days from '2' to 2"]


def test_repairs_are_logged(caplog):
    with caplog.at_level(logging.INFO, logger="callfix"):
        run_tool(call({"city": "Paris", "days": "2"}), [get_weather])
    assert caplog.messages == ["get_weather: changed days from '2' to 2"]


def test_mistakes_in_your_own_code_are_raised():
    with pytest.raises(TypeError, match="one of them is"):
        run_tool(call({}), ["get_weather"])
    with pytest.raises(ValueError, match="two tools"):
        run_tool(call({}), [get_weather, get_weather])
    with pytest.raises(TypeError, match="one call at a time"):
        run_tool([call({})], [get_weather])
    with pytest.raises(TypeError, match="isn't a tool call"):
        run_tool("get_weather", [get_weather])
    with pytest.raises(ValueError, match="city is missing"):
        ask(get_weather, {}).run()


# --- anything at all

anything = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats() | st.text(),
    lambda inner: (
        st.lists(inner, max_size=4) | st.dictionaries(st.text(max_size=8) | st.sampled_from(["a", "b", "arguments", "properties"]), inner, max_size=4)
    ),
    max_leaves=12,
)


def everything(
    a: int,
    b: list[Filter] | None = None,
    c: dict[str, float] | str = "",
    d: Colour | Literal[1, "x"] = Colour.RED,
    e: tuple[int, ...] = (),
    f: Point | None = None,
    g: datetime.date | bool = True,
):
    return a


@settings(max_examples=400, deadline=None)
@given(st.dictionaries(st.sampled_from("abcdefg") | st.text(max_size=5), anything, max_size=6) | anything | st.text())
def test_nothing_a_model_sends_raises(args):
    reply = run_tool({"id": "1", "function": {"name": "everything", "arguments": args}}, [everything])
    assert isinstance(reply["content"], str)
    if isinstance(args, dict):
        run_tool({"id": "1", "function": {"name": "everything", "arguments": json.dumps(args)[:-1]}}, [everything])


@settings(max_examples=200, deadline=None)
@given(
    st.fixed_dictionaries(
        {"a": st.integers()},
        optional={
            "b": st.none() | st.lists(st.fixed_dictionaries({"field": st.text()}, optional={"limit": st.integers()})),
            "c": st.text() | st.dictionaries(st.text(), st.floats(allow_nan=False) | st.integers()),
            "g": st.booleans(),
        },
    )
)
def test_a_valid_call_is_never_changed(args):
    for sent in (args, json.dumps(args)):
        checked = ask(everything, sent)
        assert checked.args == args and checked.fixes == []


def test_a_tool_that_yields():
    def count(to: int):
        yield from range(to)
        if to > 2:
            raise ValueError("too far")

    reply = run_tool({"name": "count", "arguments": {"to": "2"}}, [count])
    assert reply.value == [0, 1] and reply.text == "[0, 1]"
    assert run_tool({"name": "count", "arguments": {"to": 3}}, [count]).text == "count failed with ValueError: too far"
