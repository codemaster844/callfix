"""The tool descriptions that schemas_for writes for each provider."""

import dataclasses
import datetime as dt
import enum
import functools
import json
from pathlib import Path
from typing import Annotated, Any, Literal, NotRequired, TypedDict

import pytest

from callfix import describe, fix, run_tool, schemas_for
from callfix._types import spell


class Unit(enum.Enum):
    C = "celsius"
    F = "fahrenheit"


class Address(TypedDict):
    street: Annotated[str, "with the number"]
    zip: NotRequired[str]


@dataclasses.dataclass
class Folder:
    name: str
    folders: list["Folder"] = dataclasses.field(default_factory=list)


def get_weather(city: Annotated[str, "the name of a city"], days: int = 3, unit: Unit = Unit.C) -> str:
    """Get the weather."""
    return f"{city}, {days}, {unit.value}"


def ping() -> str:
    return "pong"


PARAMETERS = {
    "type": "object",
    "properties": {
        "city": {"type": "string", "description": "the name of a city"},
        "days": {"type": "integer", "default": 3},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "default": "celsius"},
    },
    "required": ["city"],
    "additionalProperties": False,
}
ABOUT = {"name": "get_weather", "description": "Get the weather."}
FORMS = {
    "openai": [{"type": "function", "function": {**ABOUT, "parameters": PARAMETERS}}],
    "ollama": [{"type": "function", "function": {**ABOUT, "parameters": PARAMETERS}}],
    "responses": [{"type": "function", **ABOUT, "parameters": PARAMETERS, "strict": False}],
    "anthropic": [{**ABOUT, "input_schema": PARAMETERS}],
    "gemini": [{"function_declarations": [{**ABOUT, "parameters_json_schema": PARAMETERS}]}],
}


def argument(hint: Any, **more: Any) -> Any:
    """The schema of one argument with this type hint."""

    def tool(x): ...

    tool.__annotations__["x"] = hint
    if more:
        tool.__defaults__ = (more["default"],)
    return schemas_for([tool])[0]["function"]["parameters"]["properties"]["x"]


@pytest.mark.parametrize("provider", FORMS)
def test_each_provider_gets_its_own_form(provider):
    schemas = schemas_for([get_weather], provider)
    assert schemas == FORMS[provider]
    json.dumps(schemas)


@pytest.mark.parametrize("provider", FORMS)
def test_a_tool_without_arguments_or_docstring(provider):
    text = json.dumps(schemas_for([ping], provider))
    assert '"ping"' in text and "description" not in text and "required" not in text
    assert ("properties" in text) is (provider != "gemini")
    assert schemas_for([], provider) == []


def test_an_unknown_provider():
    with pytest.raises(ValueError, match=r"should be one of 'openai', .*, not 'gpt'"):
        schemas_for([ping], "gpt")


@pytest.mark.parametrize(
    ("hint", "schema"),
    [
        (str, {"type": "string"}),
        (float, {"type": "number"}),
        (bool, {"type": "boolean"}),
        (None, {"type": "null"}),
        (Any, {}),
        (object, {}),
        (Exception, {}),
        (list, {"type": "array", "items": {}}),
        (list[int], {"type": "array", "items": {"type": "integer"}}),
        (set[str], {"type": "array", "items": {"type": "string"}}),
        (tuple[int, ...], {"type": "array", "items": {"type": "integer"}}),
        (tuple[float, float], {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}),
        (dict, {"type": "object"}),
        (dict[str, int], {"type": "object", "additionalProperties": {"type": "integer"}}),
        (int | str, {"type": ["integer", "string"]}),
        (int | None, {"type": ["integer", "null"]}),
        (list[int] | str, {"anyOf": [{"type": "array", "items": {"type": "integer"}}, {"type": "string"}]}),
        (int | Any, {}),
        (Literal["a", "b"], {"type": "string", "enum": ["a", "b"]}),
        (Literal["a", 1, True] | None, {"anyOf": [{"type": "string", "enum": ["a"]}, {"type": "integer", "enum": [1]}, {"type": "boolean"}, {"type": "null"}]}),
        (
            list[Literal[True] | None] | list[Literal[True] | None | str],
            {"anyOf": [{"type": "array", "items": {"type": ["boolean", "null"]}}, {"type": "array", "items": {"type": ["boolean", "null", "string"]}}]},
        ),
        (Path, {"type": "string"}),
        (dt.date, {"type": "string", "description": "a date, such as 2026-12-24"}),
        (Annotated[dt.date, "the first day"], {"type": "string", "description": "the first day"}),
        (
            Address,
            {
                "type": "object",
                "properties": {"street": {"type": "string", "description": "with the number"}, "zip": {"type": "string"}},
                "required": ["street"],
                "additionalProperties": False,
            },
        ),
    ],
)
def test_each_type(hint, schema):
    assert argument(hint) == schema


def test_an_argument_that_can_be_left_out_does_not_mention_null():
    assert argument(str | None, default=None) == {"type": "string"}
    assert argument(str | None, default="x") == {"type": ["string", "null"], "default": "x"}
    assert argument(float, default=float("inf")) == {"type": "number"}
    assert argument(list[str], default=[]) == {"type": "array", "items": {"type": "string"}}


def test_a_type_that_holds_itself_is_described_once():
    folder = argument(Folder)
    assert folder["properties"]["folders"] == {"type": "array", "items": {"type": "object", "description": "another Folder"}}

    def tidy(folder: Folder): ...

    assert "tidy(folder: {name: str, folders?: list[...]})" in describe([tidy])
    assert run_tool({"name": "tidy", "arguments": {"folder": {"name": "a", "folders": [{"name": "b"}]}}}, [tidy]).ok


def test_pydantic_models():
    pydantic = pytest.importorskip("pydantic")

    class Person(pydantic.BaseModel):
        age: int = pydantic.Field(description="in years")
        nick: str | None = None

    assert argument(Person)["properties"] == {"age": {"type": "integer", "description": "in years"}, "nick": {"type": "string"}}
    assert argument(Annotated[int, pydantic.Field(description="how many")]) == {"type": "integer", "description": "how many"}


def test_ollama_hears_in_words_what_its_package_leaves_out():
    def send(to: Address, note: Annotated[list[int] | str, "what to say"]): ...

    properties = schemas_for([send], "ollama")[0]["function"]["parameters"]["properties"]
    assert properties["to"]["description"] == "Its form: {street: str, zip?: str}"
    assert properties["note"]["description"] == "what to say. Its form: list[int] | str"
    assert "description" not in schemas_for([send])[0]["function"]["parameters"]["properties"]["to"]


def test_more_arguments():
    def tool(a: int, *rest, **more): ...

    parameters = schemas_for([tool])[0]["function"]["parameters"]
    assert list(parameters["properties"]) == ["a"] and parameters["additionalProperties"] is True


@pytest.mark.parametrize("provider", FORMS)
def test_descriptions_that_exist_are_put_in_another_form(provider):
    """Such as those of an MCP server, for tools that take anything."""
    parameters = {"type": "object", "properties": {"q": {"type": "string", "minLength": 2}}, "required": ["q"]}

    async def search(**args): ...

    made = schemas_for({"search": search, "ping": ping}, provider, [{"name": "search", "description": "Search the web.", "inputSchema": parameters}])
    first = made[0]["function_declarations"][0] if provider == "gemini" else made[0].get("function", made[0])
    assert first["name"] == "search" and first["description"] == "Search the web."
    assert parameters in first.values()
    assert schemas_for({"search": search}, "anthropic", made) == [{"name": "search", "description": "Search the web.", "input_schema": parameters}]


def test_functions_that_are_not_quite_functions():
    class Shop:
        def order(self, item: str) -> str:
            """Order something."""
            return item

    assert schemas_for([Shop().order], "anthropic")[0]["input_schema"]["required"] == ["item"]
    with pytest.raises(TypeError, match="make an object first, and pass its order"):
        schemas_for([Shop.order])
    with pytest.raises(TypeError, match="a lambda has no name"):
        schemas_for([lambda a: a])

    tomorrow = functools.partial(get_weather, days=1)
    schema = schemas_for([tomorrow], "anthropic")[0]
    assert schema["name"] == "get_weather" and schema["description"] == "Get the weather."
    assert run_tool({"name": "get_weather", "arguments": {"city": "Paris"}}, [tomorrow]).value == "Paris, 1, celsius"


HINTS = [
    str,
    int,
    float,
    bool,
    list[int],
    dict[str, float],
    int | str,
    str | None,
    Literal["a", "b"],
    Literal[1, 2],
    Address,
    list[Address],
    Unit,
]


@pytest.mark.parametrize("hint", HINTS)
def test_a_schema_says_the_same_as_the_type_hint(hint):
    """A tool with only the schema refuses and accepts what the function with type hints does."""

    def typed(x): ...

    typed.__annotations__["x"] = hint

    def bare(**args): ...

    schemas = schemas_for({"tool": typed}, "openai")
    for value in ("a", "5", "celsius", 1, 2, 2.5, True, None, [1, 2], ["a"], {"street": "x"}, {"a": 1.5}, [{"street": "x", "zip": "1"}], {}, []):
        call = {"name": "tool", "arguments": {"x": value}}
        with_hints, with_schema = fix(call, {"tool": typed}), fix(call, {"tool": bare}, schemas)
        assert with_hints.ok == with_schema.ok, (spell(hint), value, with_hints.problem, with_schema.problem)
