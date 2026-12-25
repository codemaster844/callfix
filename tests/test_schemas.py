"""Tools without type hints, described by the JSON schema that the model is shown."""

import asyncio

import pytest

from callfix import describe, find_calls, fix, run_tool, run_tools_async

PARAMETERS = {
    "type": "object",
    "properties": {
        "city": {"type": "string"},
        "days": {"type": "integer", "default": 3},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
        "tags": {"type": "array", "items": {"type": "string"}},
        "at": {"$ref": "#/$defs/Place"},
        "note": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "size": {"type": ["number", "null"]},
        "scores": {"type": "object", "additionalProperties": {"type": "number"}},
    },
    "required": ["city"],
    "$defs": {"Place": {"type": "object", "properties": {"lat": {"type": "number"}, "near": {"$ref": "#/$defs/Place"}}, "required": ["lat"]}},
}


def forecast(**args):
    return args


SCHEMAS = {
    "openai": {"type": "function", "function": {"name": "forecast", "parameters": PARAMETERS}},
    "responses": {"type": "function", "name": "forecast", "parameters": PARAMETERS},
    "anthropic": {"name": "forecast", "description": "x", "input_schema": PARAMETERS},
    "mcp": {"name": "forecast", "inputSchema": PARAMETERS},
    "gemini": {"function_declarations": [{"name": "forecast", "parameters": PARAMETERS}]},
}


def check(schema=PARAMETERS, function=forecast, **args):
    return fix({"name": "forecast", "arguments": args}, [function], [{"name": "forecast", "input_schema": schema}])


@pytest.mark.parametrize("schema", SCHEMAS.values(), ids=SCHEMAS)
def test_every_kind_of_description(schema):
    checked = fix({"name": "forecast", "arguments": {"City": "Paris", "days": "5"}}, [forecast], [schema])
    assert checked.args == {"city": "Paris", "days": 5} and len(checked.fixes) == 2


@pytest.mark.parametrize(
    "given, expected",
    [
        ({"unit": "Celsius"}, {"unit": "celsius"}),
        ({"tags": "a"}, {"tags": ["a"]}),
        ({"at": {"lat": "1.5"}}, {"at": {"lat": 1.5}}),
        ({"at": {"lat": 1, "near": {"lat": "2"}}}, {"at": {"lat": 1, "near": {"lat": 2}}}),
        ({"note": None, "size": "2.5"}, {"note": None, "size": 2.5}),
        ({"scores": {"a": "1"}}, {"scores": {"a": 1}}),
    ],
)
def test_repairs(given, expected):
    assert check(city="Paris", **given).args == {"city": "Paris", **expected}


def test_a_description_in_all_of():
    unit = {"type": "string", "enum": ["celsius", "fahrenheit"]}
    parameters = {"properties": {"unit": {"allOf": [{"$ref": "#/$defs/Unit"}], "default": "celsius"}}, "$defs": {"Unit": unit}}
    checked = fix({"name": "f", "arguments": {"unit": "Celsius"}}, {"f": lambda **args: args}, [{"name": "f", "input_schema": parameters}])
    assert checked.args == {"unit": "celsius"}


def test_a_good_call_is_not_changed():
    args = {"city": "5", "days": 2, "unit": "celsius", "tags": [], "at": {"lat": 1.5}, "note": "x", "size": None, "scores": {}}
    checked = check(**args)
    assert checked.args == args and not checked.fixes
    assert check(city="Paris").args == {"city": "Paris"}


def test_messages():
    assert "city is missing" in check().problem
    assert "days: int" in check().problem and "tags: list[str] (optional)" in check().problem
    assert "at.lat is missing" in check(city="Paris", at={}).problem
    assert not check(city="Paris", colour="red").ok


def test_more_arguments_only_when_the_schema_allows_them():
    assert check({"type": "object"}, anything=1).args == {"anything": 1}
    assert not check({"type": "object", "properties": {}}, anything=1).ok
    assert check({**PARAMETERS, "additionalProperties": True}, city="Paris", colour="red").args == {"city": "Paris", "colour": "red"}


def test_type_hints_come_first():
    def forecast(city, days: str = "3"):
        return city, days

    assert check(function=forecast, city=5, days="5").args == {"city": "5", "days": "5"}


@pytest.mark.parametrize(
    "schema",
    [
        {"$ref": "#/nowhere"},
        {"type": "array", "items": True},
        {"enum": [{"a": 1}]},
        {"enum": []},
        {"anyOf": []},
        {"type": []},
        {"type": "surprise"},
        {"allOf": [{"type": "string"}, {"minLength": 1}]},
        True,
        None,
    ],
)
def test_odd_schemas_leave_the_value_alone(schema):
    value = [{"a": 1}]
    assert check({"type": "object", "properties": {"x": schema}}, x=value).args == {"x": value}


def test_calls_in_text_by_the_order_of_the_schema():
    assert find_calls('forecast("Paris", days=5)', [forecast], [SCHEMAS["mcp"]]) == [{"name": "forecast", "arguments": {"city": "Paris", "days": 5}}]


def test_schemas_that_are_not_descriptions():
    with pytest.raises(TypeError, match="schemas should be"):
        run_tool({"name": "forecast", "arguments": {}}, [forecast], ["forecast"])
    # Ollama takes functions, and providers have tools of their own, such as web search.
    assert run_tool({"name": "forecast", "arguments": {}}, [forecast], [forecast, {"type": "web_search"}]).ok


def test_the_types_of_the_real_packages():
    genai = pytest.importorskip("google.genai.types")
    declared = genai.FunctionDeclaration(
        name="forecast",
        parameters=genai.Schema(
            type="OBJECT",
            properties={"days": genai.Schema(type="INTEGER", nullable=True), "x": genai.Schema(any_of=[genai.Schema(type="BOOLEAN")])},
        ),
    )
    tool = genai.Tool(function_declarations=[declared])
    assert fix({"name": "forecast", "arguments": {"days": "5", "x": "true"}}, [forecast], [tool]).args == {"days": 5, "x": True}
    ollama = pytest.importorskip("ollama")

    def real(days: int):
        """Forecast."""

    tool = ollama._utils.convert_function_to_tool(real)
    assert fix({"name": "real", "arguments": {"days": "5"}}, {"real": forecast}, [tool]).args == {"days": 5}


def test_mcp_server():
    mcp = pytest.importorskip("mcp")
    module = pytest.importorskip("mcp.server.mcpserver")  # Version 2 of the package.
    server = module.MCPServer("weather")

    @server.tool()
    def forecast(city: str, days: int = 3) -> str:
        if city == "Atlantis":
            raise module.exceptions.ToolError("no such city")
        return f"{city}: {days} days of sun"

    def through(client, name):
        async def call(**args):
            return await client.call_tool(name, args)

        return call

    async def main():
        async with mcp.Client(server) as client:
            found = (await client.list_tools()).tools
            tools = {tool.name: through(client, tool.name) for tool in found}
            asked = [{"City": "Paris", "days": "5"}, {"city": "Atlantis"}, {"days": 1}]
            content = [{"type": "tool_use", "id": str(n), "name": "forecast", "input": a} for n, a in enumerate(asked)]
            return await run_tools_async({"role": "assistant", "content": content, "stop_reason": "tool_use"}, tools, found)

    good, failed, refused = asyncio.run(main())[1]["content"]
    assert good["content"] == "Paris: 5 days of sun" and good.ok
    assert failed["is_error"] and "no such city" in failed["content"]
    assert refused["is_error"] and "city is missing" in refused["content"]


def test_a_schema_that_refers_to_itself_is_quick_and_checked_at_every_level():
    """With five references, the first version took five seconds for each call."""
    names = [f"k{i}" for i in range(12)]
    ref = {"$ref": "#/$defs/Filter"}
    inner = {"type": "object", "properties": {"size": {"type": "integer"}, **{n: {"type": "array", "items": ref} for n in names}}}
    schema = {"type": "object", "properties": {"filter": ref}, "required": ["filter"], "$defs": {"Filter": inner}}
    checked = check(schema, filter={"k0": [{"k1": [{"size": "5"}]}]})
    assert checked.args == {"filter": {"k0": [{"k1": [{"size": 5}]}]}}
    assert "filter.k0[0].size should be int" in check(schema, filter={"k0": [{"size": "big"}]}).problem
    assert len(describe([forecast], [{"name": "forecast", "input_schema": schema}])) < 1000


@pytest.mark.parametrize("value", ["a", ["a", ["b"]], [[], [["c"]]]])
def test_a_list_of_itself(value):
    texts = {"anyOf": [{"type": "string"}, {"type": "array", "items": {"$ref": "#/properties/x"}}]}
    schema = {"type": "object", "properties": {"x": texts}, "required": ["x"]}
    assert check(schema, x=value).args == {"x": value}
    problem = check(schema, x=[["a", 5.5]]).problem
    assert "x[0]" in problem or "x should be" in problem
    assert check(schema).problem.startswith("forecast was not run")


@pytest.mark.parametrize("target", ["#/$defs/A", "#/$defs/B", "#/$defs/Missing", "#"])
def test_references_that_lead_nowhere_allow_anything(target):
    schema = {"type": "object", "properties": {"x": {"$ref": target}}, "$defs": {"A": {"$ref": "#/$defs/B"}, "B": {"$ref": "#/$defs/A"}}}
    assert check(schema, x={"x": {}}).ok
