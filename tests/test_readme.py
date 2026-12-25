"""What the README shows is what callfix does."""

import ast
import json
import re
from pathlib import Path

import callfix

ROOT = Path(__file__).parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")


def get_weather(city: str, days: int = 3) -> str:
    return f"{city}, {days}"


def write_file(path: str, content: str) -> str:
    raise AssertionError("half a file was written")


def call(name, arguments):
    return {"id": "c", "type": "function", "function": {"name": name, "arguments": arguments}}


def row(start):
    """The arguments in the row of the table that starts this way."""
    return next(line for line in README.splitlines() if line.startswith(f"| {start}")).split("`")


def test_the_code_is_python_and_uses_names_that_exist():
    blocks = re.findall(r"```python\n(.*?)```", README, re.DOTALL)
    assert len(blocks) >= 5
    programs = [file.read_text(encoding="utf-8") for folder in ("examples", "benchmarks") for file in (ROOT / folder).glob("*.py")]
    for code in blocks + programs:
        for node in ast.walk(compile(code, "README.md", "exec", ast.PyCF_ONLY_AST | ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)):
            if isinstance(node, ast.ImportFrom) and node.module == "callfix":
                assert all(name.name in callfix.__all__ for name in node.names)


def test_the_first_table():
    _, name, _, arguments, _, becomes, _ = row("`getWeather`")
    reply = callfix.run_tool(call(name, arguments), [get_weather])
    assert becomes == 'get_weather(city="Paris", days=5)'
    assert reply.ok and reply.value == "Paris, 5"
    refused = callfix.run_tool(call("get_weather", row('`{"city": "Paris", "days": "soon"}`')[1]), [get_weather])
    assert not refused.ok and "days should be int" in refused["content"]
    half = callfix.run_tool(call("write_file", row('`{"path": "app.py"')[1]), [write_file])
    assert not half.ok and "cut off" in half["content"]


def test_the_message():
    shown = re.search(r"```\n(get_weather was not run.*?)\n```", README, re.DOTALL).group(1)
    assert callfix.run_tool(call("get_weather", json.dumps({"days": 5})), [get_weather])["content"] == shown
