import pytest

from callfix import find_calls, run_tool


def get_weather(city: str, days: int = 3):
    return f"{city} {days}"


def now():
    return "noon"


TOOLS = [get_weather, now]
PARIS = {"name": "get_weather", "arguments": {"city": "Paris"}}
ROME = {"name": "get_weather", "arguments": {"city": "Rome"}}


@pytest.mark.parametrize(
    ("text", "calls"),
    [
        ('<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>', [PARIS]),
        ('Let me look.\n<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}', [PARIS]),
        ('<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>' * 2, [PARIS, PARIS]),
        ('<think>I could call now().</think>{"name": "get_weather", "parameters": {"city": "Paris"}}', [PARIS]),
        ('```json\n[{"name": "get_weather", "arguments": {"city": "Paris"}}]\n```', [PARIS]),
        ('{"name": "get_weather", "parameters": {"city": "Paris"}}; {"name": "get_weather", "parameters": {"city": "Rome"}}', [PARIS, ROME]),
        ('{"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}', [PARIS]),
        ('{"get_weather": {"city": "Paris"}}', [PARIS]),
        ('[TOOL_CALLS][{"name": "get_weather", "arguments": {"city": "Paris"}}]', [PARIS]),
        ('<|python_tag|>{"name": "get_weather", "parameters": {"city": "Paris"}}<|eom_id|>', [PARIS]),
        ("[get_weather(city='Paris'), get_weather(\"Rome\")]", [PARIS, ROME]),
        ('get_weather({"city": "Paris"})', [PARIS]),
        ('<function=get_weather>{"city": "Paris"}</function>', [{**PARIS, "arguments": '{"city": "Paris"}'}]),
        ("<tool_call><function=get_weather><parameter=city>\nParis\n</parameter></function></tool_call>", [PARIS]),
        ("now()", [{"name": "now", "arguments": {}}]),
    ],
)
def test_found(text, calls):
    assert find_calls(text, TOOLS) == calls
    assert all(run_tool(c, TOOLS).ok for c in calls)


@pytest.mark.parametrize(
    "text",
    [
        "",
        None,
        "It is sunny in Paris.",
        'You could call get_weather(city="Paris").',
        'For example:\n```json\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n```\nShall I?',
        '{"name": "Bob", "arguments": {"a": 1}}',
        '{"name": "get_weather", "colour": "red"}',
        "{'a': 1}",
        "[]",
        "os.remove('x')",
        "[get_weather(city=name)]",
        "get_weather('Paris', city='Rome')",
        "x = get_weather('Paris')",
        "get_weather('Paris'",
        "(" * 5000,
    ],
)
def test_not_a_call(text):
    assert find_calls(text, TOOLS) == []


def test_a_call_cut_off_in_its_tag_is_passed_on_and_not_run():
    for text in ('<tool_call>{"name": "get_weather", "arguments": {"city": "Par', "<function=get_weather><parameter=city>Par"):
        assert "cut off" in run_tool(find_calls(text, TOOLS)[0], TOOLS).text
