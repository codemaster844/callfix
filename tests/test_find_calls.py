import pytest

from callfix import find_calls, fix, run_tool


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
        # Some models leave out the opening tag. What they only draft while thinking doesn't count.
        ('Maybe <tool_call>{"name": "now"}</tool_call>. No.</think><tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>', [PARIS]),
        ('Maybe <tool_call>{"name": "now"}</tool_call>. No need.\n</think>\n\nIt is noon.', []),
        ('{"name": "get_weather", "parameters": {"city": "Paris"}}\n</think>\n\nIt is sunny in Paris.', [PARIS]),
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


# The ways in which popular models write a call. The texts follow each model's own template, or the tests of vLLM.
FORMS = {
    "Qwen, Hermes, SmolLM": '<tool_call>\n{"name": "write", "arguments": {"path": "a.py", "text": "x = \\"1\\"\\ny"}}\n</tool_call>',
    "Qwen3-Coder": '<tool_call>\n<function=write>\n<parameter=path>\na.py\n</parameter>\n<parameter=text>\nx = "1"\ny\n</parameter>\n</function>\n</tool_call>',
    "MiniMax": '<minimax:tool_call><invoke name="write"><parameter name="path">a.py</parameter><parameter name="text">x = "1"\ny</parameter></invoke></minimax:tool_call>',
    "MiniCPM": '<function name="write"><param name="path">a.py</param><param name="text">x = "1"\ny</param></function>',
    "GLM": '<tool_call>write\n<arg_key>path</arg_key>\n<arg_value>a.py</arg_value>\n<arg_key>text</arg_key>\n<arg_value>x = "1"\ny</arg_value>\n</tool_call>',
    "DeepSeek V3, R1": '<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>write\n```json\n{"path": "a.py", "text": "x = \\"1\\"\\ny"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>',
    "DeepSeek V3.1": '<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>write<｜tool▁sep｜>{"path": "a.py", "text": "x = \\"1\\"\\ny"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>',
    "Mistral": '[TOOL_CALLS]write[ARGS]{"path": "a.py", "text": "x = \\"1\\"\\ny"}',
    "Mistral with an id": '[TOOL_CALLS]write[CALL_ID]abc123def[ARGS]{"path": "a.py", "text": "x = \\"1\\"\\ny"}',
    "older Mistral": '[TOOL_CALLS] [{"name": "write", "arguments": {"path": "a.py", "text": "x = \\"1\\"\\ny"}}]',
    "gpt-oss": '<|channel|>commentary to=functions.write <|constrain|>json<|message|>{"path": "a.py", "text": "x = \\"1\\"\\ny"}<|call|>',
    "Gemma 4": '<|tool_call>call:write{path:<|"|>a.py<|"|>,text:<|"|>x = "1"\ny<|"|>}<tool_call|>',
    "FunctionGemma": '<start_function_call>call:write{path:<escape>a.py<escape>,text:<escape>x = "1"\ny<escape>}<end_function_call>',
    "Phi-4-mini": 'functools[{"name": "write", "arguments": {"path": "a.py", "text": "x = \\"1\\"\\ny"}}]',
    "Granite": '<|tool_call|> [{"name": "write", "arguments": {"path": "a.py", "text": "x = \\"1\\"\\ny"}}]',
    "Llama": '<|python_tag|>{"name": "write", "parameters": {"path": "a.py", "text": "x = \\"1\\"\\ny"}}',
    "LFM2": "<|tool_call_start|>[write(path='a.py', text='x = \"1\"\\ny')]<|tool_call_end|>",
    "InternLM": '<|action_start|><|plugin|>{"name": "write", "parameters": {"path": "a.py", "text": "x = \\"1\\"\\ny"}}<|action_end|>',
    "Apertus": '<|tools_prefix|>[{"write": {"path": "a.py", "text": "x = \\"1\\"\\ny"}}]<|tools_suffix|>',
}


def write(path: str, text: str = "", times: int = 1) -> str:
    return "ok"


@pytest.mark.parametrize("form", FORMS)
def test_every_model_writes_calls_in_its_own_way(form):
    wanted = {"path": "a.py", "text": 'x = "1"\ny'}
    starts = "" if form == "Phi-4-mini" else "I will write the file.\n"
    (call,) = find_calls(starts + FORMS[form], [write, now])
    reply = fix(call, [write, now])
    assert (reply.name, reply.args, reply.fixes) == ("write", wanted, [])
    if form != "Phi-4-mini":
        assert len(find_calls(FORMS[form] + "\n" + FORMS[form], [write, now])) == 2


@pytest.mark.parametrize("form", FORMS)
def test_no_form_runs_when_it_is_cut_off(form):
    text = FORMS[form]
    whole = fix(find_calls(text, [write])[0], [write]).args
    for end in range(len(text)):
        for call in find_calls(text[:end], [write]):
            checked = fix(call, [write])
            assert not checked.ok or checked.args == whole, text[:end]


def test_numbers_and_calls_without_arguments():
    assert fix(find_calls("<tool_call>now</tool_call>", [now])[0], [now]).ok
    assert fix(find_calls('<function name="now"></function>', [now])[0], [now]).ok
    assert find_calls('<|tool_call>call:write{path:<|"|>a<|"|>,times:3}<tool_call|>', [write])[0]["arguments"] == {"path": "a", "times": 3}
    assert find_calls('<tool_call>write</tool_call> {"arguments": {"path": "a"}}', [write]) == []
    glm = "<tool_call>write<arg_key>path</arg_key><arg_value>5</arg_value><arg_key>times</arg_key><arg_value>3</arg_value></tool_call>"
    assert fix(find_calls(glm, [write])[0], [write]).args == {"path": "5", "times": 3}


def test_a_full_stop_after_a_call():
    (call,) = find_calls('<tool_call>{"name": "write", "arguments": {"path": "a"}}.', [write])
    assert fix(call, [write]).ok


def test_a_call_without_a_tag_in_front_of_others():
    plain = '{"name": "write", "arguments": {"path": "a"}}'
    tagged = '<tool_call>{"name": "write", "arguments": {"path": "b"}}</tool_call>'
    assert [fix(c, [write]).args["path"] for c in find_calls(plain + "\n" + tagged, [write])] == ["a", "b"]
    assert [fix(c, [write]).args["path"] for c in find_calls("For example " + plain + "\n" + tagged, [write])] == ["b"]


def test_calls_after_a_result_that_the_model_made_up():
    first = '<tool_call>{"name": "write", "arguments": {"path": "a"}}</tool_call>'
    second = first.replace('"a"', '"b"')
    text = f"{first}\n<tool_response>\nDone\n</tool_response>\n{second}"
    assert [fix(c, [write]).args["path"] for c in find_calls(text, [write])] == ["a"]
    plain = '{"name": "write", "arguments": {"path": "a"}}\n<tool_response>\nWritten. The file is ready.'
    assert len(find_calls(plain, [write])) == 1


def test_a_text_about_thinking_inside_a_call():
    text = '<tool_call>{"name": "write", "arguments": {"path": "<b></think></b>"}}</tool_call>'
    (call,) = find_calls(text, [write])
    assert fix(call, [write]).args["path"] == "<b></think></b>"
