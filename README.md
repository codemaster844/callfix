# callfix

Your AI agent asks for tools. callfix runs them, even when a request is a little wrong, and gives you the messages to send back.

```python
from callfix import run_tools

tools = [get_weather, send_email]  # your own functions

for _ in range(20):  # a limit, so that a confused model can't go on forever
    response = client.chat.completions.create(model=model, messages=messages, tools=schemas)
    new = run_tools(response, tools)
    if not new:
        break  # the model asked for nothing more, so this is its answer
    messages += new
```

Install it with `pip install callfix`. The same line works with OpenAI, Anthropic, Gemini and Ollama. There is no account to make, and it doesn't need any other package.

## Why

Most agents run a tool with a line like this:

```python
result = TOOLS[call.function.name](**json.loads(call.function.arguments))
```

It works until the model writes `"5"` instead of `5`, `getWeather` instead of `get_weather`, or JSON with a comma too many. Then your program crashes. With callfix, it carries on:

| The model sends | What happens |
| --- | --- |
| `getWeather`, `{'location': 'Paris', 'days': "5",}` | `get_weather(city="Paris", days=5)` runs |
| `{"city": "Paris", "days": "soon"}` | Nothing runs. The model is told that days should be a whole number |
| `{"path": "app.py", "content": "import os\nimp` | Nothing runs. The model is told that its call was cut off |
| a good call, but your function raises an error | The model is told what the error was, and can try something else |

When a call can't be repaired, the model gets a message it can act on:

```
get_weather was not run, because the call has a problem:
- city is missing
- days should be int, but you sent 'soon'
Call it again as: get_weather(city: str, days: int = 3)
```

## With your provider

`run_tools` takes the model's whole answer. It returns the model's own message and the results, in the form and order that provider expects:

| Provider | `response` comes from | Add the new messages to |
| --- | --- | --- |
| OpenAI, and services that copy it | `client.chat.completions.create` | `messages` |
| OpenAI Responses | `client.responses.create` | `input` |
| Anthropic | `client.messages.create` | `messages` |
| Gemini | `client.models.generate_content` | `contents` |
| Ollama | `ollama.chat` | `messages` |

For async functions, use `await run_tools_async(response, tools)`. The tools of one answer then run at the same time.

If you stream, pass the finished message, such as Anthropic's `stream.get_final_message()`.

To handle each call yourself, use `run_tool(call, tools)`. It takes one call and returns one reply. A reply is an ordinary dict with a few extras for you: `reply.ok`, `reply.value` (what your function returned), `reply.fixes` (what was repaired, in plain words) and `reply.error` (the exception, if there was one).

## What it repairs

Only what has one sensible reading:

- **Names:** another style (`filePath` for `file_path`), or a common other word for the same thing (`filename` for `path`).
- **Values:** `"5"` for a number, `"true"` for a yes or no, `"Celsius"` for `"celsius"`, one item where a list belongs, a list or object sent as text.
- **JSON:** single quotes, extra commas, code fences, `True` and `None`, arguments wrapped in another object.

It uses your type hints, so add them: `def get_weather(city: str, days: int = 3)`. Dates, paths, `Literal`, enums, dataclasses, TypedDicts and Pydantic models work. If you can't add them, pass the tool descriptions that you send to the model: `run_tools(response, tools, schemas)`. An argument with neither is passed on as it came.

## What it won't do

- **Run half a call.** When a model reaches its length limit in the middle of writing a file, the call is not completed for it. Anthropic's package can hand you such a call [looking whole](https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons), with half a file in it. Only the answer around it says that it was cut off. `run_tools` reads that and `run_tool` can't, because it sees one call.
- **Guess the tool.** `delete_user` is never run for `delete_users`. The model is asked again.
- **Drop an argument.** If the model sends `dry_run=True` and your function has no such argument, nothing runs.
- **Change a good call.** It arrives as it was sent.

## Small local models

Small models often write the call in their answer as text, and `tool_calls` stays empty. Then your program thinks that the model is done. callfix logs a warning when that happens. Turn this on to run those calls:

```python
messages += run_tools(response, tools, in_text=True)
```

It knows how Qwen, Llama, Gemma, Mistral, DeepSeek, gpt-oss, GLM, Phi, Granite and others write a call. It only counts a call inside the model's own marks, such as `<tool_call>`, or an answer that is nothing but calls. A call that is mentioned in a sentence is left alone. `find_calls(text, tools)` does only the finding.

## MCP tools

The tools of an MCP server work the same way. Their descriptions take the place of type hints:

```python
def through(name):
    async def call(**args):
        return await client.call_tool(name, args)

    return call


found = (await client.list_tools()).tools
tools = {tool.name: through(tool.name) for tool in found}

messages += await run_tools_async(response, tools, found)
```

## Ask before running

`fix` checks a call without running it, so that you can show it to someone first:

```python
from callfix import fix

checked = fix(call, tools)
if checked.ok and input(f"Run {checked.name} with {checked.args}? ") == "y":
    checked.run()
```

## How it was tested

On the answers of 109 model set-ups published by the [Berkeley Function Calling Leaderboard](https://github.com/HuanzhiMao/BFCL-Result) (December 2025), limited to questions the models got wrong:

- 11,516 calls had a valid form. callfix changed none of them.
- 345 calls had a broken one. It repaired 63, and wrote a message for the other 282.
- 500 calls were cut off at every possible point, 40,588 in all. It ran none of them.

The forms in which models write a call as text come from the models' own templates and from the tests of vLLM. Each one was cut off at every point too, and none of the half calls ran.

Big hosted models rarely break a call on questions as simple as these, so there you will mostly notice that a failing tool no longer stops your program. Repairs matter more with small models. The replies were checked against the OpenAI, Anthropic, Ollama and Google Gen AI packages, and the MCP tools against a server made with the MCP package, but not with live calls to a model.

## Usage counts

callfix can count which of its features you use. This is off unless you turn it on with `callfix usage on`, and nothing is sent yet, because there is nowhere to send it.

`callfix usage` shows every name it would count and the exact report. It holds whole numbers, the versions of callfix and Python, and your system, such as Windows. It never holds the names of your tools, their arguments or results, prompts, answers, keys or an ID. `callfix usage off` deletes everything, and `DO_NOT_TRACK=1` keeps it off.

## Good to know

- Only calls to your own functions are run. Other things a provider can ask for, such as a click on a screen, are left to you.
- A repaired call is still a call the model chose. callfix doesn't check whether it is safe or sensible.
- The text of your function's errors goes to the model. Keep secrets out of it.
- `callfix` writes each repair to Python's `logging` at the INFO level.

This is an early version, so names and messages may still change. MIT licence.
