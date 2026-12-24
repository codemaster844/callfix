# callfix

Your AI agent asks for a tool. callfix runs it, even when the request is a little wrong, and gives you the message to send back.

```python
from callfix import run_tool

for call in message.tool_calls:
    messages.append(run_tool(call, [get_weather, send_email]))
```

Install it with `pip install callfix`. The tools are your own Python functions. There is no account to make, and it doesn't need any other package.

## Why

Most agents run a tool with a line like this:

```python
result = TOOLS[call.function.name](**json.loads(call.function.arguments))
```

It works until the model writes `"5"` instead of `5`, `getWeather` instead of `get_weather`, or JSON with a comma too many. Then your program crashes. With `run_tool`, it carries on:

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

`run_tool` takes one tool call and returns a dict in the form that provider expects.

```python
# OpenAI
messages.append(message)
for call in message.tool_calls or []:
    messages.append(run_tool(call, tools))

# Anthropic
results = [run_tool(block, tools) for block in response.content if block.type == "tool_use"]
messages.append({"role": "assistant", "content": response.content})
messages.append({"role": "user", "content": results})

# Ollama
messages.append(response.message)
for call in response.message.tool_calls or []:
    messages.append(run_tool(call, tools))
```

OpenAI's Responses API and Gemini work too. For async functions, use `await run_tool_async(call, tools)`.

The reply is an ordinary dict with a few extras for you: `reply.ok`, `reply.value` (what your function returned), `reply.fixes` (what was repaired, in plain words) and `reply.error` (the exception, if there was one).

## What it repairs

Only what has one sensible reading:

- **Names:** another style (`filePath` for `file_path`), or a common other word for the same thing (`filename` for `path`).
- **Values:** `"5"` for a number, `"true"` for a yes or no, `"Celsius"` for `"celsius"`, one item where a list belongs, a list or object sent as text.
- **JSON:** single quotes, extra commas, code fences, `True` and `None`, arguments wrapped in another object.

It uses your type hints, so add them: `def get_weather(city: str, days: int = 3)`. Dates, paths, `Literal`, enums, dataclasses, TypedDicts and Pydantic models work. An argument without a type hint is passed on as it came.

## What it won't do

- **Run half a call.** When a model reaches its length limit in the middle of writing a file, the call is not completed for it.
- **Guess the tool.** `delete_user` is never run for `delete_users`. The model is asked again.
- **Drop an argument.** If the model sends `dry_run=True` and your function has no such argument, nothing runs.
- **Change a good call.** It arrives as it was sent.

## Small local models

Small models often write the call in their answer as text, and `tool_calls` stays empty. `find_calls` picks it out:

```python
from callfix import find_calls

calls = message.tool_calls or find_calls(message.content, tools)
```

It only counts a call inside a tag such as `<tool_call>`, or an answer that is nothing but calls. A call that is mentioned in a sentence is left alone.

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

Big hosted models rarely break a call on questions as simple as these, so there you will mostly notice that a failing tool no longer stops your program. Repairs matter more with small models. The replies were checked against the OpenAI, Anthropic, Ollama and Google Gen AI packages, but not with live calls.

## Good to know

- A repaired call is still a call the model chose. callfix doesn't check whether it is safe or sensible.
- The text of your function's errors goes to the model. Keep secrets out of it.
- `callfix` writes each repair to Python's `logging` at the INFO level.

This is an early version, so names and messages may still change. MIT licence.
