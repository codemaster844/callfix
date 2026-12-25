# callfix

Your AI agent asks for tools. callfix runs them, even when a request is a little wrong, and gives you the messages to send back.

<video src="https://github.com/user-attachments/assets/26c12d7b-4e35-4c50-a7bb-5247a8d4a91e" controls width="720">
  <a href="https://github.com/user-attachments/assets/26c12d7b-4e35-4c50-a7bb-5247a8d4a91e"><img src="https://raw.githubusercontent.com/codemaster844/callfix/main/docs/video.png" alt="Watch the video, 40 seconds: callfix repairs an agent's broken tool call and runs the tool." width="720"></a>
</video>

```python
from openai import OpenAI
from callfix import run_tools, schemas_for


def get_weather(city: str, days: int = 3) -> str:
    """Get the weather forecast for a city."""
    return f"Sunny in {city} for the next {days} days."  # your own code


tools = [get_weather]
schemas = schemas_for(tools, "openai")  # tells the model about your functions

client = OpenAI()
messages = [{"role": "user", "content": "What will the weather be like in Paris?"}]

for _ in range(20):  # a limit, so that a confused model can't go on forever
    response = client.chat.completions.create(model="gpt-5.4-mini", messages=messages, tools=schemas)
    new = run_tools(response, tools)
    if not new:
        break  # the model asked for nothing more, so this is its answer
    messages += new

print(response.choices[0].message.content)
```

Install it with `pip install callfix`. The same two functions work with [OpenAI, Anthropic, Gemini and Ollama](#with-your-provider). There is no account to make, and it doesn't need any other package.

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
- city is missing; it should be str
Call it again with arguments of this form, and fill in every "...": {"days": 5, "city": "..."}
```

## Try it for free

[This small agent](https://github.com/codemaster844/callfix/blob/main/examples/local_agent.py) answers questions about the files in a folder. It runs on your own computer with [Ollama](https://ollama.com), so it costs nothing. Here the model got its first call wrong, and put it right when it saw the message:

```
$ python local_agent.py "Which port is in the config file?"
  list_files: list_files was not run, because the call has a problem: - path isn't an argument Call it again as: list_files()
  list_files: {"config.json": 31, "notes.txt": 33, "numbers.txt": 1892}
  read_file: {"name": "demo", "port": 8080}
The config file contains the port number **8080**.
```

The model is a small one, so it doesn't get every question right.

## Do you need it?

- **You have your own loop** that calls a model and runs its tools, or a coding agent wrote one for you: yes, callfix is made for that.
- **You use a framework** such as LangChain or Pydantic AI: probably not. It runs the tools for you.
- **You repair the JSON already**, with a package such as json-repair: that fixes the text of the arguments. callfix also looks at the tool's name, at the names and types of the arguments, and at whether the answer was cut off. Then it writes the reply to the model.

## With your provider

| Provider | `schemas` | `response` comes from | Add `new` to |
| --- | --- | --- | --- |
| OpenAI, and services that copy it | `schemas_for(tools, "openai")` | `client.chat.completions.create` | `messages` |
| OpenAI Responses | `schemas_for(tools, "responses")` | `client.responses.create` | `input` |
| Anthropic | `schemas_for(tools, "anthropic")` | `client.messages.create` | `messages` |
| Gemini | `schemas_for(tools, "gemini")` | `client.models.generate_content` | `contents` |
| Ollama | `schemas_for(tools, "ollama")` | `ollama.chat` | `messages` |

Pass the schemas as `tools=schemas`, or for Gemini as `config={"tools": schemas}`.

`schemas_for` writes them from the names, type hints and docstrings of your functions. To explain an argument, write about it in the docstring, or in its type hint: `city: Annotated[str, "in English"]`. If you already have schemas, keep them. callfix doesn't need its own.

With Ollama, `schemas_for` also says in words what is in an object, because Ollama's Python package leaves that out. It matters when a tool takes something like an address: in [a small test](https://github.com/codemaster844/callfix/blob/main/benchmarks/objects.py) with Qwen3 1.7B, 18 of 18 calls could be run, and 0 of 18 when the functions were passed to Ollama as they are.

`run_tools` takes the model's whole answer, so pass `response` itself, not `response.choices[0].message`. It returns the model's own message and the results, in the form and order that provider expects.

For async functions, use `await run_tools_async(response, tools)`. The tools of one answer then run at the same time.

To show the answer while it is being written, collect the pieces of the stream in a list, and pass the list:

```python
pieces = []
for piece in client.chat.completions.create(model=model, messages=messages, tools=schemas, stream=True):
    show(piece)  # your own code
    pieces.append(piece)

new = run_tools(pieces, tools)
```

This works for every provider in the table. If the connection broke off halfway, the last call doesn't run.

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

Small models make more mistakes, so this is where callfix helps most ([numbers below](#how-it-was-tested)). When Ollama can't use a call, you can get [an empty answer](https://github.com/ollama/ollama/issues/19187) without an error. callfix notices that the model did write something, and asks it again.

Some models have no support for tools at all. For those, `describe` puts your tools in the system message, and `in_text=True` finds the calls in the model's text:

```python
import ollama
from callfix import describe, run_tools

messages = [
    {"role": "system", "content": describe(tools)},
    {"role": "user", "content": "What will the weather be like in Paris?"},
]

for _ in range(20):
    response = ollama.chat(model="qwen3:1.7b", messages=messages)
    new = run_tools(response, tools, in_text=True)
    if not new:
        break
    messages += new

print(response.message.content)
```

`describe` makes its text from your type hints and docstrings, so you don't have to write JSON schemas. Don't use Ollama's own `tools` setting with it.

For a job with several steps, small models like to write all their calls at once and guess the results. Add `options={"stop": ["</tool_call>"]}` to `ollama.chat` to make the model wait for each result. Leave it out for questions that need several separate calls, because the model may then stop after the first one.

`in_text=True` knows how Qwen, Llama, Gemma, Mistral, DeepSeek, gpt-oss, GLM, Phi, Granite and others write a call. It only counts a call inside the model's own marks, such as `<tool_call>`, or an answer that is nothing but calls. A call that is mentioned in a sentence is left alone. Without it, callfix logs a warning when a call was written as text and not run. `find_calls(text, tools)` does only the finding.

## MCP tools

The tools of an MCP server work the same way. Their descriptions take the place of type hints, and `schemas_for` puts them in your provider's form:

```python
def through(name):
    async def call(**args):
        return await client.call_tool(name, args)

    return call


found = (await client.list_tools()).tools
tools = {tool.name: through(tool.name) for tool in found}
schemas = schemas_for(tools, "anthropic", found)

# and after each answer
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

Big hosted models rarely break a call on questions as simple as these, so there you will mostly notice that a failing tool no longer stops your program. Repairs matter more with small models. The replies were checked against the OpenAI, Anthropic, Ollama and Google Gen AI packages, and the MCP tools against a server made with the MCP package. It has not been run against the hosted services of OpenAI, Anthropic or Google yet.

Two small models did real tasks with seven tools, on a Mac with Ollama and with their thinking step off. Each way got 96 tries, and [a script](https://github.com/codemaster844/callfix/blob/main/benchmarks/small_models.py) checked what the tools were really asked to do:

| Tries that ended right, of 96 | Qwen3 1.7B | Qwen3 0.6B |
| --- | --- | --- |
| A plain loop, with the line under [Why](#why) | 79 | 43 |
| `run_tools` | 94 | 68 |
| `run_tools` with `describe` | 94 | 65 |

These are 12 simple tasks, tried 8 times each, so your own numbers will differ. Jobs that need several steps are much harder for models of this size, and there callfix made less difference: the bigger one got 8 of 28 right with a plain loop, 8 with `run_tools`, and 14 with `describe` and the `stop` setting above.

The wording of the messages was tested too. In another round of tasks, the two models made 51 calls that callfix could not repair. With the error text of Pydantic and "Fix the errors and try again", they corrected 2 of them. With callfix's message, which shows the model its own call with the wrong parts left blank, they corrected 34. A big model may do well with either.

## Usage counts

callfix can count which of its features you use. This is off unless you turn it on with `callfix usage on`, and nothing is sent yet, because there is nowhere to send it.

`callfix usage` shows every name it would count and the exact report. It holds whole numbers, the versions of callfix and Python, and your system, such as Windows. It never holds the names of your tools, their arguments or results, prompts, answers, keys or an ID. `callfix usage off` deletes everything, and `DO_NOT_TRACK=1` keeps it off.

## Good to know

- Only calls to your own functions are run. Other things a provider can ask for, such as a click on a screen, are left to you.
- A repaired call is still a call the model chose. callfix doesn't check whether it is safe or sensible.
- The text of your function's errors goes to the model. Keep secrets out of it.
- When one of your functions raises an error, the program carries on, and you see a warning with the file and line.
- `callfix` writes each repair, and each call it sent back, to Python's `logging` at the INFO level.

This is an early version, so names and messages may still change. MIT licence.

## Disclaimer

callfix comes as is, without any warranty. You use it at your own risk. As far as the law allows, its author isn't liable for any damage or loss that comes from using it. The full terms are in the [LICENSE](https://github.com/codemaster844/callfix/blob/main/LICENSE) file.
