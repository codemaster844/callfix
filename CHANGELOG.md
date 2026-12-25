# Changelog

## 0.2.0 (2026-12-25)

- `schemas_for(tools, "openai")` writes the tool descriptions to send to the model, from your functions. It also does so for OpenAI's Responses API, Anthropic, Gemini and Ollama, and it can put the descriptions of MCP tools in any of these forms.
- Passing only a part of the answer, such as `response.choices[0].message`, or the answer in a list, now raises an error that says what to pass. Before, no tool ran and nothing was said, so the program stopped as if the model were done.
- When one of your functions raises an error, you now see a warning with the file and line. Before, only the model was told.
- Schemas that refer to themselves, such as nested filters, are read once. Before, one with five such references took seconds for each call, and `describe` wrote a megabyte about it.
- A type that is a list of itself no longer ends in a `RecursionError`, and a type that holds itself, such as a tree, is described once.
- One value is no longer put in a list inside a list.
- Functions made with `functools.partial` work in a list of tools.
- Clearer errors for a forgotten `await`, an async function in `run_tools`, a lambda, and a method without its object.

## 0.1.0 (2026-12-25)

First release, an early version: names and messages may still change.

- `run_tools` takes the whole answer of OpenAI, Anthropic, Gemini or Ollama, runs the tools it asks for, and returns the messages to add. `run_tool` does it for a single call. `run_tools_async` and `run_tool_async` are for async functions.
- Repairs names, values and JSON when there is one way to read them, and otherwise tells the model what to change.
- Never runs a call that was cut off, also when the provider hands it over looking whole.
- Takes tool descriptions (JSON schemas) for functions without type hints, and works with MCP tools.
- `fix` checks a call without running it.
- Takes a streamed answer too, as a list of its pieces. If the stream broke off, its last call doesn't run.
- Usage counts, off unless you turn them on with `callfix usage on`. Nothing is sent: there is nowhere to send it yet.
- When a call can't be repaired, the model sees its own call with the wrong parts left blank. In tests with small models, that made them correct themselves more often than a list of the tool's arguments.
- Notices an answer that arrived empty although the model wrote something, as Ollama does with a call that it can't read, and asks the model again.
- `describe` tells a model about your tools in its system message, made from type hints and docstrings. With `run_tools(..., in_text=True)`, it gives tools to a model that has no support for them.
- Finds calls that a small model wrote as text, in the forms of Qwen, Llama, Gemma, Mistral, DeepSeek, gpt-oss, GLM, Phi, Granite and others.
