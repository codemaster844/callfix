# Changelog

## 0.1.0 (2026-12-24)

First release, an early version: names and messages may still change.

- `run_tools` takes the whole answer of OpenAI, Anthropic, Gemini or Ollama, runs the tools it asks for, and returns the messages to add. `run_tool` does it for a single call. `run_tools_async` and `run_tool_async` are for async functions.
- Repairs names, values and JSON when there is one way to read them, and otherwise tells the model what to change.
- Never runs a call that was cut off, also when the provider hands it over looking whole.
- Takes tool descriptions (JSON schemas) for functions without type hints, and works with MCP tools.
- `fix` checks a call without running it.
- Usage counts, off unless you turn them on with `callfix usage on`. Nothing is sent: there is nowhere to send it yet.
- Finds calls that a small model wrote as text, in the forms of Qwen, Llama, Gemma, Mistral, DeepSeek, gpt-oss, GLM, Phi, Granite and others.
