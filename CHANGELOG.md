# Changelog

## 0.1.0 (2026-12-24)

First release, an early version: names and messages may still change.

- `run_tool` runs the tool a model asked for and returns the reply for OpenAI, Anthropic, Gemini or Ollama. `run_tool_async` does the same for async functions.
- Repairs names, values and JSON when there is one way to read them, and otherwise tells the model what to change.
- Never runs a call that was cut off.
- `fix` checks a call without running it.
- `find_calls` finds calls that a small model wrote as text.
