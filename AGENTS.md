# callfix, for coding agents

Use it when a Python program runs tools for an AI model: any loop that reads `tool_calls` or `tool_use` blocks and calls Python functions.

Replace the lines that parse the arguments, call the function, catch errors and build the reply with one call:

```python
from callfix import run_tool

reply = run_tool(call, tools)
```

- `call` is one tool call exactly as the provider's package gives it: an item of `message.tool_calls` (OpenAI, Ollama), a `tool_use` block (Anthropic), a `function_call` item (OpenAI Responses) or part (Gemini). Don't parse its arguments first.
- `tools` is a list of the functions, or a dict of name to function. The names must match the ones in the schemas sent to the model.
- `reply` is the finished message or block for that provider, as a dict. OpenAI and Ollama: append it to `messages`. Anthropic: collect one per `tool_use` block and send the list as the `content` of one user message. Don't build the reply by hand, and don't wrap the call in try/except.
- It never raises because of what the model sent or what the tool did. Look at `reply.ok`, `reply.value`, `reply.error` and `reply.fixes` if the program needs them.
- Give every tool type hints. Repairs and messages come from them.
- Async tools: `await run_tool_async(call, tools)`.
- To ask a person first: `checked = fix(call, tools)`, then `checked.ok`, `checked.name`, `checked.args`, `checked.problem`, `checked.run()`.
- Small local models that write calls as text: `calls = message.tool_calls or find_calls(message.content, tools)`.
- It doesn't make the tool schemas and doesn't call the model. Leave that code as it is.
