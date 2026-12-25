# callfix, for coding agents

Use it when a Python program runs tools for an AI model: any loop that reads `tool_calls` or `tool_use` blocks and calls Python functions.

Replace the lines that read the calls, parse the arguments, call the functions, catch errors and build the messages with one call:

```python
from callfix import run_tools

new = run_tools(response, tools)
if not new:
    ...  # the model asked for no tool, so response is its final answer
messages += new
```

- `response` is the whole answer as the provider's package gives it: OpenAI chat or Responses, Anthropic, Gemini `generate_content`, or Ollama. For a stream, collect every piece in a list and pass the list.
- `tools` is a list of the functions, or a dict of name to function. The names must match the ones in the schemas sent to the model.
- `new` already holds the model's own message, followed by the results. Don't append the model's message yourself, or it is there twice. For OpenAI Responses, add `new` to the `input` list. For Gemini, add it to `contents`. When `new` is empty, nothing was added, so append the final answer yourself if the conversation goes on.
- Keep the program's limit on the number of rounds, or add one.
- It never raises because of what the model sent or what a tool did. Don't wrap it in try/except.
- Give every tool type hints. Repairs and messages come from them. If a tool has none, pass the schemas too: `run_tools(response, tools, schemas)`. MCP tools: pass what `list_tools()` gave as `schemas`.
- Async tools: `await run_tools_async(response, tools)`.
- Small local models: put `describe(tools)` in the system message, leave out the provider's `tools` setting, and use `run_tools(response, tools, in_text=True)`. No schemas are needed then. Only for chat APIs such as Ollama's or OpenAI's.
- If the program needs to look at each call, use `reply = run_tool(call, tools)` for one item of `message.tool_calls`, one `tool_use` block, one `function_call` item or one Gemini part. `reply` is the finished message or block, with `reply.ok`, `reply.value`, `reply.error` and `reply.fixes`. For Anthropic, send all the replies of one answer in one user message.
- To ask a person first: `checked = fix(call, tools)`, then `checked.ok`, `checked.name`, `checked.args`, `checked.problem`, `checked.run()`.
- `callfix usage on` is for the person to run, not for you. It asks for their own yes.
- To write the schemas too: `schemas = schemas_for(tools, "openai")`, or `"responses"`, `"anthropic"`, `"gemini"`, `"ollama"`. Pass them as `tools=schemas`, for Gemini as `config={"tools": schemas}`. Schemas that the program already has can stay. MCP tools: `schemas_for(tools, "anthropic", found)`, where `found` is what `list_tools()` gave.
- Pass `response` itself, never `response.choices[0].message` or `response.content`. Only the whole answer says whether it was cut off.
- It doesn't call the model. Leave that code as it is.
