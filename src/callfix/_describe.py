"""Describe tools in words, for a model that isn't given them in another way."""

from __future__ import annotations

import inspect

from . import _tally
from ._call import Schemas, Tools, _by_name, _fields, usage
from ._schema import fields_by_tool, texts_by_tool

_HOW = """\
# Tools

You can call these functions:

{tools}

To call a function, write its name and its arguments as JSON between <tool_call> and </tool_call>:
<tool_call>
{{"name": <name>, "arguments": {{<arguments>}}}}
</tool_call>
Then stop. You will be given the result before you go on."""


def describe(tools: Tools, schemas: Schemas = None) -> str:
    """Return a text for the system message that tells a model about your tools and how to call them.

    Use it instead of your provider's own tools setting, together with run_tools(..., in_text=True). callfix then
    sees each call as the model wrote it. It also gives tools to a model that has no such setting.

    tools: your functions, as a list or as a dict of name to function.
    schemas: descriptions of the tools, if your functions have no type hints and docstrings.
    """
    _tally.mark("describe")
    tools, schemas = _by_name(tools), list(schemas or ())
    fields, texts = fields_by_tool(schemas), texts_by_tool(schemas)
    parts = []
    for name, function in tools.items():
        text = texts.get(name) or inspect.getdoc(function) or ""
        lines = [usage(name, *_fields(function, fields.get(name))), *filter(str.strip, text.splitlines())]
        parts.append("\n    ".join(lines))
    return _HOW.format(tools="\n\n".join(parts))
