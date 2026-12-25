"""Run the tools your AI agent asks for, even when it asks a little wrong.

from callfix import run_tools

while new := run_tools(response, [get_weather, send_email]):
    messages += new
    response = client.chat.completions.create(model=model, messages=messages, tools=schemas)
"""

from ._answer import run_tools, run_tools_async
from ._call import Checked, Reply, fix, run_tool, run_tool_async
from ._describe import describe
from ._text import find_calls

__version__ = "0.1.0"
__all__ = ["Checked", "Reply", "__version__", "describe", "find_calls", "fix", "run_tool", "run_tool_async", "run_tools", "run_tools_async"]
