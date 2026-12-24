"""Run the tools your AI agent asks for, even when it asks a little wrong.

    from callfix import run_tool

    for call in message.tool_calls:
        messages.append(run_tool(call, [get_weather, send_email]))
"""

from ._call import Checked, Reply, fix, run_tool, run_tool_async
from ._text import find_calls

__version__ = "0.1.0"
__all__ = ["Checked", "Reply", "__version__", "find_calls", "fix", "run_tool", "run_tool_async"]
