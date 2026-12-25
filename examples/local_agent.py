"""A small agent that answers questions about the files in a folder. It runs on your own computer and costs nothing.

Install Ollama from https://ollama.com, and then:

    ollama pull qwen3:1.7b
    pip install callfix ollama
    python local_agent.py "Which port is in the config file?"
"""

import sys
from pathlib import Path

import ollama

from callfix import run_tools

MODEL = "qwen3:1.7b"
FOLDER = Path.cwd()


def list_files() -> dict[str, int]:
    """List the files in the folder, each with its size in bytes."""
    return {file.name: file.stat().st_size for file in sorted(FOLDER.iterdir()) if file.is_file()}


def read_file(name: str, lines: int = 40) -> str:
    """Read the first lines of a text file in the folder."""
    file = FOLDER / Path(name).name  # Only the name counts, so the model can't leave the folder.
    return "\n".join(file.read_text(encoding="utf-8").splitlines()[:lines])


tools = [list_files, read_file]
messages = [
    {
        "role": "system",
        "content": "You can see and read the files in the user's folder. First call list_files. If the answer is inside a file, call read_file. Then answer.",
    },
    {"role": "user", "content": " ".join(sys.argv[1:]) or "What is in this folder?"},
]

for _ in range(10):  # A limit, so that a confused model can't go on forever.
    pieces = []
    for piece in ollama.chat(model=MODEL, messages=messages, tools=tools, stream=True):
        print(piece.message.content or "", end="", flush=True)
        pieces.append(piece)
    new = run_tools(pieces, tools)
    if not new:
        break
    messages += new
    for result in new[1:]:
        print(f"  {result['tool_name']}: {' '.join(result['content'].split())[:120]}")
print()
