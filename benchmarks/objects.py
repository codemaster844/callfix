"""Can a small model fill in an object, such as an address, when it calls a tool?

Ollama's Python package leaves out what is in an object when it describes a tool. schemas_for says it in words.

    ollama pull qwen3:1.7b
    pip install callfix ollama
    python objects.py
"""

import sys
from typing import NotRequired, TypedDict

import ollama

from callfix import fix, schemas_for


class Address(TypedDict):
    street: str
    zip_code: str
    city: NotRequired[str]


class Item(TypedDict):
    sku: str
    quantity: int


def ship(to: Address, item: Item) -> str:
    """Ship an item to an address."""


def book(guest: Address, nights: int) -> str:
    """Book a hotel room for a guest at this home address."""


def move(start: Item, reason: str) -> str:
    """Move an item in the warehouse."""


TOOLS = [ship, book, move]
TASKS = {
    "ship": "Ship 3 pieces of item A-77 to 5 Oak Street, 90210 Beverly Hills.",
    "book": "Book a room for 2 nights. The guest lives at 12 Main Road, 10115 Berlin.",
    "move": "Move 9 pieces of item Z-1, because the shelf is broken.",
}
TRIES = 6
MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen3:1.7b"

for way, described in {"The functions as they are": TOOLS, "schemas_for": schemas_for(TOOLS, "ollama")}.items():
    good = 0
    for wanted, task in TASKS.items():
        for seed in range(TRIES):
            options = {"seed": seed, "temperature": 0.7, "num_ctx": 8192}
            response = ollama.chat(MODEL, [{"role": "user", "content": task}], tools=described, think=False, options=options)
            calls = [fix(call, TOOLS) for call in response.message.tool_calls or []]
            good += bool(calls) and calls[0].ok and calls[0].name == wanted
    print(f"{way}: {good} of {TRIES * len(TASKS)} calls could be run")
