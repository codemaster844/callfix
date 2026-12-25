"""How often does a small local model get a task right, with and without callfix?

You need Ollama and one of its models:

    ollama pull qwen3:1.7b
    pip install callfix ollama
    python small_models.py qwen3:1.7b 8

It runs every task 8 times in each of three ways, and checks what the tools were really asked to do.
"""

import logging
import sys
from collections.abc import Callable, Iterator
from datetime import date
from typing import Any, Literal, TypedDict

import ollama
import pydantic

from callfix import describe, run_tools

SYSTEM = "You are a helpful assistant. Use the tools to do what the user asks. When everything is done, answer in one short sentence. Today is 2026-12-25."
done: list[tuple[str, dict[str, Any]]] = []  # Every tool that ran, with its arguments.


class Item(TypedDict):
    product: str
    quantity: int


def get_weather(city: str, days: int = 3, unit: Literal["celsius", "fahrenheit"] = "celsius") -> str:
    """Get the weather forecast for a city.
    days: how many days to look ahead"""
    done.append(("get_weather", {"city": city, "days": days, "unit": unit}))
    return f"{city}: sunny, 21 degrees {unit}, for {days} days"


def add_event(title: str, day: date, minutes: int, guests: list[str] | None = None) -> str:
    """Put an event in the calendar. day is a date such as 2026-12-31."""
    done.append(("add_event", {"title": title, "day": str(day), "minutes": minutes, "guests": guests or []}))
    return f"Added {title} on {day}"


def convert_money(amount: float, from_currency: str, to_currency: str) -> str:
    """Convert an amount of money. Currencies are three-letter codes, such as EUR."""
    done.append(("convert_money", {"amount": amount, "from": from_currency, "to": to_currency}))
    return f"{amount} {from_currency} is {round(amount * 1.1, 2)} {to_currency}"


def search_files(folder: str, pattern: str, max_results: int = 10, include_hidden: bool = False) -> list[str]:
    """Find files by name in a folder. pattern is a pattern such as *.txt."""
    done.append(("search_files", {"folder": folder, "max_results": max_results, "include_hidden": include_hidden}))
    return ["report.txt", "notes.txt"][:max_results]


def set_light(room: Literal["kitchen", "bedroom", "living_room"], brightness: int, on: bool = True) -> str:
    """Change a light. brightness is a number from 0 to 100."""
    if not 0 <= brightness <= 100:
        raise ValueError("brightness must be between 0 and 100")
    done.append(("set_light", {"room": room, "brightness": brightness, "on": on}))
    return f"The {room} light is at {brightness}"


def place_order(items: list[Item], street: str, express: bool = False) -> str:
    """Order products and have them delivered."""
    done.append(("place_order", {"items": {i["product"].lower(): i["quantity"] for i in items}, "street": street, "express": express}))
    return f"Ordered {len(items)} products"


def write_file(path: str, content: str) -> str:
    """Write a text file."""
    done.append(("write_file", {"path": path, "content": content}))
    return f"Wrote {len(content)} characters to {path}"


TOOLS = [get_weather, add_event, convert_money, search_files, set_light, place_order, write_file]


def did(tool: str, **wanted: Any) -> bool:
    """Whether the tool ran with these arguments. A function as the wanted value is a check."""

    def fits(value: Any, want: Any) -> bool:
        if callable(want):
            return bool(want(value))
        return value.lower() == want.lower() if isinstance(value, str) and isinstance(want, str) else bool(value == want)

    return any(name == tool and all(fits(args[k], want) for k, want in wanted.items()) for name, args in done)


def has(word: str) -> Callable[[str], bool]:
    return lambda text: word in text.lower()


def names(*wanted: str) -> Callable[[list[str]], bool]:
    return lambda given: {g.lower() for g in given} == set(wanted)


def is_quote(text: str) -> bool:
    return text.strip().rstrip(".") == 'She said "it\'s fine" and left'


TASKS: list[tuple[str, Callable[[], bool]]] = [
    (
        "What will the weather be like in Paris for the next 5 days, in fahrenheit?",
        lambda: did("get_weather", city=has("paris"), days=5, unit="fahrenheit"),
    ),
    (
        "Check the weather in Oslo and in Rome.",
        lambda: did("get_weather", city=has("oslo")) and did("get_weather", city=has("rome")),
    ),
    (
        "Put 'Dentist' in my calendar on 14 January 2027 for 45 minutes.",
        lambda: did("add_event", title=has("dentist"), day="2027-01-14", minutes=45),
    ),
    (
        "Add a one hour planning meeting on 3 March 2027 with Anna and Ben to my calendar.",
        lambda: did("add_event", day="2027-03-03", minutes=60, guests=names("anna", "ben")),
    ),
    (
        "How much is 250.50 euros in US dollars?",
        lambda: did("convert_money", amount=250.5, **{"from": "EUR", "to": "USD"}),
    ),
    (
        "Find at most 3 text files in /home/sam/docs, hidden ones too.",
        lambda: did("search_files", folder=has("/home/sam/docs"), max_results=3, include_hidden=True),
    ),
    (
        "Dim the living room light to 20 percent.",
        lambda: did("set_light", room="living_room", brightness=20),
    ),
    (
        "Turn off the light in the kitchen.",
        lambda: did("set_light", room="kitchen", on=False) or did("set_light", room="kitchen", brightness=0),
    ),
    (
        "Order 2 lamps and 6 bulbs to 12 Hill Street, express delivery please.",
        lambda: did("place_order", items=lambda i: sorted(i.values()) == [2, 6], street=has("12 hill"), express=True),
    ),
    (
        "Create a file hello.py that prints the numbers 1 to 3, one on each line.",
        lambda: did("write_file", path=has("hello.py"), content=has("print")),
    ),
    (
        'Write a file quote.txt with exactly this text: She said "it\'s fine" and left.',
        lambda: did("write_file", path=has("quote.txt"), content=is_quote),
    ),
    (
        "What is the weather in Lima, and what is 100 dollars in yen?",
        lambda: did("get_weather", city=has("lima")) and did("convert_money", amount=100, **{"from": "USD", "to": "JPY"}),
    ),
]


def schema(tool: Callable[..., Any]) -> dict[str, Any]:
    parameters = pydantic.TypeAdapter(pydantic.validate_call(tool)).json_schema()
    return {"type": "function", "function": {"name": tool.__name__, "description": tool.__doc__, "parameters": parameters}}


def plain_loop(response: ollama.ChatResponse) -> list[Any]:
    """What many programs do."""
    by_name = {tool.__name__: tool for tool in TOOLS}
    results = [
        {"role": "tool", "tool_name": call.function.name, "content": str(by_name[call.function.name](**call.function.arguments))}
        for call in response.message.tool_calls or []
    ]
    return [response.message, *results] if results else []


def attempt(client: ollama.Client, model: str, way: str, task: str, seed: int) -> None:
    system = f"{SYSTEM}\n\n{describe(TOOLS)}" if way == "describe" else SYSTEM
    messages: list[Any] = [{"role": "system", "content": system}, {"role": "user", "content": task}]
    for _ in range(7):
        response = client.chat(
            model=model,
            messages=messages,
            tools=None if way == "describe" else [schema(tool) for tool in TOOLS],
            think=False,
            options={"seed": seed, "num_ctx": 8192, "num_predict": 1500},
        )
        new = plain_loop(response) if way == "plain loop" else run_tools(response, TOOLS, in_text=way == "describe")
        if not new:
            return
        messages += new


def results(client: ollama.Client, model: str, way: str, times: int) -> Iterator[bool]:
    for seed in range(1, times + 1):
        for task, is_right in TASKS:
            done.clear()
            try:
                attempt(client, model, way, task, seed)
                yield is_right()
            except (TypeError, ValueError, KeyError, AttributeError, ollama.ResponseError):  # The program would have stopped here.
                yield False


def main() -> None:
    logging.disable()
    model, times = sys.argv[1], int(sys.argv[2])
    client = ollama.Client()  # It reads the OLLAMA_HOST setting.
    for way in ("plain loop", "run_tools", "describe"):
        found = list(results(client, model, way, times))
        print(f"{model}, {way}: {sum(found)} of {len(found)} right", flush=True)


if __name__ == "__main__":
    main()
