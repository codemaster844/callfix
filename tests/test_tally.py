"""What callfix counts, if a person turned that on. The shared part is tested in test_usage.py."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from callfix import _tally, _usage, find_calls, run_tool, run_tools


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    for name in ("CI", "DO_NOT_TRACK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(_tally, "_process", None)
    monkeypatch.setattr(_tally, "_new", None)
    return tmp_path / "config" / "callfix" / "usage"


@pytest.fixture
def person(monkeypatch):
    """Someone at a terminal who answers the question."""

    def answer(text):
        monkeypatch.setattr(_usage, "_someone_is_there", lambda: True)
        monkeypatch.setattr("builtins.input", lambda prompt: text)
        return _usage.command(["on"])

    return answer


def add(a: int, b: int) -> int:
    return a + b


def fail(why: str):
    raise ValueError(why)


def total(store):
    return dict(_usage._read(store / "counts")[1])


def claude(*calls, stop="tool_use"):
    content = [{"type": "tool_use", "id": str(n), "name": name, "input": args} for n, (name, args) in enumerate(calls)]
    return {"role": "assistant", "content": content, "stop_reason": stop}


def test_off_means_nothing_is_kept_or_stored(store):
    run_tools(claude(("add", {"a": 1, "b": 2})), [add])
    assert _tally._new is None
    _tally._write()
    assert not store.parent.exists()


def test_a_whole_program_holds_only_known_names_and_numbers(person, store, capsys):
    person("yes")
    calls = [("add", {"a": 1, "b": 2}), ("Add", {"a": "1", "b": 2}), ("private_name", {}), ("add", {"a": "private"}), ("fail", {"why": "private"})]
    run_tools(claude(*calls), [add, fail])
    run_tools(claude(("add", {"a": 1, "b": 2}), stop="max_tokens"), [add])
    run_tool({"id": "c", "type": "function", "function": {"name": "add", "arguments": '{"a": 1'}}, [add], [{"name": "add", "parameters": {}}])
    find_calls("a private answer", [add])
    _tally._write()
    _tally._write()  # a second time adds nothing
    calls = {"calls": 7, "repaired": 1, "cut_off": 2, "unknown_tool": 1, "sent_back": 1, "tool_failed": 1}
    expected = {"runs": 1, **calls, "whole_answer": 1, "in_text": 1, "schemas": 1, "anthropic": 1, "chat": 1}
    assert total(store) == expected
    capsys.readouterr()
    _usage.command([])
    shown = capsys.readouterr().out
    report = json.loads(shown[shown.index("{") : shown.rindex("}") + 1])
    assert set(report) == {"package", "version", "python", "system", "counts"} and report["counts"] == expected


def test_every_name_the_code_counts_is_explained():
    source = "".join((Path(_usage.__file__).parent / f"{name}.py").read_text("utf-8") for name in ("_answer", "_call", "_describe", "_make_schema", "_text"))
    counted = re.findall(r"_tally\.(?:add|mark)\((.*)\)", source)
    names = {n for line in counted for n in re.findall(r'"(\w+)"', line)} | set(re.findall(r'\}, "(\w+)"\)', source)) | {"runs"}
    assert names == set(_usage.COUNTS)


PROGRAM = """
import os, sys
from callfix import run_tools
def add(a: int, b: int): return a + b
def go(): run_tools({"role": "assistant", "stop_reason": "tool_use", "content": [{"type": "tool_use", "id": "1", "name": "add", "input": {"a": 1, "b": 2}}]}, [add])
go()
if "fork" in sys.argv and os.fork() == 0:
    if "use" in sys.argv: go()
    sys.exit()
if "fork" in sys.argv: os.wait()
"""


@pytest.mark.parametrize("args, programs", [([], 1), (["fork"], 1), (["fork", "use"], 2)])
def test_a_forked_program_counts_for_itself(person, store, args, programs):
    if args and not hasattr(os, "fork"):
        pytest.skip("needs fork")
    person("y")
    done = subprocess.run([sys.executable, "-c", PROGRAM, *args], capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode == 0 and not done.stderr and not done.stdout
    assert total(store) == dict.fromkeys(["runs", "calls", "whole_answer", "anthropic"], programs)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no such signal")
def test_a_program_that_is_killed_is_counted(person, store):
    person("y")
    done = subprocess.run([sys.executable, "-c", PROGRAM + "\nos.kill(os.getpid(), 9)"], capture_output=True, timeout=60, check=False)
    assert done.returncode == -9 and total(store) == {"runs": 1, "calls": 1, "whole_answer": 1, "anthropic": 1}


def test_many_calls_are_few_writes(person, store):
    person("y")
    for n in range(1, 1001):
        run_tool({"name": "add", "arguments": {"a": 1, "b": 2}}, [add])
        assert total(store)["calls"] > n / 2 - 1
    _tally._write()
    assert total(store) == {"runs": 1, "calls": 1000}
    assert len((store / "counts").read_text().splitlines()) < 15


def test_turned_off_while_a_program_runs(person, store):
    person("y")
    run_tools(claude(("add", {"a": 1, "b": 2})), [add])
    _usage.command(["off"])
    run_tools(claude(("fail", {"why": "x"})), [fail])
    _tally._write()
    assert not store.exists()


def test_a_broken_setting_changes_nothing(store, monkeypatch):
    store.mkdir(parents=True)
    (store / "agreed").write_bytes(b"\xff\xfe\xff")
    assert run_tools(claude(("add", {"a": 1, "b": 2})), [add])[1]["content"][0]["content"] == "3"
    assert _tally._new is None


def test_command(store, monkeypatch, capsys):
    from callfix.__main__ import main

    for args, code, text in ([], 0, "callfix usage on"), (["usage"], 0, "Usage counts are off"), (["--version"], 0, "0."), (["what"], 2, "callfix usage on"):
        monkeypatch.setattr(sys, "argv", ["callfix", *args])
        assert main() == code
        out = capsys.readouterr()
        assert text in (out.err if code else out.out)


def test_a_program_that_runs_for_days_writes_and_sends_once_a_day(person, store, monkeypatch):
    person("y")
    sent = []
    monkeypatch.setattr(_usage, "send_if_due", lambda: sent.append(1))
    call = claude(("add", {"a": 1, "b": 2}))
    for _ in range(4):
        run_tools(call, [add])
    assert total(store)["calls"] == 3 and len(sent) == 1  # The fourth isn't written yet. The report is the one at the start.
    monkeypatch.setattr(_usage, "_looked", _usage._looked - 90_000)
    run_tools(call, [add])
    assert total(store)["calls"] == 5 and len(sent) == 2
    run_tools(call, [add])
    assert len(sent) == 2
