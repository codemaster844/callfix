"""Usage counts: nothing without a yes, nothing private, nothing twice. Reports only ever go to a stand-in on this machine."""

import json
import os
import re
import subprocess
import sys
import threading
from datetime import date, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from callfix import _tally, _usage, find_calls, run_tool, run_tools


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    for name in ("CI", "DO_NOT_TRACK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(_tally, "_process", None)
    monkeypatch.setattr(_tally, "_counts", None)
    return tmp_path / "config" / "callfix" / "usage"


@pytest.fixture
def person(monkeypatch):
    """Someone at a terminal who answers the question."""

    def answer(text):
        monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
        monkeypatch.setattr("builtins.input", lambda prompt: text)
        return _usage.command(["on"])

    return answer


@pytest.fixture
def address(monkeypatch):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            server.requests.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.requests = []
    server.url = f"http://127.0.0.1:{server.server_port}/reports"
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    monkeypatch.setattr(_usage, "ADDRESS", server.url)
    yield server
    server.shutdown()
    server.server_close()


def add(a: int, b: int) -> int:
    return a + b


def fail(why: str):
    raise ValueError(why)


def claude(*calls, stop="tool_use"):
    content = [{"type": "tool_use", "id": str(n), "name": name, "input": args} for n, (name, args) in enumerate(calls)]
    return {"role": "assistant", "content": content, "stop_reason": stop}


def make_old(store, days=8):
    day = (date.today() - timedelta(days=days)).isoformat()
    (store / "counts").write_text("".join(json.dumps(json.loads(x) | {"day": day}) + "\n" for x in (store / "counts").read_text().splitlines()))


# What callfix counts


def test_no_address_exists_yet():
    assert _usage.ADDRESS == ""


def test_off_means_nothing_is_kept_or_stored(store):
    run_tools(claude(("add", {"a": 1, "b": 2})), [add])
    assert _tally._counts is None
    _tally._finish()
    _usage.count({"runs": 1})
    assert not store.parent.exists()


def test_a_whole_program_holds_only_known_names_and_numbers(person, store, capsys):
    person("yes")
    calls = [("add", {"a": 1, "b": 2}), ("Add", {"a": "1", "b": 2}), ("private_name", {}), ("add", {"a": "private"}), ("fail", {"why": "private"})]
    run_tools(claude(*calls), [add, fail])
    run_tools(claude(("add", {"a": 1, "b": 2}), stop="max_tokens"), [add])
    run_tool({"id": "c", "type": "function", "function": {"name": "add", "arguments": '{"a": 1'}}, [add], [{"name": "add", "parameters": {}}])
    find_calls("a private answer", [add])
    _tally._finish()
    _tally._finish()  # a second time adds nothing
    calls = {"calls": 7, "repaired": 1, "cut_off": 2, "unknown_tool": 1, "sent_back": 1, "tool_failed": 1}
    expected = {"runs": 1, **calls, "whole_answer": 1, "in_text": 1, "schemas": 1, "anthropic": 1, "chat": 1}
    assert json.loads((store / "counts").read_text()) == {"day": date.today().isoformat(), "counts": expected}
    capsys.readouterr()
    _usage.command([])
    shown = capsys.readouterr().out
    report = json.loads(shown[shown.index("{") : shown.rindex("}") + 1])
    assert set(report) == {"package", "version", "python", "system", "counts"} and report["counts"] == expected


def test_every_name_the_code_counts_is_explained():
    source = "".join((Path(_usage.__file__).parent / f"{name}.py").read_text("utf-8") for name in ("_answer", "_call", "_text"))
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


@pytest.mark.parametrize("args, lines", [([], 1), (["fork"], 1), (["fork", "use"], 2)])
def test_a_real_program_writes_one_line_when_it_ends(person, store, args, lines):
    if args and not hasattr(os, "fork"):
        pytest.skip("needs fork")
    person("y")
    done = subprocess.run([sys.executable, "-c", PROGRAM, *args], capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode == 0 and not done.stderr and not done.stdout
    written = [json.loads(line)["counts"] for line in (store / "counts").read_text().splitlines()]
    assert written == [{"runs": 1, "calls": 1, "whole_answer": 1, "anthropic": 1}] * lines


def test_a_broken_setting_changes_nothing(store, monkeypatch):
    store.mkdir(parents=True)
    (store / "agreed").write_bytes(b"\xff\xfe\xff")
    assert run_tools(claude(("add", {"a": 1, "b": 2})), [add])[1]["content"][0]["content"] == "3"
    assert _tally._counts is None


def test_command(store, monkeypatch, capsys):
    from callfix.__main__ import main

    for args, code, text in ([], 0, "callfix usage on"), (["usage"], 0, "Usage counts are off"), (["--version"], 0, "0."), (["what"], 2, "callfix usage on"):
        monkeypatch.setattr(sys, "argv", ["callfix", *args])
        assert main() == code
        out = capsys.readouterr()
        assert text in (out.err if code else out.out)


# The shared part


@pytest.mark.parametrize("answer", ["", "n", "no", "maybe"])
def test_only_a_clear_yes_turns_it_on(person, store, answer):
    person(answer)
    assert not store.exists()


def test_a_script_or_coding_agent_cannot_say_yes(store, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    assert _usage.command(["on"]) == 1
    assert "needs your own yes" in capsys.readouterr().out and not store.exists()


@pytest.mark.parametrize("name", ["DO_NOT_TRACK", "CI"])
def test_environment_keeps_it_off(person, store, monkeypatch, name):
    person("y")
    monkeypatch.setenv(name, "1")
    _usage.count({"runs": 1})
    assert not (store / "counts").exists()
    _usage.command(["off"])
    assert person("y") == 1 and not store.exists()


def test_unknown_names_and_text_are_dropped(person, store):
    person("y")
    _usage.count({"runs": 1, "prompt": "secret"})
    _usage.count({"runs": "a secret"})
    assert "secret" not in (store / "counts").read_text()


def test_off_deletes_everything(person, store):
    person("y")
    _usage.count({"runs": 1})
    assert (store / "counts").exists()
    _usage.command(["off"])
    assert not store.exists()
    _usage.count({"runs": 1})  # a program that was still running
    assert not store.exists()


def test_a_report_goes_out_once_a_week(person, store, address):
    person("y")
    _usage.count({"runs": 1, "calls": 2})
    _usage.count({"runs": 1})
    _usage._send()
    assert not address.requests  # less than a week
    make_old(store)
    threads = [threading.Thread(target=_usage._send) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert [r["counts"] for r in address.requests] == [{"runs": 2, "calls": 2}]
    _usage.count({"runs": 1})
    _usage._send()
    assert len(address.requests) == 1


def test_a_yes_covers_one_address(person, store, address, monkeypatch, capsys):
    monkeypatch.setattr(_usage, "ADDRESS", "")
    person("y")
    _usage.count({"runs": 1})
    make_old(store)
    monkeypatch.setattr(_usage, "ADDRESS", address.url)  # a later version
    _usage.send_if_due()
    _usage._send()
    assert not address.requests
    _usage.command([])
    assert "nothing is sent until you run `callfix usage on` again" in capsys.readouterr().out


# The paths that broke a rule in the model of this flow


def test_turned_off_between_taking_and_posting(person, store, address, monkeypatch):
    person("y")
    _usage.count({"runs": 1})
    make_old(store)
    read = _usage._read

    def read_then_off(path):
        out = read(path)
        if path.name == "sending":
            _usage.command(["off"])
            path.parent.mkdir(parents=True)
            path.touch()
        return out

    monkeypatch.setattr(_usage, "_read", read_then_off)
    _usage._send()
    assert not address.requests


def test_a_run_that_ends_while_a_report_is_sent_is_not_counted_twice(person, store, address, monkeypatch):
    person("y")
    _usage.count({"runs": 1})
    make_old(store)
    monkeypatch.setattr(_usage, "report", lambda totals: _usage.count({"calls": 1}) or dict(totals))  # another program ends right now
    _usage._send()
    make_old(store)
    monkeypatch.setattr(_usage, "report", dict)
    _usage._send()
    assert address.requests == [{"runs": 1}, {"calls": 1}]


def test_a_dead_address_changes_nothing(person, store, monkeypatch):
    monkeypatch.setattr(_usage, "ADDRESS", "http://127.0.0.1:9/reports")
    person("y")
    _usage.count({"runs": 1})
    make_old(store)
    _usage._send()
    assert not (store / "counts").exists()
    _usage.count({"runs": 1})
    (store / "counts").write_text("{broken\n[]\n")
    _usage._send()


def test_the_file_stops_growing(person, store, monkeypatch):
    person("y")
    monkeypatch.setattr(_usage, "_MAX_BYTES", 100)
    for _ in range(20):
        _usage.count({"runs": 1})
    assert (store / "counts").stat().st_size < 200
