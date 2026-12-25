"""Usage counts: nothing without a yes, nothing private, nothing twice. Reports only ever go to a stand-in on this machine."""

import contextlib
import json
import os
import socket
import subprocess
import sys
import threading
import time
from datetime import date, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from callfix import _usage

FIRST, SECOND = list(_usage.COUNTS)[:2]


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    """Never the real usage counts of the person who runs the tests."""
    for name in ("CI", "DO_NOT_TRACK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    return tmp_path / _usage.PACKAGE / "usage"


@pytest.fixture
def reports(monkeypatch):
    """A stand-in for the place reports go to. Holds what arrived."""
    got = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            got.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
            self.send_response(204)
            self.end_headers()

        def log_message(self, *a):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    monkeypatch.setattr(_usage, "ADDRESS", f"http://127.0.0.1:{server.server_port}/reports")
    yield got
    server.shutdown()
    server.server_close()


@pytest.fixture
def person(monkeypatch):
    """Someone at a terminal who answers the question."""

    def answer(text):
        monkeypatch.setattr(_usage, "_someone_is_there", lambda: True)
        monkeypatch.setattr("builtins.input", lambda prompt: text)
        return _usage.command(["on"])

    return answer


def make_old(store, days=8):
    day = (date.today() - timedelta(days=days)).isoformat()
    lines = [json.dumps(json.loads(x) | {"day": day}) for x in (store / "counts").read_text().splitlines()]
    (store / "counts").write_text("\n".join(lines) + "\n")


def test_no_address_exists_yet():
    assert _usage.ADDRESS == ""


def test_off_means_nothing_is_stored(store):
    _usage.count({FIRST: 1})
    assert not store.parent.exists()


@pytest.mark.parametrize("answer", ["", "n", "no", "maybe"])
def test_only_a_clear_yes_turns_it_on(person, store, answer):
    person(answer)
    assert not store.exists()


def test_a_script_or_coding_agent_cannot_say_yes(store, monkeypatch, capsys):
    monkeypatch.setattr(_usage, "_someone_is_there", lambda: False)
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    assert _usage.command(["on"]) == 1
    assert "needs your own yes" in capsys.readouterr().out and not store.exists()


@pytest.mark.parametrize("name", ["DO_NOT_TRACK", "CI"])
def test_environment_keeps_it_off(person, store, monkeypatch, name):
    person("y")
    monkeypatch.setenv(name, "1")
    _usage.count({FIRST: 1})
    assert not (store / "counts").exists()
    _usage.command(["off"])
    assert person("y") == 1 and not store.exists()


def test_the_command_shows_the_exact_report(person, capsys):
    person("yes")
    _usage.count({FIRST: 1, SECOND: 2})
    capsys.readouterr()
    _usage.command([])
    shown = capsys.readouterr().out
    report = json.loads(shown[shown.index("{") : shown.rindex("}") + 1])
    assert set(report) == {"package", "version", "python", "system", "counts"} and report["counts"] == {FIRST: 1, SECOND: 2}


def test_unknown_names_and_text_are_dropped(person, store):
    person("y")
    _usage.count({FIRST: 1, "prompt": "secret"})
    _usage.count({FIRST: "a secret"})
    assert "secret" not in (store / "counts").read_text()


def test_off_deletes_everything(person, store):
    person("y")
    _usage.count({FIRST: 1})
    assert (store / "counts").exists()
    _usage.command(["off"])
    assert not store.exists()
    _usage.count({FIRST: 1})  # a program that was still running
    assert not store.exists()


def test_a_report_goes_out_once_a_week(person, store, reports):
    person("y")
    _usage.count({FIRST: 1, SECOND: 2})
    _usage.count({FIRST: 1})
    _usage._send()
    assert not reports  # less than a week
    make_old(store)
    threads = [threading.Thread(target=_usage._send) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert [r["counts"] for r in reports] == [{FIRST: 2, SECOND: 2}]
    _usage.count({FIRST: 1})
    _usage._send()
    assert len(reports) == 1


def test_a_yes_covers_one_address(person, store, reports, monkeypatch, capsys):
    later = _usage.ADDRESS
    monkeypatch.setattr(_usage, "ADDRESS", "")
    person("y")
    _usage.count({FIRST: 1})
    make_old(store)
    monkeypatch.setattr(_usage, "ADDRESS", later)
    _usage.send_if_due()
    _usage._send()
    assert not reports
    _usage.command([])
    assert "nothing is sent until you run" in capsys.readouterr().out


# The paths that broke a rule in the model of this flow


def test_turned_off_between_taking_and_posting(person, store, reports, monkeypatch):
    person("y")
    _usage.count({FIRST: 1})
    make_old(store)
    read = _usage._read

    def read_then_off(path):
        out = read(path)
        if path.name.startswith("sending"):
            _usage.command(["off"])
            path.parent.mkdir(parents=True)
            path.touch()
        return out

    monkeypatch.setattr(_usage, "_read", read_then_off)
    _usage._send()
    assert not reports


def test_a_run_that_ends_while_a_report_is_sent_is_not_counted_twice(person, store, reports, monkeypatch):
    person("y")
    _usage.count({FIRST: 1})
    make_old(store)
    monkeypatch.setattr(_usage, "report", lambda totals: _usage.count({SECOND: 1}) or dict(totals))  # another program ends right now
    _usage._send()
    make_old(store)
    monkeypatch.setattr(_usage, "report", dict)
    _usage._send()
    assert reports == [{FIRST: 1}, {SECOND: 1}]


def test_the_file_stops_growing(person, store, monkeypatch):
    person("y")
    monkeypatch.setattr(_usage, "_MAX_BYTES", 100)
    for _ in range(20):
        _usage.count({FIRST: 1})
    assert (store / "counts").stat().st_size < 200


# Damaged files and folders


@pytest.mark.parametrize("damage", [b"\xff\xfe\x00broken", b"{broken\n[]\n4\n\xff\xfe\n", b'{"day": "2020-01-01", "counts": {"NAME": Infinity}}\n{"day": 5}\n'])
@pytest.mark.parametrize("name", ["agreed", "counts"])
def test_damaged_files_never_raise(person, store, reports, monkeypatch, capsys, name, damage):
    person("y")
    _usage.count({FIRST: 1})
    (store / name).write_bytes(damage.replace(b"NAME", FIRST.encode()))
    _usage.count({FIRST: 1})
    _usage.send_if_due()
    _usage._send()
    assert _usage.command([]) == 0
    assert ("counts are off" in capsys.readouterr().out.lower()) is (name == "agreed" and b"\xff" in damage)
    assert _usage.command(["off"]) == 0 and not store.exists()


def test_a_damaged_line_does_not_lose_the_others(person, store):
    person("y")
    _usage.count({FIRST: 1})
    with (store / "counts").open("ab") as f:
        f.write(b"\xff\xfe\n")
    _usage.count({FIRST: 1})
    assert _usage._read(store / "counts") == (date.today(), {FIRST: 2})


def test_no_home_folder_never_raises(monkeypatch):
    def no_home():
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.delenv("XDG_CONFIG_HOME")
    monkeypatch.setattr(_usage.Path, "home", no_home)
    monkeypatch.setattr(_usage, "ADDRESS", "http://127.0.0.1:9/reports")
    _usage.count({FIRST: 1})
    _usage.send_if_due()


def test_off_says_so_when_it_cannot_delete(person, store, monkeypatch, capsys):
    person("y")

    def busy(self, missing_ok=False):
        raise PermissionError("in use")

    monkeypatch.setattr(_usage.Path, "unlink", busy)
    assert _usage.command(["off"]) == 1
    out = capsys.readouterr().out
    assert "Couldn't delete" in out and str(store) in out and "are deleted" not in out


# Short programs


def program(code, *flags):
    """Runs a short program that has this module as `u`, and returns how long it took."""
    setup = "import importlib.util as i, sys; s = i.spec_from_file_location('u', sys.argv[1]); u = i.module_from_spec(s); s.loader.exec_module(u)\n"
    start = time.monotonic()
    p = subprocess.run([sys.executable, *flags, "-c", setup + code, _usage.__file__, _usage.ADDRESS], check=False, capture_output=True, text=True, timeout=180)
    assert p.returncode == 0, p.stderr
    return time.monotonic() - start


def test_importing_it_loads_nothing_slow():
    program("slow = {'urllib.request', 'platform', 'importlib.metadata'} & set(sys.modules)\nassert not slow, slow", "-I", "-S")


def test_a_short_program_still_sends_its_report(person, store, reports):
    person("y")
    _usage.count({FIRST: 1})
    make_old(store)
    program("u.ADDRESS = sys.argv[2]; u.send_if_due()")
    assert len(reports) == 1


def test_a_silent_address_holds_a_program_up_for_two_seconds_at_most(person, store, monkeypatch):
    with socket.create_server(("127.0.0.1", 0)) as silent:  # takes the connection and never answers
        monkeypatch.setattr(_usage, "ADDRESS", f"http://127.0.0.1:{silent.getsockname()[1]}/reports")
        person("y")
        for _ in range(3):  # a busy computer can slow one of the two programs down
            quick = program("u.ADDRESS = sys.argv[2]; u.send_if_due()")  # nothing is due
            _usage.count({FIRST: 1})
            make_old(store)
            slow = program("u.ADDRESS = sys.argv[2]; u.send_if_due()")
            (store / "counts").unlink(missing_ok=True)
            if slow > 1.5 and slow - quick < 3.5:
                break
    assert slow > 1.5 and slow - quick < 3.5


def test_offline_keeps_the_counts_for_later(person, store, reports, monkeypatch):
    person("y")
    _usage.count({FIRST: 1})
    make_old(store)
    works = _usage.ADDRESS
    for nowhere in ("http://127.0.0.1:9/reports", "http://no-such-host.invalid/reports"):
        monkeypatch.setattr(_usage, "ADDRESS", nowhere)
        (store / "agreed").write_text(nowhere)
        _usage._send()
        _usage.count({FIRST: 1})  # a newer line, before or after the old one
    monkeypatch.setattr(_usage, "ADDRESS", works)
    (store / "agreed").write_text(works)
    _usage._send()  # still due: the oldest line is over a week old
    assert [r["counts"] for r in reports] == [{FIRST: 3}]


@pytest.mark.parametrize("what", ["silent", "error"])
def test_a_report_that_may_have_arrived_is_never_sent_again(person, store, monkeypatch, what):
    import urllib.error
    import urllib.request

    def fail(*a, **kw):
        raise TimeoutError if what == "silent" else urllib.error.HTTPError("http://x", 500, "broken", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", fail)
    monkeypatch.setattr(_usage, "ADDRESS", "http://127.0.0.1:9/reports")
    person("y")
    _usage.count({FIRST: 1})
    make_old(store)
    _usage._send()
    assert not (store / "counts").exists()


def test_turned_off_while_offline_stays_off(person, store, monkeypatch):
    import urllib.error
    import urllib.request

    def off_then_fail(*a, **kw):
        _usage.command(["off"])
        raise urllib.error.URLError(ConnectionRefusedError())

    monkeypatch.setattr(urllib.request, "urlopen", off_then_fail)
    monkeypatch.setattr(_usage, "ADDRESS", "http://127.0.0.1:9/reports")
    person("y")
    _usage.count({FIRST: 1})
    make_old(store)
    _usage._send()
    assert not store.exists()


def test_nobody_at_the_terminal_is_not_a_yes(store, monkeypatch, capsys):
    def nobody(prompt):
        raise EOFError

    monkeypatch.setattr(_usage, "_someone_is_there", lambda: True)
    monkeypatch.setattr("builtins.input", nobody)
    assert _usage.command(["on"]) == 1
    assert "Nobody answered" in capsys.readouterr().out and not store.exists()


def test_an_empty_stdin_is_not_a_yes(store):
    code = f"import sys; from {_usage.__name__.rpartition('.')[0]} import _usage; sys.exit(_usage.command(['on']))"
    p = subprocess.run([sys.executable, "-c", code], check=False, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=180)
    assert p.returncode == 1 and not store.exists(), p.stderr


@pytest.mark.parametrize("output", [subprocess.PIPE, subprocess.DEVNULL])
def test_a_question_nobody_can_see_is_not_asked(store, output):
    """A coding agent can start the command with a real keyboard behind it and the output captured. It must not wait for ever."""
    code = f"import sys; from {_usage.__name__.rpartition('.')[0]} import _usage; sys.exit(_usage.command(['on']))"
    if sys.platform == "win32":
        options, ends = {"creationflags": subprocess.CREATE_NO_WINDOW}, []  # its own hidden console, with a keyboard nobody has
        code = "import sys; sys.stdin = open('CONIN$'); " + code
    else:
        ends = list(os.openpty())
        options = {"stdin": ends[1]}
    try:
        p = subprocess.run([sys.executable, "-c", code], check=False, stdout=output, stderr=subprocess.PIPE, timeout=60, **options)
    finally:
        for end in ends:
            os.close(end)
    assert p.returncode == 1 and not store.exists(), p.stderr


def together(names):
    """Count each name in a thread of its own, all at the same time."""
    ready = threading.Barrier(len(names))
    threads = [threading.Thread(target=lambda name=name: (ready.wait(), _usage.count({name: 1}))) for name in names]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


def test_threads_do_not_damage_lines(person, store):
    person("y")
    for _ in range(25):
        together([FIRST, SECOND] * 4)
    lines = [json.loads(line) for line in (store / "counts").read_text().splitlines()]
    assert len(lines) == 200
    assert _usage._read(store / "counts")[1] == {FIRST: 100, SECOND: 100}


def test_the_lock_is_only_used_where_it_is_needed():
    assert isinstance(_usage._adding, contextlib.nullcontext) is (sys.platform != "win32")


def test_with_the_lock_one_thread_adds_at_a_time(person, store, monkeypatch):
    person("y")
    inside, most = [], []

    @contextlib.contextmanager
    def slow_open(*args, **kwargs):
        inside.append(1)
        most.append(len(inside))
        time.sleep(0.02)
        with open(*args, **kwargs) as f:
            yield f
        inside.pop()

    monkeypatch.setattr(_usage, "_adding", threading.Lock())
    monkeypatch.setattr(_usage, "open", slow_open, raising=False)
    together([FIRST, SECOND] * 4)
    assert most == [1] * 8


def test_senders_at_the_same_moment_send_one_report(person, store, reports):
    person("y")
    for sent in range(1, 26):
        _usage.count({FIRST: 1})
        make_old(store)
        ready = threading.Barrier(6)
        threads = [threading.Thread(target=lambda ready=ready: (ready.wait(), _usage._send())) for _ in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert len(reports) == sent
        assert reports[-1]["counts"] == {FIRST: 1}
    assert not list(store.glob("sending*"))


def test_two_that_both_took_the_file_send_one_report(person, store, reports, monkeypatch):
    """What Windows can do: the second rename also works, and moves the file the first one just took."""
    person("y")
    _usage.count({FIRST: 1})
    make_old(store)
    read, others = _usage._read, []

    def slow_read(path):
        found = read(path)
        if path.name.startswith("sending") and not others:
            others.append(path.with_name("sending-other"))
            path.rename(others[0])  # the other program has it now
        return found

    monkeypatch.setattr(_usage, "_read", slow_read)
    _usage._send()
    assert others and reports == []
    others[0].rename(store / "counts")  # and that one goes on
    _usage._send()
    assert [r["counts"] for r in reports] == [{FIRST: 1}]


def test_what_a_crashed_program_left_is_dropped_and_never_sent(person, store, reports):
    person("y")
    _usage.count({SECOND: 1})
    make_old(store)
    line = (store / "counts").read_bytes()
    for name in ("sending", "sending-0123456789abcdef", "sending-fedcba9876543210"):
        (store / name).write_bytes(line * 5)
        os.utime(store / name, (time.time() - 100_000,) * 2)
    _usage._send()
    assert [r["counts"] for r in reports] == [{SECOND: 1}]
    assert [p.name for p in store.iterdir()] == ["agreed"]


def test_an_old_file_that_cannot_be_deleted_costs_no_report(person, store, reports, monkeypatch):
    person("y")
    unlink = _usage.Path.unlink

    def refused(self, missing_ok=False):
        if self.name == "sending-old":
            raise PermissionError("another program has it open")
        unlink(self, missing_ok)

    monkeypatch.setattr(_usage.Path, "unlink", refused)
    (store / "sending-old").write_text("{}")
    os.utime(store / "sending-old", (time.time() - 100_000,) * 2)
    for sent in (1, 2):
        _usage.count({FIRST: 1})
        make_old(store)
        _usage._send()
        assert len(reports) == sent


def test_daily_says_yes_once_a_day(monkeypatch):
    monkeypatch.setattr(_usage, "_looked", time.monotonic())
    assert not _usage.daily()
    monkeypatch.setattr(_usage, "_looked", time.monotonic() - 90_000)
    assert _usage.daily() and not _usage.daily()


def test_the_file_of_a_busy_program_is_left_alone(person, store, reports, monkeypatch):
    person("y")
    _usage.count({FIRST: 1})
    make_old(store)
    os.utime(store / "counts", (0, 0))  # nothing was added for years, and it's still new once it's taken
    read, ages = _usage._read, []

    def busy(path):
        if path.name.startswith("sending"):
            ages.append(time.time() - path.stat().st_mtime)
        return read(path)

    monkeypatch.setattr(_usage, "_read", busy)
    (store / "sending-0123456789abcdef").write_text("{}")  # another program took this just now
    _usage._send()
    assert len(ages) == 1 and ages[0] < 60 and len(reports) == 1
    assert [p.name for p in store.glob("sending*")] == ["sending-0123456789abcdef"]


@pytest.mark.parametrize("pause", [0, 0.02, 0.05])
def test_two_programs_that_take_the_counts_at_the_same_moment(person, store, reports, monkeypatch, pause):
    """Like Windows: both open the file before either renames it, and both renames and both deletes can succeed."""
    person("y")
    _usage.count({FIRST: 1})
    make_old(store)
    opened, turn, where, gone = threading.Barrier(2), threading.Lock(), [], []
    replace, unlink, read = _usage.Path.replace, _usage.Path.unlink, _usage._read

    def both_replace(self, target):
        opened.wait(5)
        with turn:
            if not where:
                where.append(replace(self, target))
                return where[0]
        time.sleep(pause)
        with turn:
            where.append(replace(where[0], target) if where[0] != target else target)
            return where[-1]

    def both_unlink(self, missing_ok=False):
        time.sleep(0.03)  # the other program is reading, too
        with turn:
            if self not in gone:
                unlink(self, missing_ok)
                gone.append(self)

    def slow_read(path):
        found = read(path)
        if path.name.startswith("sending"):
            time.sleep(0.03)
        return found

    monkeypatch.setattr(_usage.Path, "replace", both_replace)
    monkeypatch.setattr(_usage.Path, "unlink", both_unlink)
    monkeypatch.setattr(_usage, "_read", slow_read)
    threads = [threading.Thread(target=_usage._send) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert [r["counts"] for r in reports] == [{FIRST: 1}]
    assert [p.name for p in store.iterdir()] == ["agreed"]


def test_the_name_differs_even_for_the_same_process_and_thread(person, store, reports, monkeypatch):
    person("y")
    read, names = _usage._read, set()

    def watch(path):
        if path.name.startswith("sending"):
            names.add(path.name)
        return read(path)

    monkeypatch.setattr(_usage, "_read", watch)
    for _ in range(3):
        _usage.count({FIRST: 1})
        make_old(store)
        _usage._send()
    same = f"sending-{os.getpid()}-{threading.get_ident()}-"
    assert len(names) == len(reports) == 3 and all(name.startswith(same) for name in names)


def test_off_deletes_what_a_crashed_program_left(person, store):
    person("y")
    (store / "sending-0123456789abcdef").write_text("{}")
    assert _usage.command(["off"]) == 0
    assert not store.exists()


def test_counts_that_are_put_back_wait_for_their_turn(person, store, monkeypatch):
    person("y")
    _usage.count({FIRST: 1})
    make_old(store)
    nowhere = "http://no-such-host.invalid/reports"
    monkeypatch.setattr(_usage, "ADDRESS", nowhere)
    (store / "agreed").write_text(nowhere)
    entered = []

    @contextlib.contextmanager
    def turn():
        entered.append(1)
        yield

    monkeypatch.setattr(_usage, "_adding", turn())
    _usage._send()
    assert entered == [1] and _usage._read(store / "counts")[1] == {FIRST: 1}
