"""callfix has one command, about usage counts. Everything else is in Python: from callfix import run_tools"""

from __future__ import annotations

import sys

HELP = """callfix usage         see whether callfix counts which features you use (off unless you turn it on)
callfix usage on      turn it on
callfix usage off     turn it off, and delete what was stored
callfix --version

To run the tools that an AI model asks for, use it in Python: from callfix import run_tools"""


def main() -> int:
    args = sys.argv[1:]
    if args[:1] == ["usage"]:
        from . import _usage

        return _usage.command(args[1:])
    if args == ["--version"]:
        from . import __version__

        print(__version__)
        return 0
    known = not args or args[0] in ("-h", "--help", "help")
    print(HELP, file=sys.stdout if known else sys.stderr)
    return 0 if known else 2


if __name__ == "__main__":
    raise SystemExit(main())
