"""Scriptable Portfolio Builder / Master. Run with --help."""
import argparse
import json
import sys
from pathlib import Path

from portfolio_api import run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["inspect", "analyze", "search"])
    parser.add_argument("--config", required=True, type=Path, help="JSON portfolio configuration")
    parser.add_argument("--output", type=Path, help="Write JSON to this file instead of stdout")
    parser.add_argument("--progress", action="store_true", help="Emit search progress on stderr")
    args = parser.parse_args(argv)
    try:
        config = json.loads(args.config.read_text(encoding="utf-8-sig"))
        callback = (lambda done, total, message: print(message, file=sys.stderr)) if args.progress else None
        result = run(config, args.action, args.config.resolve().parent, callback)
        payload = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
        if args.output:
            args.output.write_text(payload + "\n", encoding="utf-8")
        else:
            print(payload)
        return 0
    except KeyboardInterrupt:
        print(json.dumps({"error": "Cancelled"}), file=sys.stderr)
        return 130
    except Exception as exc:
        print(json.dumps({"error": str(exc), "type": type(exc).__name__}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
