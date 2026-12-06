"""python -m dashboard [serve|export] — see dashboard/README.md."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from .server import export, serve

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m dashboard")
    parser.add_argument("--results", default=os.environ.get("RESULTS_DIR", str(ROOT / "results")),
                        help="results directory to read (env RESULTS_DIR)")
    parser.add_argument("--starter", default=str(ROOT / "tasks" / "rmsnorm_starter.cu"),
                        help="starter kernel used as the diff baseline")
    sub = parser.add_subparsers(dest="cmd")
    s = sub.add_parser("serve", help="run the HTTP server (default)")
    s.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    s.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8080")))
    e = sub.add_parser("export", help="write a static site")
    e.add_argument("out", nargs="?", default="dashboard-site")
    args = parser.parse_args()

    results = Path(args.results).resolve()
    starter = Path(args.starter)
    starter = starter if starter.is_file() else None
    if args.cmd == "export":
        export(results, Path(args.out), starter)
    else:
        serve(results, getattr(args, "host", os.environ.get("HOST", "127.0.0.1")),
              getattr(args, "port", int(os.environ.get("PORT", "8080"))), starter)


if __name__ == "__main__":
    main()
