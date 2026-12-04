"""Start PFGS Studio: ``uv run python -m paretodo.studio``."""

from __future__ import annotations

import argparse
import os


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="PFGS Studio — human-in-the-loop Pareto workbench"
    )
    parser.add_argument(
        "--port", type=int, default=int(os.environ.get("PFGS_STUDIO_PORT", 8060))
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument(
        "--tracking-uri",
        default=None,
        help="MLflow tracking URI (default: sqlite:///mlflow.db in the current directory)",
    )
    parser.add_argument(
        "--debug", action="store_true", help="Enable Dash dev tools / hot reload"
    )
    args = parser.parse_args()

    from .config import SETTINGS  # pylint: disable=import-outside-toplevel

    if args.tracking_uri:
        SETTINGS.set_tracking_uri(args.tracking_uri)

    from .app import app  # pylint: disable=import-outside-toplevel

    print(
        f"PFGS Studio → http://{args.host}:{args.port}  (MLflow: {SETTINGS.tracking_uri})"
    )
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
