from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Optional

from .app import RouterViewApp
from .core import ModelStore
from .paths import ENV_DATA_DIR, default_data_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="routerview",
        description="TUI for browsing and comparing models from OpenRouter's Models API",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        help=f"JSON cache directory (default: platform cache; env: {ENV_DATA_DIR})",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use the local cache without attempting a refresh.",
    )
    parser.add_argument(
        "--no-key",
        action="store_true",
        help="Ignore OPENROUTER_API_KEY and access the Models API anonymously.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    data_dir = args.data_dir.expanduser().resolve() if args.data_dir else default_data_dir()
    RouterViewApp(
        store=ModelStore(data_dir, use_api_key=not args.no_key),
        offline=args.offline,
    ).run()
