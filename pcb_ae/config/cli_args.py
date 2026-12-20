"""Turn Config into command-line flags, and build a Config from parsed flags / a JSON file."""
from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path

from .schema import Config


def add_config_args(parser: argparse.ArgumentParser) -> None:
    """Add --config plus one --flag per Config field (underscores become dashes)."""
    parser.add_argument("--config", type=str, default=None,
                        help="JSON file with Config fields (e.g. outputs/pcb1/config.json); CLI flags override it")
    for f in fields(Config):
        default = f.default
        flag = "--" + f.name.replace("_", "-")
        if isinstance(default, bool):
            parser.add_argument(flag, dest=f.name, action=argparse.BooleanOptionalAction,
                                default=None, help=f"default: {default}")
        else:
            parser.add_argument(flag, dest=f.name, type=type(default), default=None,
                                help=f"default: {default}")


def config_from_args(args: argparse.Namespace) -> Config:
    """Priority: command-line flags > --config JSON file > dataclass defaults."""
    values = {}
    if getattr(args, "config", None):
        values.update(json.loads(Path(args.config).read_text()))
    known = {f.name for f in fields(Config)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"unknown keys in config file: {sorted(unknown)}")
    values.update({n: getattr(args, n) for n in known if getattr(args, n, None) is not None})
    return Config(**values)
