"""Command line: python -m pcb_ae {train,export,all} [--option value ...]"""
from __future__ import annotations

import argparse

from ..config import add_config_args, config_from_args


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    add_config_args(common)

    parser = argparse.ArgumentParser(prog="pcb_ae", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("train", parents=[common], help="train on good images and save model.keras")
    sub.add_parser("export", parents=[common], help="quantise a trained model, evaluate, export for STM32")
    sub.add_parser("all", parents=[common], help="train, then export")
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    cfg = config_from_args(args)

    # imported here so `--help` stays fast and works without TensorFlow installed
    from ..pipeline import export_stage, run_all, train_stage
    {"train": train_stage, "export": export_stage, "all": run_all}[args.command](cfg)
