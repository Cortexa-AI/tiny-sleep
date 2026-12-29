# Copyright 2026 Cortexa AI, Inc.
# Licensed under the Apache License, Version 2.0.

"""Command-line interface for tiny-sleep."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from tiny_sleep import CLASSES, ModelId, predict


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tiny-sleep",
        description="Run compact 4-stage wrist sleep staging on a JSON recording.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("predict", help="Predict per-minute sleep stages for one recording.")
    run.add_argument(
        "--model",
        required=True,
        choices=[m.value for m in ModelId],
        help="Model identifier (BC_F, BG_T, AL_H, B_F, B_T, or M_H).",
    )
    run.add_argument("--input", required=True, type=Path, help="Path to JSON recording file.")
    run.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="Directory containing model .bin files and manifest.json.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "predict":
        payload = json.loads(args.input.read_text())
        result = predict(args.model, payload, models_dir=args.models_dir)
        out = {
            "model": result.model.value,
            "classes": list(CLASSES),
            "stages": result.stages,
            "counts": result.counts,
        }
        if result.crop_start is not None:
            out["crop_start"] = result.crop_start
            out["crop_end"] = result.crop_end
        print(json.dumps(out))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
