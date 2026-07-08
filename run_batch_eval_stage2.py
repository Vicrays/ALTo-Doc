"""Public batch evaluation launcher for ALTo-Doc Stage-2 checkpoints.

The private project uses a larger launcher with internal dataset paths,
checkpoint names and ablation switches. This public version keeps the same
engineering pattern but requires users to pass their own manifest paths.

By default, commands are printed only. Add ``--run`` to execute them.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch-evaluate ALTo-Doc checkpoints.")
    parser.add_argument("--checkpoint", action="append", required=True, help="Checkpoint directory.")
    parser.add_argument("--test_json", action="append", required=True, help="Evaluation manifest.")
    parser.add_argument("--output_root", default="./eval_outputs", help="Root directory for outputs.")
    parser.add_argument("--script", default="scripts/eval_stage2_public.sh", help="Evaluation shell script.")
    parser.add_argument("--prompt_mode", default="tfr", choices=["doc", "rtm", "tfr", "binary"])
    parser.add_argument("--max_dynamic_patch", default="1")
    parser.add_argument("--eval_cls", action="store_true", help="Also run classification evaluation.")
    parser.add_argument("--run", action="store_true", help="Execute commands instead of dry-run printing.")
    return parser.parse_args()


def build_command(args: argparse.Namespace, checkpoint: str, test_json: str) -> list[str]:
    output_root = Path(args.output_root)
    ckpt_name = Path(checkpoint).name or "checkpoint"
    json_name = Path(test_json).stem or "test"
    output_dir = output_root / f"{ckpt_name}_{json_name}"

    cmd = [
        "bash",
        args.script,
        checkpoint,
        test_json,
        str(output_dir),
        "--prompt_mode",
        args.prompt_mode,
        "--max_dynamic_patch",
        str(args.max_dynamic_patch),
    ]
    if args.eval_cls:
        cmd.append("--eval_cls")
    return cmd


def main() -> None:
    args = parse_args()
    for checkpoint in args.checkpoint:
        for test_json in args.test_json:
            cmd = build_command(args, checkpoint, test_json)
            print(" ".join(cmd))
            if args.run:
                subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
