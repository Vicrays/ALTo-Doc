"""Public template for the ALTo-Doc mask-grounding data flow.

This file is intentionally lightweight. It documents the public data contract
and token format without exposing the unpublished model implementation.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class MaskGroundingSample:
    image: str
    instruction: str
    answer: str
    mask: str | None = None
    task_type: str = "tamper_localization"
    mask_role: str = "answer"
    mask_loss: bool = True


def build_alto_placeholder(num_tokens: int = 32) -> str:
    if num_tokens <= 0:
        raise ValueError("num_tokens must be positive")
    return "<ALTo_Start>" + "".join(f"<TOK_{idx}>" for idx in range(num_tokens)) + "<ALTo_End>"


def make_demo_sample(num_tokens: int = 32) -> MaskGroundingSample:
    placeholder = build_alto_placeholder(num_tokens)
    return MaskGroundingSample(
        image="/path/to/document.jpg",
        mask="/path/to/tamper_mask.png",
        instruction="<image>\nLocate the tampered region and return the mask tokens.",
        answer=f"The document is tampered. {placeholder}",
    )


def validate_sample(sample: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    for key in ("image", "instruction", "answer"):
        if not sample.get(key):
            problems.append(f"missing required field: {key}")

    answer = str(sample.get("answer", ""))
    has_start = "<ALTo_Start>" in answer
    has_end = "<ALTo_End>" in answer
    if has_start != has_end:
        problems.append("ALTo token span must contain both <ALTo_Start> and <ALTo_End>")
    if sample.get("mask_loss", True) and not sample.get("mask"):
        problems.append("mask_loss=true requires a mask path")
    return problems


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="print a safe demo sample")
    parser.add_argument("--validate-jsonl", type=Path, help="validate a public-format JSONL file")
    parser.add_argument("--num-tokens", type=int, default=32)
    args = parser.parse_args()

    if args.demo:
        print(json.dumps(asdict(make_demo_sample(args.num_tokens)), indent=2))
        return

    if args.validate_jsonl:
        rows = load_jsonl(args.validate_jsonl)
        total_problems = 0
        for idx, row in enumerate(rows):
            problems = validate_sample(row)
            total_problems += len(problems)
            for problem in problems:
                print(f"line {idx + 1}: {problem}")
        print(f"checked={len(rows)} problems={total_problems}")
        return

    parser.print_help()


if __name__ == "__main__":
    main()
