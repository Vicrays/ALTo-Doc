"""Public ALTo-Doc training entrypoint template.

The private project trains an InternVL-style MLLM to generate text plus mask
symbols, then decodes those symbols into a pixel-level tampering mask. This
file keeps the training orchestration shape while omitting the unpublished
mask decoder and expert-fusion implementation.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class TrainingConfig:
    base_model: str
    train_manifest: str
    output_dir: str
    learning_rate: float = 1e-5
    epochs: int = 1
    batch_size: int = 1
    gradient_accumulation_steps: int = 8
    lora_rank: int = 64
    use_deepspeed: bool = True
    enable_expert_features: bool = True
    enable_ocr_grounding: bool = True
    num_mask_tokens: int = 32


def demo_manifest() -> list[dict[str, object]]:
    return [
        {
            "image": "/path/to/document.jpg",
            "mask": "/path/to/tamper_mask.png",
            "instruction": "<image>\nLocate the tampered region.",
            "answer": "The document is tampered. <ALTo_Start><TOK_0>...<TOK_31><ALTo_End>",
            "task_type": "tamper_localization",
            "mask_loss": True,
        }
    ]


def iter_manifest(path_or_demo: str) -> Iterable[dict[str, object]]:
    if path_or_demo == "demo":
        yield from demo_manifest()
        return

    path = Path(path_or_demo)
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def validate_training_sample(sample: dict[str, object]) -> None:
    required = {"image", "instruction", "answer"}
    missing = sorted(key for key in required if not sample.get(key))
    if missing:
        raise ValueError(f"missing fields: {missing}")

    answer = str(sample["answer"])
    if "<ALTo_Start>" in answer or "<ALTo_End>" in answer:
        if "<ALTo_Start>" not in answer or "<ALTo_End>" not in answer:
            raise ValueError("mask-token answer must contain both ALTo boundary tokens")
        if sample.get("mask_loss", True) and not sample.get("mask"):
            raise ValueError("mask_loss samples require a mask path")


def build_training_plan(config: TrainingConfig) -> dict[str, object]:
    return {
        "load_base_mllm": config.base_model,
        "prepare_lora": {"rank": config.lora_rank, "target": "language_and_vision_adapters"},
        "prepare_mask_token_head": {"num_mask_tokens": config.num_mask_tokens, "implementation": "omitted"},
        "prepare_expert_feature_alignment": {
            "enabled": config.enable_expert_features,
            "implementation": "omitted_until_publication",
        },
        "prepare_ocr_grounding_mix": {"enabled": config.enable_ocr_grounding},
        "optimizer": {"learning_rate": config.learning_rate},
        "distributed": {"deepspeed": config.use_deepspeed},
    }


def dry_run(config: TrainingConfig) -> None:
    samples = list(iter_manifest(config.train_manifest))
    for sample in samples:
        validate_training_sample(sample)

    print("ALTo-Doc public training dry run")
    print(json.dumps(asdict(config), indent=2))
    print("validated_samples=", len(samples))
    print(json.dumps(build_training_plan(config), indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--base-model", default="InternVL2.5")
    parser.add_argument("--manifest", default="demo")
    parser.add_argument("--output-dir", default="outputs/public_template")
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lora-rank", type=int, default=64)
    args = parser.parse_args()

    config = TrainingConfig(
        base_model=args.base_model,
        train_manifest=args.manifest,
        output_dir=args.output_dir,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lora_rank=args.lora_rank,
    )

    if args.dry_run:
        dry_run(config)
        return

    raise RuntimeError("This public template only supports --dry-run. Full training code is private.")


if __name__ == "__main__":
    main()
