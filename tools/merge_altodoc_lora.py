#!/usr/bin/env python
"""Merge ALTo-Doc LoRA adapters into a standalone checkpoint.

This script is intentionally offline/local. It loads an ALTo-Doc checkpoint
saved by HuggingFace Trainer, merges PEFT LoRA adapters when they are present,
and copies ALTo-Doc sidecar weights such as fusion_weights.pth.
"""

import argparse
import json
import os
import re
import shutil
from pathlib import Path

import torch


EXTRA_WEIGHT_FILES = (
    "fusion_weights.pth",
    "segformer_weights.pth",
    "ffdn_weights.pth",
    "swin_weights.pth",
    "sparsevit_weights.pth",
)

TOKENIZER_FILES = (
    "tokenizer.model",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "generation_config.json",
    "preprocessor_config.json",
    "chat_template.json",
)


def find_latest_checkpoint(run_dir: Path) -> Path:
    candidates = []
    for path in run_dir.iterdir():
        if not path.is_dir():
            continue
        match = re.fullmatch(r"checkpoint-(\d+)", path.name)
        if match:
            candidates.append((int(match.group(1)), path))
    if not candidates:
        raise FileNotFoundError(f"No checkpoint-* directory found under {run_dir}")
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def resolve_checkpoint(input_dir: Path, checkpoint: str) -> Path:
    if checkpoint == "final":
        return input_dir
    if checkpoint == "latest":
        return find_latest_checkpoint(input_dir)

    checkpoint_path = Path(checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = input_dir / checkpoint
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {checkpoint_path}")
    return checkpoint_path


def copy_if_exists(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def copy_sidecar_files(checkpoint_dir: Path, output_dir: Path, tokenizer_source: Path = None):
    copied_extra = []
    copied_tokenizer = []
    tokenizer_source = tokenizer_source or checkpoint_dir

    for name in EXTRA_WEIGHT_FILES:
        if copy_if_exists(checkpoint_dir / name, output_dir / name):
            copied_extra.append(name)

    for name in TOKENIZER_FILES:
        if copy_if_exists(tokenizer_source / name, output_dir / name):
            copied_tokenizer.append(name)
        elif tokenizer_source != checkpoint_dir and copy_if_exists(checkpoint_dir / name, output_dir / name):
            copied_tokenizer.append(name)

    return {
        "extra_weights": sorted(copied_extra),
        "tokenizer_files": sorted(set(copied_tokenizer)),
    }


def merge_peft_module(module, module_name: str):
    if hasattr(module, "merge_and_unload"):
        print(f"[merge] {module_name}: merge_and_unload()")
        return module.merge_and_unload()
    print(f"[merge] {module_name}: no LoRA adapter detected")
    return module


def merge_model(checkpoint_dir: Path, output_dir: Path, torch_dtype: str, device_map: str):
    try:
        from internvl.model.internvl_chat.modeling_altollm import ALToLLM
    except ImportError as exc:
        raise ImportError(
            "The full ALTo-Doc model wrapper is omitted from this public portfolio release. "
            "Use --copy_sidecars_only here, or run the merge step inside the private research repo."
        ) from exc

    dtype_map = {
        "auto": "auto",
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if torch_dtype not in dtype_map:
        raise ValueError(f"Unsupported torch_dtype: {torch_dtype}")

    load_kwargs = {
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    dtype_value = dtype_map[torch_dtype]
    if dtype_value != "auto":
        load_kwargs["torch_dtype"] = dtype_value
    if device_map != "none":
        load_kwargs["device_map"] = device_map

    print(f"[load] checkpoint={checkpoint_dir}")
    model = ALToLLM.from_pretrained(str(checkpoint_dir), **load_kwargs)

    if hasattr(model, "language_model"):
        model.language_model = merge_peft_module(model.language_model, "language_model")
    if hasattr(model, "vision_model"):
        model.vision_model = merge_peft_module(model.vision_model, "vision_model")

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[save] merged model -> {output_dir}")
    model.save_pretrained(str(output_dir), safe_serialization=True)
    if hasattr(model, "config"):
        model.config.use_llm_lora = 0
        model.config.use_backbone_lora = 0
        model.config.save_pretrained(str(output_dir))
    return model


def write_merge_meta(output_dir: Path, meta):
    with open(output_dir / "merge_altodoc_lora_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def parse_args():
    parser = argparse.ArgumentParser(description="Merge ALTo-Doc PEFT LoRA adapters.")
    parser.add_argument("--input_dir", required=True, help="Run directory or checkpoint directory.")
    parser.add_argument(
        "--checkpoint",
        default="final",
        help="final, latest, a checkpoint-N name, or an absolute checkpoint path.",
    )
    parser.add_argument("--output_dir", required=True, help="Directory to save merged model.")
    parser.add_argument(
        "--tokenizer_source",
        default="",
        help="Optional directory for tokenizer files. Defaults to input_dir, then checkpoint.",
    )
    parser.add_argument(
        "--torch_dtype",
        default="bfloat16",
        choices=["auto", "float16", "fp16", "bfloat16", "bf16", "float32", "fp32"],
    )
    parser.add_argument(
        "--device_map",
        default="cpu",
        help='Use "cpu", "auto", "cuda:0", or "none". "none" omits device_map.',
    )
    parser.add_argument(
        "--copy_sidecars_only",
        action="store_true",
        help="Only test/copy ALTo-Doc sidecar files without loading the large model.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    input_dir = Path(args.input_dir).expanduser().resolve()
    checkpoint_dir = resolve_checkpoint(input_dir, args.checkpoint).resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    tokenizer_source = Path(args.tokenizer_source).expanduser().resolve() if args.tokenizer_source else input_dir

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    if not args.copy_sidecars_only:
        merge_model(checkpoint_dir, output_dir, args.torch_dtype, args.device_map)
    else:
        output_dir.mkdir(parents=True, exist_ok=True)

    copied = copy_sidecar_files(checkpoint_dir, output_dir, tokenizer_source=tokenizer_source)
    meta = {
        "input_dir": str(input_dir),
        "checkpoint_dir": str(checkpoint_dir),
        "output_dir": str(output_dir),
        "tokenizer_source": str(tokenizer_source),
        "torch_dtype": args.torch_dtype,
        "device_map": args.device_map,
        "copy_sidecars_only": args.copy_sidecars_only,
        **copied,
    }
    write_merge_meta(output_dir, meta)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

