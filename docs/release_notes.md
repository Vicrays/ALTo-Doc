# ALTo-Doc Public Release Notes

## Included

- Portfolio README
- Method overview
- Sanitized training configuration template
- Public data-contract template for mask-grounding samples
- Public dry-run training entrypoint template
- Sanitized public excerpts from `net/`, `trainers/`, `config/`, Stage-2 training and evaluation scripts
- Public Stage-1/Stage-2 shell launcher templates
- Public batch evaluation launcher
- Local LoRA/sidecar merge utility
- Small binary-mask metric helper

## Excluded

- Original training and evaluation scripts with private server paths
- Datasets, JSONL manifests, OCR banks, generated masks and visual audits
- Checkpoints, decoder weights, expert detector weights and merged models
- Full unpublished ALTo-Doc model wrappers, expert-fusion internals, private checkpoints and dataset builders
- Detailed ablation scripts and internal experiment notes

## Suggested Public Positioning

Use this repository as a project portfolio entry. It is suitable for showing:

- research motivation
- engineering structure
- MLLM, LoRA/SFT and DeepSpeed experience
- document forensic localization task design
- evaluation awareness and release hygiene

It is not a full reproduction package until the related paper is submitted or accepted and the release policy is confirmed.
