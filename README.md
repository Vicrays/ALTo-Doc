# ALTo-Doc

Public portfolio version of **ALTo-Doc**, a research project on document image tampering localization with multimodal large language models.

> This repository is a curated public release. Training data, checkpoints, generated OCR/mask banks, private experiment scripts and unpublished core implementations are intentionally omitted until the research release policy is finalized.

## What It Does

ALTo-Doc builds a document tampering localization model on top of an InternVL-style MLLM. It is designed to make the model produce two outputs in one response:

- a text judgment or explanation about whether the document image is tampered
- a pixel-level tampering mask reconstructed from generated mask tokens

The target scenarios include text replacement, local erasing, copy-paste editing, synthetic text insertion and compression-aware document forgery traces.

## High-Level Pipeline

The private project is organized as a two-stage pipeline:

1. **Mask representation learning:** train an ALTo/TiTok-style mask tokenizer and decoder so tampering masks can be represented by compact tokens.
2. **MLLM mask grounding:** fine-tune an InternVL-style model to output normal language plus a structured mask-token span such as `<ALTo_Start>...<ALTo_End>`.
3. **Document evidence alignment:** use document forensic cues and OCR/text-region grounding as auxiliary evidence, so the MLLM learns from document-specific traces instead of only generic visual-language pretraining.
4. **Localization evaluation:** decode the generated mask tokens and evaluate mask-level localization quality on document tampering benchmarks.

This public version keeps the engineering shape of the project but does not expose the unpublished fusion details, private dataset construction or final reproduction scripts.

## Technical Highlights

- **MLLM-based localization:** extends a vision-language model from text-only judgment to mask-grounded forensic localization.
- **Mask-token output format:** connects language generation with dense mask reconstruction through structured tokens.
- **Document-aware evidence:** uses OCR/text grounding and forensic visual cues in the private system, while the detailed implementation is kept private.
- **Training and evaluation engineering:** includes Stage-1 training configs, Stage-2 SFT launcher templates, DeepSpeed config examples, batch evaluation launcher and mask metric utilities.
- **Release hygiene:** keeps placeholders, sanitized paths and explicit omission boundaries for a pre-publication research project.

## Internal Draft Result

The number below is a conservative public-facing value from internal draft experiments. It is included only to make the portfolio understandable and should be checked against the final manuscript before citation.

| Method | TFR Test Loc |
| --- | ---: |
| ALTo-Doc | 62.82% |

## Public Repository Structure

```text
ALTo-Doc/
|-- auto_train_stage2.py                  # Sanitized Stage-2 data conversion/training command builder
|-- eval_test_stage2-all-cls.py           # Sanitized localization/classification evaluation entrypoint
|-- run_batch_eval_stage2.py              # Public dry-run batch evaluation launcher
|-- config/                               # Sanitized Stage-1/Stage-1.5 and DeepSpeed configs
|-- configs/
|   `-- example_alto_doc.yaml             # Compact public config template
|-- docs/
|   |-- method_overview.md
|   `-- release_notes.md
|-- internvl/model/internvl_chat/
|   |-- alto.py                           # Public mask-token bridge utilities
|   |-- configuration_intern_vit.py
|   `-- configuration_internvl_chat.py
|-- net/                                  # Public mask tokenizer/decoder modules
|-- trainers/                             # Public Stage-1 training, loss and visualization utilities
|-- scripts/
|   |-- train_alto_stage1_public.sh
|   |-- train_altollm_stage2_sft_public.sh
|   `-- eval_stage2_public.sh
|-- tools/
|   `-- merge_altodoc_lora.py             # Local LoRA/sidecar merge utility
|-- requirements/
|   `-- full_training_requirements.txt
|-- src/
|   |-- train_public_template.py
|   |-- mask_grounding_pipeline.py
|   `-- evaluate_mask_metrics.py
|-- requirements.txt
|-- .gitignore
`-- README.md
```

## Quick Demo

```bash
pip install -r requirements.txt
python src/mask_grounding_pipeline.py --demo
python src/evaluate_mask_metrics.py --demo
python src/train_public_template.py --dry-run --manifest demo
```

The copied research scripts under `net/`, `trainers/`, `config/`, `scripts/` and the top-level training/evaluation files are sanitized public code excerpts. They are useful for portfolio review and code reading, but they are not a complete reproduction package without the private datasets, weights and omitted model wrappers.

## Example Public Commands

```bash
bash scripts/train_alto_stage1_public.sh
bash scripts/train_altollm_stage2_sft_public.sh
python run_batch_eval_stage2.py \
  --checkpoint /path/to/checkpoint \
  --test_json /path/to/test.jsonl
```

These commands use placeholder paths by design.

## Datasets and Weights

This public version does not include datasets or weights. The private project used document tampering benchmarks including DocTamper, RTM and TFR. Public release of training manifests, checkpoints and full reproduction code will depend on paper and lab release policy.

## My Role

I designed and implemented the ALTo-Doc research pipeline, including MLLM-based mask grounding, document evidence alignment, OCR/text grounding data construction, LoRA/SFT training setup and evaluation workflows.
