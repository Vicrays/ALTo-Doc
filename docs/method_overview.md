# ALTo-Doc Method Overview

ALTo-Doc studies document image tampering localization with a multimodal large language model. The goal is to keep the model's language understanding while adding a dense localization ability: the model should explain whether a document is tampered and also output a pixel-level mask.

## Core Idea

The public explanation is organized around four modules:

1. **MLLM backbone:** InternVL-style visual-language modeling provides image understanding and instruction following.
2. **Mask-token generation:** the answer contains a structured mask-token span, such as `<ALTo_Start>...<ALTo_End>`, instead of only free-form text.
3. **Token-to-mask reconstruction:** generated mask tokens are decoded into a pixel-level tampering mask.
4. **Expert visual feature alignment:** document forensic features from specialist visual models are aligned with the MLLM visual tokens to make subtle traces easier to learn.

## Why This Matters

Generic MLLMs often know how to describe a document but struggle to localize small text-level or compression-level tampering traces. Specialist forensic models can localize better, but they usually behave like black boxes. ALTo-Doc is designed to bridge the two: language-level reasoning plus dense tamper evidence.

## Public Release Boundary

This public folder is for portfolio review and interview discussion. It does not include the unpublished implementation of the mask decoder, expert feature fusion, training data construction, or ablation scripts.
