# Bard-VL vLLM Integration Roadmap

Updated: 2026-06-16

This document tracks the current progress of integrating
`fudan-generative-vision/Bard-VL` into this vLLM fork.

## Goal

Add Bard-VL as a first-class vLLM multimodal diffusion model:

- Load Bard-VL Hugging Face checkpoints through vLLM's model registry.
- Reuse the Qwen3-VL-compatible multimodal backbone where possible.
- Implement Bard-VL block diffusion decoding through vLLM's v1 runner,
  model state, and sampler path.
- Preserve compatibility with image and video inputs.

## Completed Work

### Stage 1: Config and Registry Scaffold

Completed:

- Added local Bard-VL config classes in
  `vllm/transformers_utils/configs/bard_vl.py`.
- Registered the config classes in
  `vllm/transformers_utils/configs/__init__.py`.
- Registered `model_type="bard_vl"` in
  `vllm/transformers_utils/config.py`.
- Registered `BardVLForConditionalGeneration` in
  `vllm/model_executor/models/registry.py`.
- Added Bard-VL model metadata in `tests/models/registry.py`.

Relevant files:

- `vllm/transformers_utils/configs/bard_vl.py`
- `vllm/transformers_utils/configs/__init__.py`
- `vllm/transformers_utils/config.py`
- `vllm/model_executor/models/registry.py`
- `tests/models/registry.py`

### Stage 2: Loadable Qwen3-VL-Compatible Backbone

Completed:

- Added `vllm/model_executor/models/bard_vl.py`.
- Implemented `BardVLProcessingInfo`.
- Implemented `BardVLForConditionalGeneration` as a Qwen3-VL-compatible
  subclass.
- Reused Qwen3-VL multimodal processor, dummy inputs builder, vision tower,
  language model runtime, and HF-to-vLLM weight mapping.

Current purpose:

- Make Bard-VL discoverable and loadable as a vLLM model class.
- Provide the runtime backbone needed by diffusion decoding work.

### Stage 3: Initial Diffusion Decoding Integration

Completed first-pass implementation:

- Added `get_model_state_cls()` to `BardVLForConditionalGeneration`.
- Added `BardVLModelState`, based on vLLM's `DefaultModelState`.
- Added `BardVLDiffusionRequestStates` to track per-request canvas state.
- Added `BardVLDiffusionSampler` to implement block-level mask denoising.
- Added Bard-VL diffusion config defaults:
  - `canvas_length`
  - `max_denoising_steps`
  - `mask_token_id`
  - `remasking_strategy`
  - `confidence_threshold`
- Added `BardVLForConditionalGenerationConfig` in
  `vllm/model_executor/models/config.py`.
- Automatically creates `DiffusionConfig` for Bard-VL when the user does not
  pass `--diffusion-config`.
- Sets `use_non_causal=True` and rejects FlashInfer for Bard-VL diffusion
  decoding, following the DiffusionGemma pattern.

Implemented decoding behavior:

- Prefill phase initializes a mask canvas.
- Denoising phase uses the scheduled spec-token canvas.
- `low_confidence_static` and `low_confidence_dynamic` remasking are supported.
- `mask_token_id=151671` is supported.
- Commit phase emits one block/canvas at a time.
- `canvas_length` maps to Bard-VL `block_size`.

## Current Known Limits

The current Stage 3 implementation is an initial integration, not yet a full
faithful reproduction of Bard-VL's original `generate()` behavior.

Known gaps:

- Bard-VL's exact block attention mask from the HF implementation is not fully
  reproduced yet.
- Prompt-internal block causal masking is not implemented.
- `horizon_size` and next-block horizon initialization are not implemented.
- EOS handling needs validation with real checkpoints.
- Logprobs for diffusion commit steps are not implemented yet.
- Penalty sampling is intentionally ignored for the diffusion path.
- Continuous batching is not complete yet. Bard-VL is wired into vLLM's
  diffusion/spec-token lifecycle, but it still needs per-request phase tracking
  and exact attention/KV semantics before it can claim DiffusionGemma-style
  production continuous batching.
- Runtime loading has not been verified locally because the current Python
  environment does not have `torch` installed.

## DiffusionGemma Feature Parity Status

The Bard-VL integration follows the same broad architecture described by
DiffusionGemma's vLLM integration:

- model registry entry
- local HF config support
- vLLM v1 runner
- `ModelState`
- custom diffusion sampler
- spec-token canvas scheduling
- denoise steps with `num_sampled=0`
- commit steps that emit a full canvas/block

Current parity status:

| Capability | Bard-VL Status |
| --- | --- |
| Native vLLM model registry loading | Initial support added |
| Local config and `model_type` handling | Initial support added |
| vLLM v1 model runner path | Initial support added |
| Spec-token canvas scheduling | Initial support added |
| ModelState lifecycle hooks | Initial support added |
| Custom diffusion sampler | Initial support added |
| Block/canvas denoising | Initial support added |
| Continuous batching | Not complete |
| Per-request phase tracking | Not complete |
| Mixed prefill/denoise/commit attention | Not complete |
| Exact Bard-VL block attention mask | Not complete |
| Clean-forward KV cache update semantics | Not complete |
| Real checkpoint GPU validation | Not complete |

### Continuous Batching Gap

DiffusionGemma can mix requests in different phases in one scheduler/model
runner lifecycle. For example, one request can be in prefill, another in
denoise, and another in commit, while vLLM continues batching work efficiently.

The current Bard-VL implementation only has the entry structure needed for this:
it uses vLLM's diffusion/spec-token path and a model-specific sampler. It does
not yet have full DiffusionGemma-style continuous batching because:

- `BardVLModelState.prepare_attn()` still uses a coarse non-causal setting when
  draft tokens are present.
- Request phase is not yet represented as a precise prefill/denoise/commit
  state machine.
- Commit steps do not yet fully reproduce Bard-VL's HF clean-forward behavior
  for KV cache updates.
- Denoise steps do not yet apply Bard-VL's exact block attention mask.
- Mixed batches with simultaneous prefill, denoise, and commit requests have
  not been tested.

To claim continuous batching support, Bard-VL must support a batch where each
request can independently be in one of these phases:

- prefill: causal prompt processing and KV write
- denoise: block/canvas update with Bard-VL block attention semantics
- commit: finalized block emission and clean-forward KV update

## Pending Implementation Tasks

### Lifecycle and Continuous Batching

- Add an explicit per-request phase state:
  - prefill
  - denoise
  - commit
- Update `BardVLModelState.prepare_attn()` to build per-request attention
  behavior from that phase state instead of using a coarse batch-level rule.
- Ensure prefill requests remain causal even when other requests in the same
  batch are denoising.
- Ensure denoise requests can run non-causal/block attention without writing
  incorrect KV cache entries.
- Ensure commit requests emit the finalized block and then perform the
  clean-forward KV update required by Bard-VL.
- Confirm that `num_sampled=0` denoise steps and full-block commit steps keep
  vLLM scheduler placeholders, output accounting, and request termination
  correct.

### Attention Semantics

- Compare Bard-VL HF `block_attention_mask` with vLLM attention metadata.
- Decide whether Bard-VL needs a custom attention metadata path beyond
  per-request causal/non-causal flags.
- Implement exact block-level attention constraints if required.
- Verify prompt prefill and clean-forward KV update semantics.
- Add tests for mixed-phase attention:
  - prefill + denoise
  - denoise + commit
  - prefill + denoise + commit

### Diffusion Sampler

- Validate block commit behavior against Bard-VL HF `generate()`.
- Add EOS-aware stop handling for committed blocks.
- Add optional support for `horizon_size`.
- Add logprob stashing/commit support similar to DiffusionGemma if needed.
- Confirm temperature/top-k/top-p parity with Bard-VL's original sampler.
- Make sure short final blocks work when `max_tokens` is not divisible by
  `canvas_length`.
- Validate that request output accounting matches committed tokens, not
  denoising iterations.

### Configuration

- Confirm real Bard-VL HF checkpoint configs include or can accept:
  - `canvas_length`
  - `max_denoising_steps`
  - `mask_token_id`
  - `remasking_strategy`
  - `confidence_threshold`
- Add model-size-specific guidance for B4/B8/B16/B32 checkpoints.
- Document how users should pass:
  `--diffusion-config '{"canvas_length": 32}'`
  for B32 variants.

### Multimodal Runtime

- Validate image input processing.
- Validate video input processing.
- Confirm Qwen3-VL processor reuse works with Bard-VL processors from HF.
- Check MRoPE positions and deepstack multimodal embeddings during diffusion
  decode steps.

## Testing Tasks

### Static Tests

Completed locally:

- `python -m py_compile` passed for modified Bard-VL/config files.
- `git diff --check` passed.

Blocked locally:

- `ruff` was not available in the current Python environment.
- vLLM import/model loading is blocked by missing `torch`.

Required next:

- Run ruff or the repository lint target in a complete dev environment.
- Run model registry tests for Bard-VL.
- Run config-loading tests with a real Bard-VL checkpoint config.

### Unit Tests

Add or adapt tests for:

- `BardVLConfig` construction and serialization.
- `model_type="bard_vl"` config registry loading.
- `ModelRegistry._try_load_model_cls("BardVLForConditionalGeneration")`.
- `BardVLDiffusionRequestStates` canvas initialization/reset.
- Transfer-token schedule for different block sizes.
- Static/dynamic low-confidence transfer-mask behavior.

### Integration Tests

Run with a GPU environment:

- Load `fudan-generative-ai/Bard-VL-B4-Mask-2B-Distil-Instruct`.
- Run text-only generation with `canvas_length=4`.
- Run image understanding generation.
- Run video understanding generation.
- Compare a small set of outputs against Bard-VL HF `generate()`.
- Test B8/B16/B32 variants with matching `canvas_length`.
- Test continuous batching with mixed request phases:
  - one request in prefill
  - one request in denoise
  - one request in commit
- Verify that adding new requests while existing requests are denoising does
  not corrupt outputs or KV cache state.
- Verify that long prompts spanning multiple chunks remain causal during all
  prefill chunks.

### Performance and Stability Tests

- Validate batching with multiple concurrent requests.
- Validate short final block when `max_tokens` is not divisible by block size.
- Validate max model length truncation behavior.
- Validate CUDA graph behavior, or document if eager mode is required.
- Measure tokens committed per denoising step.
- Check memory use for different `max_num_seqs` and `canvas_length` values.
- Measure throughput under continuous batching once mixed-phase lifecycle is
  implemented.
- Track denoising steps per committed block and committed tokens per denoising
  step, similar to DiffusionGemma metrics.

## Upload / Repository Tasks

Target repository:

- `https://github.com/NinoNeumann/Bard-VL_vLLM.git`

Before pushing:

- Install a complete vLLM development environment with `torch`.
- Run at least static checks and registry/config tests.
- Create a dedicated branch, for example:
  `codex/bard-vl-integration`.
- Commit the Bard-VL integration changes.
- Push to `NinoNeumann/Bard-VL_vLLM.git`.

## Current Workspace State

Expected modified or new files:

- `RoadMap.md`
- `tests/models/registry.py`
- `vllm/model_executor/models/bard_vl.py`
- `vllm/model_executor/models/config.py`
- `vllm/model_executor/models/registry.py`
- `vllm/transformers_utils/config.py`
- `vllm/transformers_utils/configs/__init__.py`
- `vllm/transformers_utils/configs/bard_vl.py`
