# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Bard-VL model for vLLM.

Bard-VL reuses the Qwen3-VL multimodal backbone and adds block diffusion
decoding through a model-specific state and sampler.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from transformers import AutoProcessor

from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.transformers_utils.configs.bard_vl import BardVLConfig
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p
from vllm.v1.outputs import LogprobsTensors
from vllm.v1.worker.gpu.attn_utils import build_attn_metadata
from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor, async_copy_to_gpu
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.penalties import use_penalty

from .qwen3_vl import (
    Qwen3VLDummyInputsBuilder,
    Qwen3VLForConditionalGeneration,
    Qwen3VLMultiModalProcessor,
    Qwen3VLProcessingInfo,
)

logger = init_logger(__name__)


def _get_num_transfer_tokens(block_length: int, steps: int) -> torch.Tensor:
    if steps == 0:
        return torch.zeros(1, dtype=torch.int64)
    base = block_length // steps
    remainder = block_length % steps
    num_transfer = torch.full((steps,), base, dtype=torch.int64)
    num_transfer[:remainder] += 1
    return num_transfer


@torch.compile(dynamic=True)
def _compute_num_rejected(
    num_logits: torch.Tensor,
    num_sampled: torch.Tensor,
    query_start_loc: torch.Tensor,
) -> torch.Tensor:
    query_lens = query_start_loc[1:] - query_start_loc[:-1]
    num_rejected = num_logits - num_sampled
    is_denoise = (num_logits > 0) & (num_sampled == 0)
    return torch.where(is_denoise, query_lens, num_rejected)


@torch.compile(dynamic=True)
def _select_transfer_mask(
    confidence: torch.Tensor,
    effective_mask: torch.Tensor,
    num_to_transfer: torch.Tensor,
    confidence_threshold: float,
    dynamic: bool,
) -> torch.Tensor:
    num_decode, canvas_length = confidence.shape
    masked_confidence = torch.where(
        effective_mask,
        confidence,
        torch.full_like(confidence, -torch.inf),
    )
    k = torch.minimum(
        num_to_transfer,
        effective_mask.sum(dim=1).to(num_to_transfer.dtype),
    ).clamp(min=0, max=canvas_length)
    topk_idx = torch.topk(masked_confidence, k=canvas_length, dim=1).indices
    rank = torch.arange(canvas_length, device=confidence.device).unsqueeze(0)
    topk_mask = torch.zeros_like(effective_mask)
    topk_mask.scatter_(1, topk_idx, rank < k.unsqueeze(1))

    if not dynamic:
        return topk_mask

    high_conf_mask = masked_confidence > confidence_threshold
    enough_high_conf = high_conf_mask.sum(dim=1) >= k
    return torch.where(enough_high_conf.unsqueeze(1), high_conf_mask, topk_mask)


class BardVLDiffusionRequestStates:
    def __init__(
        self,
        max_num_reqs: int,
        canvas_length: int,
        mask_token_id: int,
        max_denoising_steps: int,
        device: torch.device,
    ) -> None:
        self.max_num_reqs = max_num_reqs
        self.canvas_length = canvas_length
        self.mask_token_id = mask_token_id
        self.max_denoising_steps = max_denoising_steps
        self.device = device

        self.canvas = torch.full(
            (max_num_reqs, canvas_length),
            mask_token_id,
            dtype=torch.int64,
            device=device,
        )
        self.step = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
        self.commit_next = torch.zeros(max_num_reqs, dtype=torch.bool, device=device)

    def init_canvas(self, slot_indices_np: np.ndarray) -> None:
        self.canvas[slot_indices_np] = self.mask_token_id
        self.step[slot_indices_np] = 0
        self.commit_next[slot_indices_np] = False

    def init_canvas_gpu(self, slot_indices: torch.Tensor) -> None:
        self.canvas[slot_indices] = self.mask_token_id
        self.step[slot_indices] = 0
        self.commit_next[slot_indices] = False

    def add_request(self, slot_idx: int) -> None:
        self.init_canvas(np.array([slot_idx], dtype=np.int64))

    def remove_request(self, slot_idx: int) -> None:
        self.canvas[slot_idx] = self.mask_token_id
        self.step[slot_idx] = 0
        self.commit_next[slot_idx] = False


class BardVLModelState(DefaultModelState):
    """ModelState for Bard-VL block diffusion decoding."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        diffusion_config = self.vllm_config.diffusion_config
        hf_config = self.model_config.hf_config
        canvas_length = (
            diffusion_config.canvas_length
            if diffusion_config is not None
            else getattr(hf_config, "canvas_length", 4)
        ) or 4
        max_denoising_steps = (
            diffusion_config.max_denoising_steps
            if diffusion_config is not None
            else None
        ) or getattr(hf_config, "max_denoising_steps", None) or canvas_length
        self.diffusion_states = BardVLDiffusionRequestStates(
            max_num_reqs=self.max_num_reqs,
            canvas_length=canvas_length,
            mask_token_id=getattr(hf_config, "mask_token_id", 151671),
            max_denoising_steps=max_denoising_steps,
            device=self.device,
        )
        self._req_id_to_index: dict[str, int] = {}

        self._causal_buf = torch.ones(
            self.max_num_reqs, dtype=torch.bool, device=self.device
        )

    def add_request(self, req_index: int, new_req_data: Any) -> None:
        super().add_request(req_index, new_req_data)
        self._req_id_to_index[new_req_data.req_id] = req_index
        self.diffusion_states.add_request(req_index)

    def remove_request(self, req_id: str) -> None:
        idx = self._req_id_to_index.pop(req_id, None)
        if idx is not None:
            self.diffusion_states.remove_request(idx)

    def custom_sampler(self, sampler: Any) -> tuple[Any, Any] | None:
        hf_config = self.model_config.hf_config
        diffusion_config = self.vllm_config.diffusion_config
        return (
            BardVLDiffusionSampler(
                sampler=sampler,
                diffusion_config=diffusion_config,
                diffusion_states=self.diffusion_states,
                remasking_strategy=getattr(
                    hf_config, "remasking_strategy", "low_confidence_dynamic"
                ),
                confidence_threshold=getattr(hf_config, "confidence_threshold", 0.9),
            ),
            None,
        )

    def prepare_attn(
        self,
        input_batch: Any,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: Any,
        kv_cache_config: Any,
        for_capture: bool = False,
    ) -> dict[str, Any]:
        if cudagraph_mode == CUDAGraphMode.FULL:
            num_reqs = input_batch.num_reqs_after_padding
            num_tokens = input_batch.num_tokens_after_padding
        else:
            num_reqs = input_batch.num_reqs
            num_tokens = input_batch.num_tokens

        query_start_loc_cpu = torch.from_numpy(input_batch.query_start_loc_np)
        max_query_len = input_batch.num_scheduled_tokens.max().item()
        seq_lens_cpu_upper_bound = input_batch.seq_lens_cpu_upper_bound
        if for_capture:
            max_seq_len = self.max_model_len
        else:
            max_seq_len = seq_lens_cpu_upper_bound[:num_reqs].max().item()

        actual_num_reqs = input_batch.num_reqs
        if input_batch.num_draft_tokens > 0:
            self._causal_buf[:actual_num_reqs] = False
        else:
            self._causal_buf[:actual_num_reqs] = True
        if actual_num_reqs < num_reqs:
            self._causal_buf[actual_num_reqs:num_reqs] = False

        return build_attn_metadata(
            attn_groups=attn_groups,
            num_reqs=num_reqs,
            num_tokens=num_tokens,
            query_start_loc_gpu=input_batch.query_start_loc,
            query_start_loc_cpu=query_start_loc_cpu,
            max_query_len=max_query_len,
            seq_lens=input_batch.seq_lens,
            max_seq_len=max_seq_len,
            block_tables=block_tables,
            slot_mappings=slot_mappings,
            kv_cache_config=kv_cache_config,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            dcp_local_seq_lens=input_batch.dcp_local_seq_lens,
            positions=input_batch.positions,
            causal=self._causal_buf[:num_reqs],
            for_cudagraph_capture=for_capture,
        )

    num_new_sampled_tokens_per_step: int = 0


class BardVLDiffusionSampler:
    """Batched mask-block denoising sampler for Bard-VL."""

    def __init__(
        self,
        sampler: Any,
        diffusion_config: Any,
        diffusion_states: BardVLDiffusionRequestStates,
        *,
        remasking_strategy: str,
        confidence_threshold: float,
    ) -> None:
        self.sampler = sampler
        self.sampling_states = sampler.sampling_states
        self.req_states = sampler.req_states
        self.penalties_state = SimpleNamespace(output_bin_counts=None)
        self.diffusion_states = diffusion_states
        self.canvas_length = (
            diffusion_config.canvas_length
            if diffusion_config is not None
            else diffusion_states.canvas_length
        )
        self.remasking_strategy = remasking_strategy
        if self.remasking_strategy not in {
            "low_confidence_static",
            "low_confidence_dynamic",
        }:
            raise ValueError(f"Unknown remasking strategy: {self.remasking_strategy}")
        self.confidence_threshold = confidence_threshold
        self._transfer_schedule = _get_num_transfer_tokens(
            self.canvas_length, diffusion_states.max_denoising_steps
        ).to(diffusion_states.device)

        max_num_reqs = diffusion_states.max_num_reqs
        device = diffusion_states.device
        self._sampled = torch.zeros(
            max_num_reqs, self.canvas_length, dtype=torch.int32, device=device
        )
        self._num_sampled = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
        self._decode_slots = UvaBackedTensor(max_num_reqs, dtype=torch.int64)
        self._decode_idx = UvaBackedTensor(max_num_reqs, dtype=torch.int64)
        self._num_logits = UvaBackedTensor(max_num_reqs, dtype=torch.int32)

    def add_request(self, req_idx: int, prompt_len: int, sampling_params: Any) -> None:
        if use_penalty(sampling_params):
            logger.warning_once(
                "Bard-VL diffusion decoding does not support "
                "repetition/frequency/presence penalties; ignoring them "
                "for this request."
            )
        self.sampling_states.add_request(req_idx, sampling_params)

    def apply_staged_writes(self) -> None:
        self.sampler.apply_staged_writes()

    def _finish_prefills(self, input_batch: Any, prefill_indices_np: np.ndarray) -> None:
        done_prefill_np = (
            input_batch.num_computed_prefill_tokens_np[prefill_indices_np]
            + input_batch.num_scheduled_tokens[prefill_indices_np]
            >= input_batch.prefill_len_np[prefill_indices_np]
        )
        slots_np = input_batch.idx_mapping_np[prefill_indices_np[done_prefill_np]]
        if len(slots_np) == 0:
            return
        states = self.diffusion_states
        states.init_canvas(slots_np)
        self.req_states.draft_tokens[slots_np, : self.canvas_length] = states.canvas[
            slots_np
        ]

    def _handle_prefill(self, input_batch: Any) -> SamplerOutput:
        num_reqs = input_batch.num_reqs
        self._finish_prefills(input_batch, np.arange(num_reqs))
        sampled = self._sampled[:num_reqs, :1]
        sampled.zero_()
        num_sampled = self._num_sampled[:num_reqs]
        num_sampled.zero_()
        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_sampled,
        )

    def _build_output(
        self,
        input_batch: Any,
        sampled: torch.Tensor,
        num_sampled: torch.Tensor,
        per_req_nlogits_np: np.ndarray,
        logprobs_tensors: LogprobsTensors | None = None,
    ) -> SamplerOutput:
        num_reqs = input_batch.num_reqs
        self._num_logits.np[:num_reqs] = per_req_nlogits_np
        self._num_logits.copy_to_uva()
        num_rejected = _compute_num_rejected(
            self._num_logits.gpu[:num_reqs],
            num_sampled,
            input_batch.query_start_loc[: num_reqs + 1],
        )
        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=logprobs_tensors,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )

    def _sample_tokens(
        self,
        logits: torch.Tensor,
        decode_slots: torch.Tensor,
        decode_slots_np: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_decode = decode_slots.shape[0]
        vocab_size = logits.shape[-1]
        flat_logits = logits.view(num_decode * self.canvas_length, vocab_size).float()
        expanded_slots = decode_slots.repeat_interleave(self.canvas_length)

        temperature = self.sampling_states.temperature.gpu[expanded_slots]
        greedy = temperature == 0
        scaled = flat_logits.clone()
        scaled = torch.where(
            greedy.unsqueeze(1),
            scaled,
            scaled / temperature.clamp(min=1e-10).unsqueeze(1),
        )
        top_k, top_p = self.sampling_states.get_top_k_top_p(
            expanded_slots, decode_slots_np
        )
        scaled = apply_top_k_top_p(scaled, top_k, top_p)

        probs = torch.softmax(scaled, dim=-1)
        sampled = torch.multinomial(probs, num_samples=1)
        argmax = scaled.argmax(dim=-1, keepdim=True)
        tokens = torch.where(greedy.unsqueeze(1), argmax, sampled)
        token_probs = probs.gather(-1, tokens)
        return (
            tokens.view(num_decode, self.canvas_length),
            token_probs.view(num_decode, self.canvas_length),
        )

    def __call__(
        self,
        logits: torch.Tensor,
        input_batch: Any,
        draft_logits: torch.Tensor | None = None,
    ) -> SamplerOutput:
        num_reqs = input_batch.num_reqs
        if input_batch.num_draft_tokens == 0:
            return self._handle_prefill(input_batch)

        states = self.diffusion_states
        slots_np = input_batch.idx_mapping_np[:num_reqs]
        per_req_nlogits_np = np.diff(input_batch.cu_num_logits_np[: num_reqs + 1])
        decode_indices_np = np.where(per_req_nlogits_np > 0)[0]
        prefill_indices_np = np.where(per_req_nlogits_np == 0)[0]
        if len(prefill_indices_np) > 0:
            self._finish_prefills(input_batch, prefill_indices_np)

        num_decode = len(decode_indices_np)
        decode_slots_np = slots_np[decode_indices_np]
        self._decode_slots.np[:num_decode] = decode_slots_np
        self._decode_idx.np[:num_decode] = decode_indices_np
        self._decode_slots.copy_to_uva()
        self._decode_idx.copy_to_uva()
        decode_slots = self._decode_slots.gpu[:num_decode]
        decode_idx = self._decode_idx.gpu[:num_decode]

        sampled = self._sampled[:num_reqs]
        sampled.zero_()
        num_sampled = self._num_sampled[:num_reqs]
        num_sampled.zero_()

        if num_decode == 0:
            return self._build_output(
                input_batch, sampled, num_sampled, per_req_nlogits_np
            )

        valid_canvas_len_np = per_req_nlogits_np[per_req_nlogits_np > 0]
        valid_canvas_len = async_copy_to_gpu(
            valid_canvas_len_np.astype(np.int64), device=logits.device
        )

        if valid_canvas_len_np.min() < self.canvas_length:
            ar = torch.arange(self.canvas_length, device=logits.device)
            starts = valid_canvas_len.cumsum(0) - valid_canvas_len
            valid = ar.unsqueeze(0) < valid_canvas_len.unsqueeze(1)
            src = (starts.unsqueeze(1) + ar.unsqueeze(0)).clamp_max(logits.shape[0] - 1)
            logits = logits[src.reshape(-1)] * valid.reshape(-1, 1).to(logits.dtype)

        is_commit = states.commit_next[decode_slots]

        if (~is_commit).any():
            sampled_tokens, token_probs = self._sample_tokens(
                logits, decode_slots, decode_slots_np
            )

            denoise_slots = decode_slots[~is_commit]
            denoise_local = (~is_commit).nonzero(as_tuple=True)[0]
            current_canvas = states.canvas[denoise_slots]
            effective_mask = current_canvas == states.mask_token_id
            step = states.step[denoise_slots].clamp(
                max=states.max_denoising_steps - 1
            )
            num_to_transfer = self._transfer_schedule[step.long()].to(torch.int32)
            transfer_mask = _select_transfer_mask(
                token_probs[denoise_local],
                effective_mask,
                num_to_transfer,
                self.confidence_threshold,
                self.remasking_strategy == "low_confidence_dynamic",
            )
            updated_canvas = torch.where(
                transfer_mask, sampled_tokens[denoise_local], current_canvas
            )
            states.canvas[denoise_slots] = updated_canvas
            states.step[denoise_slots] += 1
            converged = (
                (updated_canvas != states.mask_token_id).all(dim=1)
                | (states.step[denoise_slots] >= states.max_denoising_steps)
            )
            states.commit_next[denoise_slots] = converged

        if is_commit.any():
            commit_slots = decode_slots[is_commit]
            commit_idx = decode_idx[is_commit]
            committed = states.canvas[commit_slots].to(sampled.dtype)
            sampled[commit_idx] = committed
            commit_lens = valid_canvas_len[is_commit].to(num_sampled.dtype)
            num_sampled[commit_idx] = commit_lens
            states.init_canvas_gpu(commit_slots)

        self.req_states.draft_tokens[slots_np, : self.canvas_length] = states.canvas[
            slots_np
        ]

        return self._build_output(input_batch, sampled, num_sampled, per_req_nlogits_np)


class BardVLProcessingInfo(Qwen3VLProcessingInfo):
    def get_hf_config(self):
        return self.ctx.get_hf_config(BardVLConfig)

    def get_hf_processor(self, **kwargs: object) -> AutoProcessor:
        return self.ctx.get_hf_processor(**kwargs)


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=BardVLProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class BardVLForConditionalGeneration(Qwen3VLForConditionalGeneration):
    @staticmethod
    def get_model_state_cls():
        return BardVLModelState
