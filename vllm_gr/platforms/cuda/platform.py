# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CUDA platform extensions for GR."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, cast

import torch
from vllm.config.compilation import CompilationMode
from vllm.logger import init_logger
from vllm.platforms.cuda import CudaPlatform, CudaPlatformBase

from .. import cuda_platform_plugin
from ..interface import BeamAttentionExecution, GRPlatform

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_gr.constraints.backend import ConstraintBackend
    from vllm_gr.constraints.table import ConstraintTable
    from vllm_gr.v1.worker.prefill_graph_common import BasePrefillGraphRunner

logger = init_logger(__name__)


class CudaGRPlatform(GRPlatform, CudaPlatform):
    native_platform_type = CudaPlatformBase
    backend_id = "cuda"
    beam_attention_layout = "cuda"
    canonical_constraint_backend = "cuda"
    default_worker_decision = True
    supports_unconstrained = True
    supports_dynamic_width = True
    supports_online_trie_reload = True

    def get_gr_worker_cls(self) -> str:
        return "vllm_gr.v1.worker.cuda.worker.CudaGRWorker"

    def check_and_update_gr_config(self, config: VllmConfig) -> None:
        from dataclasses import asdict

        from vllm_gr.config import ConstraintMode, GRAttentionBackend, GRConfig

        from .config import validate_cuda_options

        gr = GRConfig.from_vllm_config(config)
        validate_cuda_options(asdict(gr))
        compilation = getattr(config, "compilation_config", None)
        model = getattr(config, "model_config", None)
        if (
            gr.beam_max_width is not None
            and model is not None
            and compilation is not None
            and gr.attention_backend is GRAttentionBackend.CUSTOM
            and gr.constraint_config.mode is ConstraintMode.TABLE
            and model.dtype == torch.bfloat16
            and model.hf_text_config.model_type == "qwen3"
            and model.quantization is None
            and compilation.mode is CompilationMode.VLLM_COMPILE
            and compilation.backend == "inductor"
        ):
            # Keep eager BF16 rounding boundaries in the compiled backbone. Use
            # FP32 projection output so close constrained logits retain their order.
            compilation.inductor_compile_config.setdefault("emulate_precision_casts", True)
            if getattr(model.hf_config, "head_dtype", None) is None:
                model.hf_config.head_dtype = "float32"
        if (
            gr.beam_max_width is not None
            and model is not None
            and compilation is not None
            and gr.attention_backend is GRAttentionBackend.CUSTOM
            and gr.deployment.prefill_graph_enabled
            and not config.model_config.enforce_eager
            and compilation.cudagraph_mode.has_full_cudagraphs()
            and config.cache_config.enable_extensible_kv_cache
            and any(
                1 < size <= config.scheduler_config.max_num_seqs
                for size in gr.deployment.beam_batch_sizes
            )
        ):
            # vLLM 0.34.0 can fail when a multi-request GR Prefill graph
            # captured with extensible KV is replayed after cache sizing.
            config.cache_config.enable_extensible_kv_cache = False
            logger.warning(
                "Using the fixed CUDA KV cache for multi-request GR Prefill FULL graphs "
                "to avoid a replay failure with vLLM 0.34.0."
            )

    def check_environment(self) -> dict[str, str]:
        from ..compat import check_vllm_runtime

        if cuda_platform_plugin() is None:
            raise RuntimeError("CUDA integration requires the native CUDA platform")

        report = check_vllm_runtime()
        report["platform"] = "cuda"
        return report

    def get_attention_execution(self) -> BeamAttentionExecution:
        return cast(
            BeamAttentionExecution,
            import_module("vllm_gr.v1.attention.backends.beam_attn_gpu"),
        )

    def validate_constraint_backend(
        self,
        *,
        device: torch.device,
        dtype: torch.dtype,
        max_rows: int,
        max_top_k: int,
    ) -> None:
        import torch

        from vllm_gr.ops.cuda.rec_constrained_topk import MAX_TOP_K

        if max_top_k > MAX_TOP_K:
            raise ValueError(f"CUDA constraint max_top_k must be <= {MAX_TOP_K}, got {max_top_k}")
        if dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(f"CUDA constraint logits must be fp16/bf16, got {dtype}")
        if device.type != "cuda":
            raise RuntimeError(f"CUDA constraint backend requires a CUDA device, got {device}")

    def create_constraint_backend(
        self,
        table: ConstraintTable,
        *,
        device: torch.device,
        dtype: torch.dtype,
        max_rows: int,
        max_top_k: int,
    ) -> ConstraintBackend:
        from vllm_gr.constraints.cuda_loader import create_cuda_constraint_backend

        return create_cuda_constraint_backend(
            table, device=device, dtype=dtype, max_rows=max_rows, max_top_k=max_top_k
        )

    def release_accelerator_memory(self) -> None:
        import torch

        from vllm_gr.logger import init_logger

        logger = init_logger(__name__)
        try:
            if not torch.cuda.is_available():
                return
        except Exception:
            logger.debug("CUDA availability probe failed during cleanup", exc_info=True)
            return
        for name in ("synchronize", "empty_cache", "ipc_collect"):
            try:
                getattr(torch.cuda, name)()
            except Exception:
                logger.debug("CUDA %s failed during cleanup", name, exc_info=True)

    def get_prefill_graph_runner_class(self) -> type[BasePrefillGraphRunner]:
        from vllm_gr.v1.worker.cuda.v1.gpu_prefill_graph_runner import (
            GPUPrefillGraphRunner,
        )

        return GPUPrefillGraphRunner
