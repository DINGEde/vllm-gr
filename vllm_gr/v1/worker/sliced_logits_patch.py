# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Runtime installer for sliced-vocabulary logits projection."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from vllm.logger import init_logger

from vllm_gr.ops.sliced_logits import (
    compute_sliced_logits,
)

logger = init_logger(__name__)

_SLICED_LOGITS_PATCHED = False
_GR_VOCAB_SLICE_ACTIVE = ContextVar("gr_vocab_slice_active", default=False)


@contextmanager
def gr_vocab_slice() -> Iterator[None]:
    """Apply a configured CUDA vocabulary window during GR projection only."""
    token = _GR_VOCAB_SLICE_ACTIVE.set(True)
    try:
        yield
    finally:
        _GR_VOCAB_SLICE_ACTIVE.reset(token)


def apply_sliced_logits_patch() -> bool:
    """Install sliced-logits hooks and report whether this call applied them."""
    global _SLICED_LOGITS_PATCHED

    if _SLICED_LOGITS_PATCHED:
        return False

    try:
        from vllm.model_executor.layers.logits_processor import LogitsProcessor

        original_get_logits = LogitsProcessor._get_logits

        def patched_get_logits(self, hidden_states, lm_head, embedding_bias, skip_gather=False):
            window = getattr(self, "_gr_vocab_slice", None)
            if not _GR_VOCAB_SLICE_ACTIVE.get() or window is None:
                return original_get_logits(
                    self, hidden_states, lm_head, embedding_bias, skip_gather
                )
            return compute_sliced_logits(
                hidden_states,
                lm_head,
                embedding_bias,
                offset=window[0],
                slice_size=window[1],
                logits_processor=self,
                orig_get_logits=original_get_logits,
                skip_gather=skip_gather,
            )

        LogitsProcessor._get_logits = patched_get_logits

        _SLICED_LOGITS_PATCHED = True
        logger.info("vllm_gr: Patched LogitsProcessor._get_logits for sliced vocabulary projection")
        return True
    except Exception as exc:
        logger.debug("vllm_gr: Skipping sliced-logits patch: %s", exc)
        return False
