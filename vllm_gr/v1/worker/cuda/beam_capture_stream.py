# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Process-owned CUDA streams dedicated to Beam Decode graph capture."""

from __future__ import annotations

import weakref
from collections import Counter, deque
from collections.abc import Callable
from threading import Lock
from typing import TYPE_CHECKING

import torch

from vllm_gr.platforms import get_vendor_platform

if TYPE_CHECKING:
    from .beam_decode_graph import BeamDecodeGraphSignature


class BeamDecodeCaptureUnsupported(RuntimeError):
    """A recoverable refusal. Only a successful tracked retirement proves a fence."""

    retired = False

    def prepare_fallback(
        self, device: torch.device, discard: Callable[[], None] | None = None
    ) -> None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Decode capture did not leave capture mode") from self
        if not self.retired:
            # Refusal before acquisition and untracked streams still need a health check.
            torch.accelerator.synchronize(device)
            if discard is not None:
                discard()


class BeamDecodeStreamUnavailable(BeamDecodeCaptureUnsupported):
    """No stream for this signature. Do not permanently disable the entire batch."""


class CaptureStreamPool:
    """Keep native handles valid until CUDA context teardown.

    PyTorch can synchronize the original stream when unmapping expandable
    segments long after graph reset. ExternalStream does not destroy its
    handle. Never call cudaStreamDestroy, even on engine shutdown.
    """

    # Allow multiple widths and prefix buckets across all eight batch sizes.
    # Count quarantined handles against the same per-device safety limit.
    LIMIT = 64
    # Allow one retry with fresh buffers. Never reset this budget on worker
    # replacement: the corresponding native handles stay quarantined too.
    MAX_UNPUBLISHED = 2

    def __init__(self) -> None:
        self._lock = Lock()
        self._idle: list[torch.cuda.Stream] = []
        self._abandoned: deque[tuple[torch.cuda.Stream, torch.cuda.CUDAGraph]] = deque()
        self._created = 0
        self._unpublished: Counter[BeamDecodeGraphSignature] = Counter()

    def watch(
        self, owner: object, stream: torch.cuda.Stream, graph: torch.cuda.CUDAGraph
    ) -> weakref.finalize:
        # Unclosed workers can be collected on an arbitrary thread. Only
        # enqueue there, keeping the native graph alive until a safe reset.
        cleanup = weakref.finalize(owner, self._abandoned.append, (stream, graph))
        cleanup.atexit = False
        return cleanup

    def quarantine(self, signature: BeamDecodeGraphSignature) -> None:
        # Only count handles lost to an unpublished capture. No graph, stream
        # or exception is retained here. The number of keys is bounded by LIMIT.
        with self._lock:
            self._unpublished[signature] += 1

    def can_retry(self, signature: BeamDecodeGraphSignature) -> bool:
        """Device capacity can return. An exhausted signature stays blocked."""
        with self._lock:
            return self._unpublished[signature] < self.MAX_UNPUBLISHED and bool(
                self._idle or self._abandoned or self._created < self.LIMIT
            )

    def acquire(
        self, device: torch.device, signature: BeamDecodeGraphSignature | None = None
    ) -> torch.cuda.Stream:
        with self._lock:
            if signature is not None and self._unpublished[signature] >= self.MAX_UNPUBLISHED:
                raise BeamDecodeStreamUnavailable(
                    f"Beam Decode unpublished capture limit reached for {signature} on {device}"
                )
            pending = len(self._abandoned)
            if pending:
                torch.accelerator.synchronize(device)
                # A GC callback may enqueue more work during the fence.
                for _ in range(pending):
                    stream, graph = self._abandoned.popleft()
                    graph.reset()
                    self._idle.append(stream)
            if self._idle:
                return self._idle.pop()
            if self._created >= self.LIMIT:
                raise BeamDecodeStreamUnavailable(
                    f"Beam Decode capture stream limit ({self.LIMIT}) reached on {device}"
                )
            # torch.cuda.Stream() can alias a live Prefill graph after the
            # shared stream pool wraps. Use vLLM's native nonblocking stream.
            from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

            assert device.index is not None
            with torch.accelerator.device_index(device.index):
                handle = CudaRTLibrary().cudaStreamCreateWithFlags(1)
                self._created += 1
                return torch.cuda.ExternalStream(handle, device=device)

    def release(self, stream: torch.cuda.Stream) -> None:
        with self._lock:
            self._idle.append(stream)


_pools: dict[torch.device, CaptureStreamPool] = {}
_lock = Lock()


def capture_stream_pool(device: torch.device) -> CaptureStreamPool | None:
    """Use the concrete current stream's device, including its ordinal."""
    # ROCm shares the CUDA-placement worker but has no CUDA runtime handles.
    if not get_vendor_platform().is_cuda():
        return None
    with _lock:
        if device not in _pools:
            _pools[device] = CaptureStreamPool()
        return _pools[device]
