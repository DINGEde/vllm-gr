# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Real Beam graph captures survive retirement while outputs remain alive."""

import gc
import weakref
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from vllm.v1.worker.workspace import WorkspaceManager

from tests.helpers.gr_config import update_worker_config
from tests.kernels.beam_stage_test_utils import (
    admission_worker,
    dispatch,
    install_decode_model,
    metadata,
)
from vllm_gr.config.models import DeploymentOptions
from vllm_gr.v1.beam.dispatch import GRStageKind
from vllm_gr.v1.worker.cuda import beam_capture_stream
from vllm_gr.v1.worker.cuda.beam_capture_stream import (
    BeamDecodeCaptureUnsupported,
    CaptureStreamPool,
)
from vllm_gr.v1.worker.cuda.beam_decode_graph import (
    BeamDecodeGraph,
    BeamDecodeGraphSignature,
)
from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import get_stage_runner
from vllm_gr.v1.worker.cuda.gpu_dynamic_beam import discard_dynamic_graphs
from vllm_gr.v1.worker.cuda.stage_capture import _capture_batch
from vllm_gr.v1.worker.cuda.v2.gpu_beam_stage_runner_v2 import CudaStageHooksV2
from vllm_gr.v1.worker.cuda.v2.gpu_model_runner_v2_resources import (
    capture_multibatch_forward,
    close_v2_runtime,
    get_v2_runtime,
)

pytestmark = [
    pytest.mark.gpu_test,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
]


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.skipif(torch.version.hip is not None, reason="requires native CUDA streams")  # type: ignore[misc]
@torch.inference_mode()  # type: ignore[misc]
def test_decode_recapture_never_borrows_a_pytorch_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(beam_capture_stream, "_pools", {})
    captured: list[int] = []
    worker = admission_worker(max_rows=32)
    worker.model_config.enforce_eager = False
    update_worker_config(worker, beam_graph_enabled=True)
    update_worker_config(worker, beam_worker_decision=True)
    update_worker_config(worker, deployment=DeploymentOptions(beam_batch_sizes=(1,)))
    worker.vllm_config.scheduler_config = SimpleNamespace(async_scheduling=True, max_num_seqs=8)
    weights = torch.ones((4, 4), device=worker.device)

    def forward(ids: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        if torch.cuda.is_current_stream_capturing():
            captured.append(torch.cuda.current_stream().cuda_stream)
        return weights @ (ids + pos)[:, None].float()

    install_decode_model(worker, forward)
    shared = {torch.cuda.Stream(device=worker.device).cuda_stream for _ in range(64)}
    handles: set[int] = set()
    for _ in range(36):
        assert (
            _capture_batch(worker, 1, hooks_type=CudaStageHooksV2, allow_eager_fallback=False)
            is None
        )
        graph = worker._beam_decode_graph
        handle = graph._streams[graph.signature].cuda_stream
        assert captured == [handle]
        captured.clear()
        handles.add(handle)
        assert handles.isdisjoint(shared)
        owner = worker._gr_gpu_stage_runner
        owner.input_ids.fill_(3)
        owner.positions.fill_(10)
        torch.testing.assert_close(graph.replay(), torch.full((4, 1), 52.0, device=worker.device))
        graph.clear()
        torch.accelerator.empty_cache()
    assert len(handles) == 1


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.skipif(torch.version.hip is not None, reason="requires native CUDA streams")  # type: ignore[misc]
def test_stream_limit_refuses_capture_without_aliasing(monkeypatch: pytest.MonkeyPatch) -> None:
    device = torch.cuda.current_stream().device
    pool = CaptureStreamPool()
    monkeypatch.setattr(CaptureStreamPool, "LIMIT", 1)
    side = pool.acquire(device)
    with pytest.raises(BeamDecodeCaptureUnsupported, match="stream limit"):
        pool.acquire(device)
    pool.release(side)
    assert pool.acquire(device) is side


def _stream_worker() -> Any:
    gc.collect()
    worker = admission_worker(max_rows=32)
    worker.model_config.enforce_eager = False
    update_worker_config(worker, beam_graph_enabled=True)
    update_worker_config(worker, beam_worker_decision=True)
    update_worker_config(worker, deployment=DeploymentOptions(beam_batch_sizes=(1, 2)))
    worker.vllm_config.scheduler_config = SimpleNamespace(async_scheduling=True, max_num_seqs=8)
    install_decode_model(worker, lambda ids, pos: (ids + pos)[:, None].to(torch.float16))
    return worker


def _serve(worker: Any, batch: int, *, replay: bool, bucket: int = 0) -> None:
    ids = ("session-0",) + tuple(f"member-{i}" for i in range(1, batch))
    m = replace(
        metadata(),
        request_ids=ids,
        num_prompt_tokens=7 * batch,
        num_prompt_tokens_by_request=(7,) * batch,
    )
    scheduled = dispatch(m)
    scheduled.num_scheduled_tokens = dict.fromkeys(ids, 7)
    owner = get_stage_runner(worker, scheduled, hooks_type=CudaStageHooksV2)
    decode = replace(
        m, kind=GRStageKind.DECODE, stage_index=1, decode_step=0, kv_blocks=((1,),) * batch
    )
    owner.prepared = owner.prepare_cpu(decode, 0)
    owner._bind_attention(decode)
    if bucket:
        owner.metadata.prefix_length_bucket = bucket
    owner.input_ids.fill_(3)
    owner.positions.fill_(10)
    spy = worker._beam_decode_graph.replay
    before = spy.call_count
    result = owner.hooks.decode_logits(owner)
    assert spy.call_count - before == int(replay)
    torch.testing.assert_close(result[:, 0], torch.full_like(result[:, 0], 13))
    done = torch.Event()
    done.record()
    owner.release(owner.binding, consumer_done=done)
    assert owner.closed and not worker._beam_sessions


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.skipif(torch.version.hip is not None, reason="requires native CUDA streams")  # type: ignore[misc]
@pytest.mark.parametrize("prefix_first", [False, True])  # type: ignore[misc]
@torch.inference_mode()  # type: ignore[misc]
def test_refused_startup_stream_preserves_scratch_and_other_buckets(
    monkeypatch: pytest.MonkeyPatch, prefix_first: bool
) -> None:
    worker = _stream_worker()
    pool = CaptureStreamPool()
    monkeypatch.setattr(beam_capture_stream, "_pools", {worker.device: pool})
    blocked = BeamDecodeGraphSignature(2, 4, 8)
    for _ in range(pool.MAX_UNPUBLISHED):
        pool.acquire(worker.device, blocked)
        pool.quarantine(blocked)

    # Decode only. No native or Prefill graph preallocates this workspace.
    workspace = WorkspaceManager(worker.device)
    captured: list[torch.Tensor] = []

    def model(ids: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        (scratch,) = workspace.get_simultaneous(((ids.numel(), 128), torch.float16))
        if torch.cuda.is_current_stream_capturing():
            captured.append(scratch)
        scratch[:, 0].copy_(ids + pos)
        return scratch[:, :1].clone()

    install_decode_model(worker, model)
    assert capture_multibatch_forward(worker)
    graph = worker._beam_decode_graph
    monkeypatch.setattr(graph, "replay", Mock(wraps=graph.replay))
    assert len(captured) == 1 and graph.select(1, 4).ready
    created = pool._created
    if prefix_first:
        _serve(worker, 2, replay=True, bucket=8192)
    _serve(worker, 2, replay=False)
    # Never replay B1 until we have ruled out a dangling workspace pointer.
    (live,) = workspace.get_simultaneous(((8, 128), torch.float16))
    assert captured[0].data_ptr() == live.data_ptr()
    _serve(worker, 1, replay=True)
    _serve(worker, 2, replay=True, bucket=8192)
    _serve(worker, 2, replay=False)
    assert pool._created == created + 1 and len(captured) == 2
    assert blocked not in graph._streams and graph.select(2, 4, 8192).ready
    close_v2_runtime(worker)


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.skipif(torch.version.hip is not None, reason="requires native CUDA streams")  # type: ignore[misc]
@torch.inference_mode()  # type: ignore[misc]
def test_full_pool_skips_first_prefix_capture_without_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    worker = _stream_worker()
    pool = CaptureStreamPool()
    monkeypatch.setattr(beam_capture_stream, "_pools", {worker.device: pool})
    monkeypatch.setattr(pool, "LIMIT", 3)
    busy = pool.acquire(worker.device)
    assert capture_multibatch_forward(worker)
    graph = worker._beam_decode_graph
    monkeypatch.setattr(graph, "replay", Mock(wraps=graph.replay))
    with monkeypatch.context() as patch:
        acquire = Mock(wraps=pool.acquire)
        sync = Mock(wraps=torch.accelerator.synchronize)
        patch.setattr(pool, "acquire", acquire)
        patch.setattr(torch.accelerator, "synchronize", sync)
        _serve(worker, 1, replay=False, bucket=8192)
        _serve(worker, 1, replay=False, bucket=8192)
        sync.assert_not_called()
        acquire.assert_not_called()
        assert not get_v2_runtime(worker).runtime_failures
    pool.release(busy)
    _serve(worker, 1, replay=True, bucket=8192)
    _serve(worker, 1, replay=True)
    close_v2_runtime(worker)


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.skipif(torch.version.hip is not None, reason="requires native CUDA streams")  # type: ignore[misc]
@pytest.mark.parametrize("held", [0, 1, 2])  # type: ignore[misc]
@torch.inference_mode()  # type: ignore[misc]
def test_stream_capacity_recovers_after_adapter_rebuild(
    monkeypatch: pytest.MonkeyPatch, held: int
) -> None:
    worker = _stream_worker()
    pool = CaptureStreamPool()
    monkeypatch.setattr(beam_capture_stream, "_pools", {worker.device: pool})
    monkeypatch.setattr(pool, "LIMIT", 2)
    busy = [pool.acquire(worker.device) for _ in range(held)]
    assert capture_multibatch_forward(worker) == (held < 2)
    graph = worker._beam_decode_graph
    monkeypatch.setattr(graph, "replay", Mock(wraps=graph.replay))
    runtime = get_v2_runtime(worker)
    if not held:
        # Runtime-only miss. B1 must remain replayable when B2 is refused.
        discard_dynamic_graphs(worker, worker._beam_context)
        busy.append(pool.acquire(worker.device))
    # Startup captures B2 first. After invalidation, runtime follows request order.
    first, second = (2, 1) if held else (1, 2)
    _serve(worker, first, replay=held < 2)
    _serve(worker, second, replay=False)
    _serve(worker, first, replay=held < 2)
    if not held:
        assert len(runtime.runtime_failures) == 1
    for side in busy:
        pool.release(side)
    discard_dynamic_graphs(worker, worker._beam_context)
    assert len(pool._idle) == 2
    _serve(worker, 2, replay=True)
    _serve(worker, 1, replay=True)
    assert not runtime.capture_failed and not runtime.startup_failures
    assert not runtime.runtime_failures and runtime.capture_error is None
    close_v2_runtime(worker)


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.parametrize("held", [0, 1, 2])  # type: ignore[misc]
@pytest.mark.skipif(torch.version.hip is not None, reason="requires native CUDA streams")  # type: ignore[misc]
@torch.inference_mode()  # type: ignore[misc]
def test_returned_stream_retries_without_invalidating_survivors(
    monkeypatch: pytest.MonkeyPatch, held: int
) -> None:
    worker = _stream_worker()
    pool = CaptureStreamPool()
    monkeypatch.setattr(beam_capture_stream, "_pools", {worker.device: pool})
    monkeypatch.setattr(pool, "LIMIT", 2)
    busy = [pool.acquire(worker.device) for _ in range(held)]
    assert capture_multibatch_forward(worker) == (held < 2)
    graph = worker._beam_decode_graph
    monkeypatch.setattr(graph, "replay", Mock(wraps=graph.replay))
    runtime = get_v2_runtime(worker)
    if not held:
        discard_dynamic_graphs(worker, worker._beam_context)
        busy.append(pool.acquire(worker.device))
    _serve(worker, 2, replay=held < 2)
    _serve(worker, 1, replay=False)
    survivors = dict(graph._streams)
    assert len(survivors) == int(held < 2)
    for stream in busy:
        pool.release(stream)
    # No explicit discard or worker replacement after capacity returns.
    _serve(worker, 1, replay=True)
    _serve(worker, 2, replay=True)
    assert all(graph._streams[k] is stream for k, stream in survivors.items())
    assert not runtime.capture_failed and not runtime.startup_shape_failures
    assert not runtime.runtime_failures and not runtime.deferred_widths
    assert len(graph._streams) == 2
    close_v2_runtime(worker)


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.skipif(torch.version.hip is not None, reason="requires native CUDA streams")  # type: ignore[misc]
@torch.inference_mode()  # type: ignore[misc]
def test_unpublished_capture_budget_survives_adapter_and_worker_replacement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = _stream_worker()
    pool = CaptureStreamPool()
    monkeypatch.setattr(beam_capture_stream, "_pools", {worker.device: pool})
    original = CudaStageHooksV2.forward_hidden
    failed: set[int] = set()

    def forward(self: Any, ids: Any, pos: Any, attn: Any, slots: Any, capture: bool) -> Any:
        handle = torch.cuda.current_stream().cuda_stream
        assert handle not in failed
        if capture and ids.numel() == 8:
            failed.add(handle)
            raise RuntimeError("operation not permitted when stream is capturing")
        return original(self, ids, pos, attn, slots, capture)

    assert capture_multibatch_forward(worker)
    monkeypatch.setattr(CudaStageHooksV2, "forward_hidden", forward)
    graph = worker._beam_decode_graph
    monkeypatch.setattr(graph, "replay", Mock(wraps=graph.replay))
    for _ in range(pool.LIMIT + 1):
        discard_dynamic_graphs(worker, worker._beam_context)
        _serve(worker, 2, replay=False)
        discard_dynamic_graphs(worker, worker._beam_context)
        _serve(worker, 1, replay=True)
    close_v2_runtime(worker)
    assert len(failed) == 2
    replacement = _stream_worker()
    assert capture_multibatch_forward(replacement)
    graph = replacement._beam_decode_graph
    monkeypatch.setattr(graph, "replay", Mock(wraps=graph.replay))
    _serve(replacement, 1, replay=True)
    _serve(replacement, 2, replay=False)
    assert len(failed) == 2
    close_v2_runtime(replacement)
    assert pool._created == len(pool._idle) + len(failed)


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.parametrize("retirement", ["clear", "discard"])  # type: ignore[misc]
@torch.inference_mode()  # type: ignore[misc]
def test_recapture_after_last_graph_retired_with_live_output(
    monkeypatch: pytest.MonkeyPatch, retirement: str
) -> None:
    gc.collect()
    worker = admission_worker(max_rows=32)
    worker.model_config.enforce_eager = False
    update_worker_config(worker, beam_graph_enabled=True)
    update_worker_config(worker, beam_worker_decision=True)
    update_worker_config(worker, deployment=DeploymentOptions(beam_batch_sizes=(1,)))

    worker.vllm_config.scheduler_config = SimpleNamespace(async_scheduling=True, max_num_seqs=8)
    install_decode_model(worker, lambda ids, pos: (ids + pos)[:, None].to(torch.float16))

    # The vLLM entry stores weak output references. Preserve the actual tensor
    # returned from capture to keep its old pool allocation alive.
    retained: list[torch.Tensor] = []
    original = BeamDecodeGraph.model_forward

    def retain_capture_output(graph: BeamDecodeGraph, *args: Any, **kwargs: Any) -> Any:
        result = original(graph, *args, **kwargs)
        if graph.capturing and isinstance(result, torch.Tensor):
            retained.append(result)
        return result

    monkeypatch.setattr(BeamDecodeGraph, "model_forward", retain_capture_output)
    assert capture_multibatch_forward(worker)
    graph = worker._beam_decode_graph
    assert graph.ready and retained
    previous = graph.wrapper.concrete_cudagraph_entries[graph.descriptor].cudagraph
    old_graph = weakref.ref(previous)
    del previous
    if retirement == "clear":
        graph.clear()
    else:
        graph.discard_geometry(1, 4)
    gc.collect()
    assert old_graph() is None
    assert retained[0].numel() > 0

    assert (
        _capture_batch(worker, 1, hooks_type=CudaStageHooksV2, allow_eager_fallback=False) is None
    )
    assert worker._beam_decode_graph is graph
    assert graph.select(1, 4).ready
    owner = worker._gr_gpu_stage_runner
    owner.input_ids.fill_(3)
    owner.positions.fill_(10)
    torch.testing.assert_close(
        graph.replay(), torch.full((4, 1), 13, dtype=torch.float16, device="cuda")
    )


@pytest.mark.l2  # type: ignore[misc]
@torch.inference_mode()  # type: ignore[misc]
def test_recapture_preserves_other_live_geometry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gc.collect()
    worker = admission_worker(max_rows=32)
    worker.model_config.enforce_eager = False
    update_worker_config(worker, beam_graph_enabled=True)
    update_worker_config(worker, beam_worker_decision=True)
    update_worker_config(worker, deployment=DeploymentOptions(beam_batch_sizes=(1, 2)))

    worker.vllm_config.scheduler_config = SimpleNamespace(async_scheduling=True, max_num_seqs=8)
    install_decode_model(worker, lambda ids, pos: (ids + pos)[:, None].to(torch.float16))

    retained: list[torch.Tensor] = []
    original = BeamDecodeGraph.model_forward

    def retain_capture_output(graph: BeamDecodeGraph, *args: Any, **kwargs: Any) -> Any:
        result = original(graph, *args, **kwargs)
        if graph.capturing and isinstance(result, torch.Tensor):
            retained.append(result)
        return result

    monkeypatch.setattr(BeamDecodeGraph, "model_forward", retain_capture_output)
    assert capture_multibatch_forward(worker)
    graph = worker._beam_decode_graph
    assert len(retained) == 2
    pool = graph.wrapper.graph_pool
    graph.discard_geometry(1, 4)
    assert graph.select(2, 4).ready
    survivor = weakref.ref(graph.wrapper.concrete_cudagraph_entries[graph.descriptor].cudagraph)
    assert (
        _capture_batch(worker, 1, hooks_type=CudaStageHooksV2, allow_eager_fallback=False) is None
    )
    assert graph.wrapper.graph_pool == pool
    assert survivor() is not None
    owner = worker._gr_gpu_stage_runner
    owner.inputs.input_ids.fill_(3)
    owner.inputs.positions.fill_(10)
    torch.testing.assert_close(
        graph.select(2, 4).replay(),
        torch.full((8, 1), 13, dtype=torch.float16, device="cuda"),
    )

    graph.discard_geometry(1, 4)
    graph.discard_geometry(2, 4)
    gc.collect()
    assert survivor() is None
    assert (
        _capture_batch(worker, 1, hooks_type=CudaStageHooksV2, allow_eager_fallback=False) is None
    )
    assert graph.select(1, 4).ready
    assert graph.wrapper.graph_pool != pool
    owner = worker._gr_gpu_stage_runner
    owner.input_ids.fill_(3)
    owner.positions.fill_(10)
    torch.testing.assert_close(
        graph.replay(), torch.full((4, 1), 13, dtype=torch.float16, device="cuda")
    )
