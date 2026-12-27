# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import gc
import weakref
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, call

import pytest
from vllm.config import CUDAGraphMode
from vllm.model_executor.offloader import get_offloader

from vllm_gr.v1.worker.cuda import beam_decode_graph as shared
from vllm_gr.v1.worker.cuda.beam_capture_stream import CaptureStreamPool
from vllm_gr.v1.worker.cuda.v2.gpu_model_runner_v2_resources import (
    V2RuntimeState,
    get_v2_runtime,
)


def test_equal_token_counts_do_not_alias_different_beam_geometries() -> None:
    graph = object.__new__(shared.BeamDecodeGraph)
    graph.wrapper = SimpleNamespace(concrete_cudagraph_entries={})
    graph._registries = {}
    graph.select(2, 4)
    descriptor = graph.descriptor
    captured = object()
    graph.wrapper.concrete_cudagraph_entries[descriptor] = captured
    graph.select(4, 2)
    assert graph.descriptor == descriptor
    assert not graph.wrapper.concrete_cudagraph_entries
    graph.select(2, 4)
    assert graph.wrapper.concrete_cudagraph_entries[descriptor] is captured


@pytest.mark.parametrize("mode", [CUDAGraphMode.FULL, CUDAGraphMode.NONE])  # type: ignore[misc]
@pytest.mark.parametrize("is_beam", [False, True])  # type: ignore[misc]
def test_only_beam_full_uses_beam_registry(
    monkeypatch: pytest.MonkeyPatch, mode: CUDAGraphMode, is_beam: bool
) -> None:
    graph = SimpleNamespace(
        original_model=Mock(return_value="native"), model_forward=Mock(return_value="beam")
    )
    context = SimpleNamespace(
        cudagraph_runtime_mode=mode,
        attn_metadata={"layer": SimpleNamespace(is_beam_decode=is_beam)},
    )
    monkeypatch.setattr(shared, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(shared, "get_forward_context", lambda: context)
    model = object.__new__(shared._BeamDecodeModel)
    model.graph = graph
    expected_beam = is_beam and mode is CUDAGraphMode.FULL
    assert model(input_ids="fixed") == ("beam" if expected_beam else "native")
    assert graph.model_forward.call_count == int(expected_beam)
    assert graph.original_model.call_count == int(not expected_beam)


def test_context_replacement_fails_before_graph_launch() -> None:
    graph = object.__new__(shared.BeamDecodeGraph)
    graph.context = object()
    graph.signature = shared.BeamDecodeGraphSignature(1, 1, 1)
    graph._bindings = {graph.signature: (graph.context, None, None)}
    graph.worker = SimpleNamespace(_beam_context=object())
    with pytest.raises(RuntimeError, match="context changed"):
        graph.replay()


@pytest.mark.parametrize(  # type: ignore[misc]
    "installed,replacement,message",
    [
        (False, None, None),
        (True, None, None),
        (False, "inputs", "input storage changed"),
        (False, "_gr_v2_runtime", "runtime generation changed"),
        (False, "model", "model changed"),
    ],
)
def test_replay_checks_captured_storage_and_model_before_launch(
    installed: bool, replacement: str | None, message: str | None
) -> None:
    from vllm_gr.v1.worker.cuda.v2.gpu_model_runner_v2_resources import (
        V2BeamDecodeGraph,
    )

    graph = object.__new__(V2BeamDecodeGraph)
    graph.context, graph.input_buffers, graph.original_model = object(), object(), object()
    graph.signature = shared.BeamDecodeGraphSignature(2, 4, 8)
    graph.descriptor = object()
    graph._bindings = {graph.signature: (graph.context, None, None)}
    entry = SimpleNamespace(cudagraph=Mock(), output=object())
    graph.wrapper = SimpleNamespace(concrete_cudagraph_entries={graph.descriptor: entry})
    graph.worker = SimpleNamespace(
        _beam_context=graph.context,
        _gr_v2_runtime=V2RuntimeState(inputs=graph.input_buffers),
        model=graph.wrapper if installed else graph.original_model,
    )
    graph.runtime = get_v2_runtime(graph.worker)
    if replacement is not None:
        setattr(graph.runtime if replacement == "inputs" else graph.worker, replacement, object())
        with pytest.raises(RuntimeError, match=message):
            graph.replay()
        entry.cudagraph.replay.assert_not_called()
    else:
        assert graph.replay() is entry.output
        entry.cudagraph.replay.assert_called_once_with()


def test_install_is_idempotent_and_uninstall_is_idempotent() -> None:
    original = object()
    wrapper = object()
    graph = object.__new__(shared.BeamDecodeGraph)
    graph.original_model = original
    graph.wrapper = wrapper
    graph.installed = False
    graph.worker = SimpleNamespace(model=original)

    graph.install()
    graph.install()  # no-op
    assert graph.worker.model is wrapper
    assert graph.installed

    graph.uninstall()
    graph.uninstall()  # no-op
    assert graph.worker.model is original
    assert not graph.installed


def test_install_conflicts_with_foreign_model_owner() -> None:
    original = object()
    wrapper = object()
    foreign = object()
    graph = object.__new__(shared.BeamDecodeGraph)
    graph.original_model = original
    graph.wrapper = wrapper
    graph.installed = False
    graph.worker = SimpleNamespace(model=foreign)

    with pytest.raises(RuntimeError, match="foreign model owner"):
        graph.install()


@pytest.fixture  # type: ignore[misc]
def capture_graph(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Mock]:
    graph = object.__new__(shared.BeamDecodeGraph)
    graph.width = 4
    graph.signature = shared.BeamDecodeGraphSignature(1, 4, 4)
    graph._bindings = {}
    graph._streams = {}
    graph._cleanup = {}
    graph._registries = {}
    graph.capture_inputs = None
    graph.capture_attention = None
    graph.descriptor = object()
    graph.original_model = object()
    graph.worker = SimpleNamespace(
        model=graph.original_model, _beam_context=object(), device="cuda"
    )
    entries: dict[Any, Any] = {}
    graph._registries[graph.signature] = entries
    graph.wrapper = SimpleNamespace(
        concrete_cudagraph_entries=entries, clear_graphs=Mock(side_effect=entries.clear)
    )
    graph.installed = graph.capturing = False
    stream = Mock()
    monkeypatch.setattr(shared.torch.cuda, "current_stream", lambda _: stream)
    pool = Mock()
    pool.acquire.side_effect = lambda device, signature: Mock(device=device)
    monkeypatch.setattr(shared, "capture_stream_pool", lambda _: pool)
    monkeypatch.setattr(shared.torch.accelerator, "synchronize", Mock())
    monkeypatch.setattr(shared.torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setattr(shared.torch.cuda, "graph_pool_handle", lambda: (0, 123))
    return graph, stream


@pytest.mark.l1  # type: ignore[misc]
def test_replay_waits_for_pending_weight_prefetch_before_each_launch(
    monkeypatch: pytest.MonkeyPatch, capture_graph: tuple[Any, Mock]
) -> None:
    graph, _stream = capture_graph
    calls = Mock()
    monkeypatch.setattr(get_offloader(), "sync_prev_onload", calls.sync_prev_onload)
    graph._bindings[graph.signature] = (graph.worker._beam_context, None, None)
    graph.wrapper.concrete_cudagraph_entries[graph.descriptor] = SimpleNamespace(
        cudagraph=calls.graph, output="hidden"
    )

    for _ in range(2):
        assert graph.replay() == "hidden"
    assert calls.mock_calls == [call.sync_prev_onload(), call.graph.replay()] * 2

    calls.reset_mock()
    calls.sync_prev_onload.side_effect = RuntimeError("prefetch failed")
    with pytest.raises(RuntimeError, match="prefetch failed"):
        graph.replay()
    assert calls.mock_calls == [call.sync_prev_onload()]


@pytest.mark.l1  # type: ignore[misc]
def test_capture_rotates_private_pool_only_after_last_graph_is_discarded(
    monkeypatch: pytest.MonkeyPatch, capture_graph: tuple[Any, Mock]
) -> None:
    graph, _stream = capture_graph
    new_pool = Mock(side_effect=[(0, 101), (0, 102)])
    monkeypatch.setattr(shared.torch.cuda, "graph_pool_handle", new_pool)

    def capture(_flag: bool) -> None:
        if _flag:
            graph.wrapper.concrete_cudagraph_entries[graph.descriptor] = SimpleNamespace(
                cudagraph=Mock(), output="hidden"
            )

    graph.select(1, 4)
    graph.capture(capture, persistent_install=False)
    assert graph.wrapper.graph_pool == (0, 101)
    graph.select(2, 4)
    graph.capture(capture, persistent_install=False)
    assert graph.wrapper.graph_pool == (0, 101)
    graph.select(1, 4)
    graph.discard_selected()
    graph.select(2, 4)
    survivor = graph.wrapper.concrete_cudagraph_entries[graph.descriptor].cudagraph
    assert graph.replay() == "hidden"
    survivor.replay.assert_called_once_with()
    graph.discard_selected()
    graph.select(1, 4)
    graph.capture(capture, persistent_install=False)
    assert graph.wrapper.graph_pool == (0, 102)
    assert new_pool.call_count == 2


@pytest.mark.l1  # type: ignore[misc]
def test_failed_first_capture_uses_a_fresh_pool_on_retry(
    monkeypatch: pytest.MonkeyPatch, capture_graph: tuple[Any, Mock]
) -> None:
    graph, _stream = capture_graph
    new_pool = Mock(side_effect=[(0, 201), (0, 202)])
    monkeypatch.setattr(shared.torch.cuda, "graph_pool_handle", new_pool)
    graph.select(1, 4)

    def fail(capturing: bool) -> None:
        if capturing:
            raise RuntimeError("unexpected capture failure")

    with pytest.raises(RuntimeError, match="unexpected capture failure"):
        graph.capture(fail, persistent_install=False)
    graph.select(1, 4)

    def succeed(capturing: bool) -> None:
        if capturing:
            graph.wrapper.concrete_cudagraph_entries[graph.descriptor] = SimpleNamespace(
                cudagraph=Mock(), output="hidden"
            )

    graph.capture(succeed, persistent_install=False)
    assert graph.wrapper.graph_pool == (0, 202)
    assert new_pool.call_count == 2


@pytest.mark.parametrize("persistent_install", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize("fail_capture", [False, True])  # type: ignore[misc]
def test_capture_model_install_policy_is_explicit(
    monkeypatch: pytest.MonkeyPatch,
    capture_graph: tuple[Any, Mock],
    persistent_install: bool,
    fail_capture: bool,
) -> None:
    # An opposite environment setting must not affect the caller's policy.
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1" if persistent_install else "0")
    graph, _stream = capture_graph
    entries = graph.wrapper.concrete_cudagraph_entries
    calls = []

    def forward(capture: bool) -> None:
        assert graph.worker.model is graph.wrapper
        calls.append(capture)
        if capture:
            if fail_capture:
                raise RuntimeError("capture failed")
            entries[graph.descriptor] = SimpleNamespace(cudagraph=object())

    if fail_capture:
        with pytest.raises(RuntimeError, match="capture failed"):
            graph.capture(forward, persistent_install=persistent_install)
        assert not graph._streams and not entries
    else:
        graph.capture(forward, persistent_install=persistent_install)
        assert graph.ready
    assert calls == [False, False, True]
    assert graph.worker.model is (graph.wrapper if persistent_install else graph.original_model)
    assert graph.installed is persistent_install
    assert not graph.capturing


@pytest.mark.parametrize(  # type: ignore[misc]
    "phase,message,recoverable",
    [
        ("capture", "operation not supported when stream is capturing", True),
        ("warmup", "operation not supported when stream is capturing", False),
        ("sync", "operation not supported when stream is capturing", False),
        ("restore", "operation not supported when stream is capturing", False),
        ("capture", "CUDA out of memory", False),
        ("capture", "CUDA illegal memory access", False),
        ("capture", "operation failed due to a previous error during capture", False),
        ("capture", "unexpected shape", False),
    ],
)
def test_only_supported_capture_phase_errors_can_request_recovery(
    monkeypatch: pytest.MonkeyPatch,
    capture_graph: tuple[Any, Mock],
    phase: str,
    message: str,
    recoverable: bool,
) -> None:
    graph, stream = capture_graph
    entries = graph.wrapper.concrete_cudagraph_entries
    error = RuntimeError(message)
    if phase == "sync":
        stream.synchronize.side_effect = error
    elif phase == "restore":
        monkeypatch.setattr(graph, "uninstall", Mock(side_effect=error))

    def forward(capture: bool) -> None:
        if (capture and phase in ("capture", "restore")) or (not capture and phase == "warmup"):
            raise RuntimeError(message)
        if capture:
            entries[graph.descriptor] = SimpleNamespace(cudagraph=Mock())

    with pytest.raises(RuntimeError) as raised:
        graph.capture(forward, persistent_install=False)
    assert isinstance(raised.value, shared.BeamDecodeCaptureUnsupported) is recoverable
    assert not graph.ready
    assert not graph._streams and not entries
    assert not graph.capturing
    assert graph.worker._beam_graph_keys == set()
    if phase != "restore":
        assert graph.worker.model is graph.original_model
        assert not graph.installed


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("phase", ["warmup", "unpublished", "published", "reset", "fence"])  # type: ignore[misc]
def test_capture_failure_releases_only_proven_safe_streams(
    capture_graph: tuple[Any, Mock], phase: str
) -> None:
    graph, stream = capture_graph
    pool: Any = shared.capture_stream_pool(stream.device)
    old = Mock()
    new = Mock()

    def register(native: Any) -> None:
        graph.wrapper.concrete_cudagraph_entries[graph.descriptor] = SimpleNamespace(
            cudagraph=native, output="survivor"
        )

    graph.select(1, 4)
    graph.capture(lambda capture: register(old) if capture else None, persistent_install=False)
    survivor = graph._streams[graph.signature]
    graph.select(2, 4)
    failure = RuntimeError(phase)

    def fail(capture: bool) -> None:
        if not capture and phase != "warmup":
            return
        if phase in ("published", "reset", "fence"):
            register(new)
        if phase == "reset":
            new.reset.side_effect = failure
        if phase == "fence":
            shared.torch.accelerator.synchronize.side_effect = failure
        raise failure

    with pytest.raises(RuntimeError, match=phase):
        graph.capture(fail, persistent_install=False)
    assert not graph.ready and graph.signature not in graph._streams
    assert graph.select(1, 4).replay() == "survivor"
    old.reset.assert_not_called()
    assert graph._streams == {graph.signature: survivor}
    assert new.reset.call_count == int(phase in ("published", "reset"))
    if phase in ("warmup", "published"):
        pool.release.assert_called_once()
        assert pool.release.call_args.args[0] is not survivor
    else:
        pool.release.assert_not_called()


def _capture_buckets(graph: Any) -> list[Mock]:
    graphs = []
    for batch, bucket in ((1, 0), (1, 128), (2, 0), (2, 128)):
        graph.select(batch, 4, bucket)
        native = Mock()
        graphs.append(native)

        def forward(capture: bool, g: Any = native) -> None:
            if capture:
                graph.wrapper.concrete_cudagraph_entries[graph.descriptor] = SimpleNamespace(
                    cudagraph=g
                )

        graph.capture(forward, persistent_install=False)
    return graphs


@pytest.mark.l1  # type: ignore[misc]
def test_geometry_reset_failure_retires_whole_group(capture_graph: tuple[Any, Mock]) -> None:
    graph, stream = capture_graph
    pool: Any = shared.capture_stream_pool(stream.device)
    graphs = _capture_buckets(graph)
    graphs[1].reset.side_effect = RuntimeError("reset failed")
    with pytest.raises(RuntimeError, match="reset failed"):
        graph.discard_geometry(1, 4)
    shared.torch.accelerator.synchronize.assert_called_once_with(graph.worker.device)
    pool.release.assert_not_called()
    assert graph.signature == shared.BeamDecodeGraphSignature(1, 4, 4)
    assert not graph.ready and not graph.select(1, 4, 128).ready
    assert graph.select(2, 4).ready and graph.select(2, 4, 128).ready
    assert {s.batch_size for s in graph._bindings} == {2}
    assert len(graph._streams) == len(graph._cleanup) == len(graph._bindings) == 2


@pytest.mark.l1  # type: ignore[misc]
def test_native_clear_retires_every_bucket_once(capture_graph: tuple[Any, Mock]) -> None:
    graph, stream = capture_graph
    pool: Any = shared.capture_stream_pool(stream.device)
    graphs = _capture_buckets(graph)
    streams = set(graph._streams.values())
    assert len(streams) == 4
    graph.discard_geometry(1, 4)
    shared.torch.accelerator.synchronize.assert_called_once_with(graph.worker.device)
    assert graph.select(2, 4).ready
    assert graph.select(2, 4, 128).ready
    for native in graphs[2:]:
        native.reset.assert_not_called()
    assert pool.release.call_count == 2
    wrapper = object.__new__(shared._BeamDecodeModel)
    wrapper.graph = graph

    def assert_retired_once() -> None:
        for native in graphs:
            native.reset.assert_called_once_with()
        assert pool.release.call_count == len(streams)
        assert {c.args[0] for c in pool.release.call_args_list} == streams
        assert not graph._streams and not graph._cleanup and not graph._bindings
        assert not graph.ready and not any(graph._registries.values())

    wrapper.clear_graphs()
    assert_retired_once()
    graph.clear()
    assert_retired_once()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("phase", ["fence", "reset"])  # type: ignore[misc]
def test_failed_group_retirement_withholds_streams(
    capture_graph: tuple[Any, Mock], phase: str
) -> None:
    graph, stream = capture_graph
    pool: Any = shared.capture_stream_pool(stream.device)
    graphs = _capture_buckets(graph)
    fence = shared.torch.accelerator.synchronize
    failure = RuntimeError(phase)
    if phase == "fence":
        fence.side_effect = failure
    else:
        # Fail after one successful reset, leaving later graphs untouched.
        graphs[1].reset.side_effect = failure

    with pytest.raises(RuntimeError, match=phase) as exc:
        graph.clear()
    assert exc.value is failure
    assert not graph._streams and not graph._cleanup and not graph._bindings
    assert not graph.worker._beam_graph_keys and not any(graph._registries.values())
    pool.release.assert_not_called()

    # Repeated shutdown must not retry a reset or release a withheld stream.
    graph.clear()
    fence.assert_called_once_with(graph.worker.device)
    assert [g.reset.call_count for g in graphs] == (
        [0, 0, 0, 0] if phase == "fence" else [1, 1, 0, 0]
    )
    pool.release.assert_not_called()


@pytest.mark.l1  # type: ignore[misc]
def test_abandoned_graph_is_fenced_and_reset_outside_gc(monkeypatch: pytest.MonkeyPatch) -> None:
    class Owner:
        pass

    device = shared.torch.device("cuda:0")
    pool = CaptureStreamPool()
    native, side, calls = Mock(), Mock(), Mock()
    calls.attach_mock(native, "native")
    monkeypatch.setattr(shared.torch.accelerator, "synchronize", calls.sync)
    owner = Owner()
    ref = weakref.ref(owner)
    cleanup = pool.watch(owner, side, native)
    del owner
    gc.collect()
    assert ref() is None and not cleanup.alive
    assert not calls.mock_calls
    assert pool.acquire(device) is side
    assert [event[0] for event in calls.mock_calls] == ["sync", "native.reset"]


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("acquired", [True, False])  # type: ignore[misc]
def test_runtime_refusal_fences_once_through_dispatch(
    capture_graph: tuple[Any, Mock], monkeypatch: pytest.MonkeyPatch, acquired: bool
) -> None:
    from tests.helpers.gr_config import worker_config
    from vllm_gr.config import GRConfig
    from vllm_gr.v1.worker.cuda.v2.gpu_beam_stage_runner_v2 import CudaStageHooksV2

    graph, stream = capture_graph
    worker = graph.worker
    worker.model_config = SimpleNamespace(enforce_eager=False)
    worker.vllm_config = worker_config(GRConfig(beam_graph_enabled=True))
    worker._beam_decode_graph = graph
    pool: Any = shared.capture_stream_pool(stream.device)
    if not acquired:
        pool.acquire.side_effect = shared.BeamDecodeCaptureUnsupported("no stream")
    monkeypatch.setattr(shared.torch.cuda, "is_current_stream_capturing", lambda: False)
    discard = Mock(wraps=graph.discard_selected)
    monkeypatch.setattr(graph, "discard_selected", discard)

    def fail(capture: bool) -> None:
        if capture:
            raise RuntimeError("operation not permitted when stream is capturing")

    owner = SimpleNamespace(
        bindings=(None,),
        inputs=SimpleNamespace(width=4),
        dynamic=object(),
        _forward=Mock(return_value="eager"),
        _forward_hidden=fail,
    )
    assert CudaStageHooksV2(worker).decode_logits(owner) == "eager"
    fence: Any = shared.torch.accelerator.synchronize
    fence.assert_called_once_with(worker.device)
    assert discard.call_count == int(not acquired)
    assert not graph._streams and not graph.ready
    pool.release.assert_not_called()


@pytest.mark.l1  # type: ignore[misc]
def test_unpublished_budget_only_blocks_the_exact_signature() -> None:
    pool = CaptureStreamPool()
    device = shared.torch.device("cuda:0")
    bad = shared.BeamDecodeGraphSignature(2, 32, 64, 512)
    healthy = (
        shared.BeamDecodeGraphSignature(2, 32, 64, 1024),
        shared.BeamDecodeGraphSignature(2, 64, 128, 512),
        shared.BeamDecodeGraphSignature(1, 64, 64, 512),
    )
    for _ in range(pool.MAX_UNPUBLISHED):
        pool.quarantine(bad)
    side = Mock()
    pool.release(side)
    with pytest.raises(shared.BeamDecodeCaptureUnsupported, match="unpublished"):
        pool.acquire(device, bad)
    for signature in healthy:
        assert pool.acquire(device, signature) is side
        pool.release(side)


pytestmark = pytest.mark.cpu_test
