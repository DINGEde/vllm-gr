# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"
"""Exercise the process bootstrap and session transport through public entry points."""

import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

ROWS = [[7, 8, 9], [10, 11, 12], [13, 14, 15], [16, 17, 18]]
KV_CACHE_BYTES = 64 * 1024**2
PREFIX_CACHE_QUEUE_TOKENS = 96
TRIE_ADMISSION_ERROR = "trie_id is outside the loaded constraint table"
RESULT_WIDTH_ERROR = "result_width must be an integer in [1, 1]"


def _offline(model: str, config: str, block_size: str) -> None:
    from vllm import SamplingParams
    from vllm.exceptions import VLLMValidationError

    from vllm_gr.entrypoints.gr import GRLLM
    from vllm_gr.outputs import CompactBeamSearchOutput
    from vllm_gr.plugin import initialize_runtime
    from vllm_gr.sampling_params import BeamSearchParams

    # GRLLM calls initialize_runtime again before building EngineArgs.
    initialize_runtime()
    with GRLLM(
        model=model,
        config=config,
        dtype="float16",
        enforce_eager=True,
        async_scheduling=True,
        max_model_len=64,
        max_num_batched_tokens=128,
        max_num_seqs=16,
        kv_cache_memory_bytes=KV_CACHE_BYTES,
        block_size=int(block_size),
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
    ) as llm:
        prompts = [{"prompt_token_ids": row} for row in ROWS]
        (ready,) = llm.collective_rpc("get_gr_worker_readiness")
        assert ready["ready"] and ready["runner"].endswith(".CudaGRModelRunnerV2"), ready
        assert ready["versions"]["vllm"].partition("+")[0] == "0.34.0", ready
        assert llm.llm_engine.vllm_config.cache_config.block_size == int(block_size)
        print(f"READY: {ready['runner']}, block_size={block_size}", flush=True)

        (sampled,) = llm.generate(
            prompts[:1],
            SamplingParams(max_tokens=3, temperature=0, ignore_eos=True),
            use_tqdm=False,
        )
        assert sampled.finished and len(sampled.outputs[0].token_ids) == 3
        print("ORDINARY ADD: generated 3 tokens", flush=True)

        def submit(
            steps: int,
            trie_ids: list[int] | None = None,
            *,
            result_width: int | None = None,
            size: int = len(ROWS),
        ) -> list[CompactBeamSearchOutput]:
            params = BeamSearchParams(
                beam_width=4,
                max_tokens=steps,
                temperature=0.0,
                ignore_eos=True,
                dynamic_beam_widths=[4, 2, 1] if result_width is not None else None,
                result_width=result_width,
            )
            outputs: list[CompactBeamSearchOutput] = llm.beam_search(
                prompts[:size], params, trie_ids=trie_ids, output_mode="compact"
            )
            return outputs

        with pytest.raises(ValueError, match="step|token"):
            submit(4)
        with pytest.raises(VLLMValidationError) as invalid_width:
            submit(3, result_width=2)
        assert RESULT_WIDTH_ERROR in str(invalid_width.value)
        assert all(len(item.sequences) == 1 for item in submit(3, result_width=1))
        with pytest.raises(VLLMValidationError, match=TRIE_ADMISSION_ERROR):
            submit(3, [0, 1, 0, 0])
        assert not llm.llm_engine.has_unfinished_requests()
        result = submit(3)
        assert [item.prompt_token_ids for item in result] == list(map(tuple, ROWS))
        assert all(len(item.sequences) == 4 for item in result)
        assert all(len(beam.token_ids) == 3 for item in result for beam in item.sequences)
        single = submit(3, size=1)[0]
        assert single.prompt_token_ids == tuple(ROWS[0])
        assert [beam.token_ids for beam in single.sequences] == [
            beam.token_ids for beam in result[0].sequences
        ]
        assert submit(3) == result
        print("BEAM: verified B=1 and B=4", flush=True)


def _http(address: str, model: Path, log: Path) -> None:
    import requests

    base_url = f"http://{address}"
    ordinary = dict(
        model=str(model),
        prompt=ROWS[0],
        max_tokens=3,
        temperature=0,
        ignore_eos=True,
        return_token_ids=True,
    )
    body = dict(
        model=str(model),
        prompt=ROWS,
        use_beam_search=True,
        n=4,
        temperature=0.0,
        ignore_eos=True,
        return_token_ids=True,
    )

    def submit(
        steps: int,
        trie_ids: list[int] | None = None,
        *,
        result_width: int | None = None,
        rows: list[list[int]] = ROWS,
        request_id: str = "trie-admission",
    ) -> requests.Response:
        payload = {**body, "max_tokens": steps, "prompt": rows, "request_id": request_id}
        xargs: dict[str, object] = {}
        if trie_ids is not None:
            xargs["trie_ids"] = trie_ids
        if result_width is not None:
            xargs["dynamic_beam_widths"] = [4, 2, 1]
            xargs["result_width"] = result_width
        if xargs:
            payload["vllm_xargs"] = xargs
        return requests.post(f"{base_url}/v1/completions", json=payload, timeout=90)

    def sample() -> requests.Response:
        return requests.post(f"{base_url}/v1/completions", json=ordinary, timeout=90)

    sampled = sample()
    assert sampled.status_code == 200, sampled.text
    assert len(sampled.json()["choices"][0]["token_ids"]) == 3

    for mode in ("wait", "abort"):
        paused = requests.post(f"{base_url}/pause", params={"mode": mode}, timeout=30)
        assert paused.status_code == 200, paused.text
        try:
            for denied in (sample(), submit(3, rows=ROWS[:2])):
                assert denied.status_code == 503, denied.text
                assert denied.json()["error"]["type"] == "ServiceUnavailableError"
        finally:
            resumed = requests.post(f"{base_url}/resume", timeout=30)
            assert resumed.status_code == 200, resumed.text
        assert submit(3, rows=ROWS[:2]).status_code == 200

    # An empty frontend queue admits a request above the backlog threshold.
    # Each prompt still fits the Prefill budget through the per-prompt fallback.
    long_batch = [[7] * 24, [8] * 24, [9] * 24, [10] * 25]
    assert sum(map(len, long_batch)) > PREFIX_CACHE_QUEUE_TOKENS
    admitted = submit(3, rows=long_batch)
    assert admitted.status_code == 200, admitted.text
    admitted_choices = admitted.json()["choices"]
    assert len(admitted_choices) == len(long_batch) * 4
    assert [choice["prompt_token_ids"] for choice in admitted_choices[::4]] == long_batch

    invalid = submit(4)
    assert invalid.status_code == 400, invalid.text
    invalid_width = submit(3, result_width=2)
    assert invalid_width.status_code == 400, invalid_width.text
    assert RESULT_WIDTH_ERROR in invalid_width.json()["error"]["message"]
    narrowed = submit(3, result_width=1)
    assert narrowed.status_code == 200, narrowed.text
    assert len(narrowed.json()["choices"]) == len(ROWS)
    rejected = submit(3, [0, 1, 0, 0])
    assert rejected.status_code == 400, rejected.text
    assert TRIE_ADMISSION_ERROR in rejected.json()["error"]["message"]

    def choices() -> list[dict[str, Any]]:
        response = submit(3)
        assert response.status_code == 200, response.text
        items: list[dict[str, Any]] = response.json()["choices"]
        return items

    result = choices()
    assert [item["index"] for item in result] == list(range(len(ROWS) * 4))
    assert [item["prompt_token_ids"] for item in result[::4]] == ROWS
    assert all(len(item["token_ids"]) == 3 for item in result)
    assert choices() == result

    # Each cold prompt fits individually. Together they exceed the 64-token
    # Prefill budget until the per-prompt fallback warms the prefix cache.
    long_rows = [[20] * 39 + [21], [22] * 39 + [23]]
    for request_id in ("cold-prefill-budget", "warm-prefill-budget"):
        response = submit(3, [0, 0], rows=long_rows, request_id=request_id)
        assert response.status_code == 200, response.text
        items = response.json()["choices"]
        assert len(items) == len(long_rows) * 4
        assert [item["prompt_token_ids"] for item in items[::4]] == long_rows
    server_log = log.read_text()
    assert "Beam batch declined request_id=cold-prefill-budget prompts=2" in server_log
    assert any(
        "Beam batch session" in line and "warm-prefill-budget" in line and "prompts=2" in line
        for line in server_log.splitlines()
    )
    assert "Beam batch declined request_id=warm-prefill-budget" not in server_log


def _grpc(address: str, *, prefill_budget_case: bool) -> None:
    import grpc

    from examples.online_serving.grpc.client import generate
    from vllm_gr.entrypoints.grpc.generated import vllm_engine_pb2 as pb
    from vllm_gr.entrypoints.grpc.generated import vllm_engine_pb2_grpc as rpc

    with grpc.insecure_channel(address) as channel:
        grpc.channel_ready_future(channel).result(timeout=30)
        stub = rpc.VllmEngineStub(channel)
        batch_id = "prefill-budget" if prefill_budget_case else "trie-admission"
        rows = [[20] * 40, [22] * 40] if prefill_budget_case else ROWS
        batch = pb.BatchGenerateRequest(
            batch_id=batch_id,
            requests=[
                pb.GenerateRequest(
                    request_id=f"{batch_id}-{index}",
                    trie_id=int(not prefill_budget_case and index == 1),
                    tokenized=pb.TokenizedInput(input_ids=row),
                    sampling_params=pb.SamplingParams(
                        max_tokens=3, temperature=0.0, ignore_eos=True, n=4
                    ),
                    beam_search=pb.BeamSearchOptions(beam_width=4),
                )
                for index, row in enumerate(rows)
            ],
        )
        if prefill_budget_case:
            # Prefix caching admits the batch to the native scheduler, while
            # the 96-token frontend quota lets all its 80 tokens reach Core.
            with pytest.raises(grpc.RpcError) as rejected:
                stub.GenerateBatch(batch, timeout=90)
            assert rejected.value.code() == grpc.StatusCode.INVALID_ARGUMENT
            assert "Beam batch Prefill needs 80 tokens with a scheduling budget of 64" in (
                rejected.value.details()
            )
            # Reuse external IDs to exercise failed-session registration cleanup.
            for member in batch.requests:
                del member.tokenized.input_ids[3:]
            recovered = stub.GenerateBatch(batch, timeout=90)
            assert recovered.batch_id == batch.batch_id
            assert [item.request_id for item in recovered.items] == [
                member.request_id for member in batch.requests
            ]
            assert all(
                list(item.beams.output_offsets) == [0, 3, 6, 9, 12] for item in recovered.items
            )
            return

        with pytest.raises(grpc.RpcError) as exc:
            generate(stub, ROWS, max_new_tokens=4)
        assert exc.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        with pytest.raises(grpc.RpcError) as rejected:
            stub.GenerateBatch(batch, timeout=90)
        assert rejected.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        assert TRIE_ADMISSION_ERROR in rejected.value.details()
        # Retry the same request IDs so a stale frontend registration is observable.
        batch.requests[1].trie_id = 0
        tokens = batch.requests[-1].tokenized.input_ids
        tokens.append(19)
        # The extra token exceeds the configured queue threshold. With no
        # current backlog the whole batch is still admitted, like native vLLM.
        admitted = stub.GenerateBatch(batch, timeout=90)
        assert admitted.batch_id == batch.batch_id
        assert [item.request_id for item in admitted.items] == [
            member.request_id for member in batch.requests
        ]
        assert all(list(item.beams.output_offsets) == [0, 3, 6, 9, 12] for item in admitted.items)
        del tokens[-1]
        retried = stub.GenerateBatch(batch, timeout=90)
        assert retried.batch_id == batch.batch_id
        assert [item.request_id for item in retried.items] == [
            item.request_id for item in batch.requests
        ]
        result = generate(stub, ROWS)["items"]
        assert len(result) == len(ROWS)
        assert all(len(item["token_ids"]) == 4 for item in result)
        assert all(len(beam) == 3 for item in result for beam in item["token_ids"])
        for item, expected in zip(retried.items, result, strict=True):
            assert list(item.beams.output_ids) == [
                token for beam in expected["token_ids"] for token in beam
            ]

        for request in batch.requests:
            request.beam_search.dynamic_beam_widths.extend([4, 2, 1])
            request.beam_search.result_width = 2
        with pytest.raises(grpc.RpcError) as invalid_width:
            stub.GenerateBatch(batch, timeout=90)
        assert invalid_width.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        assert RESULT_WIDTH_ERROR in invalid_width.value.details()

        for request in batch.requests:
            request.beam_search.result_width = 1
        narrowed = stub.GenerateBatch(batch, timeout=90)
        assert len(narrowed.items) == len(ROWS)
        assert all(len(item.beams.output_ids) == 3 for item in narrowed.items)


@pytest.mark.slow
@pytest.mark.model_test
@pytest.mark.cuda_ready
@pytest.mark.timeout(420)
@pytest.mark.parametrize(
    ("entrypoint", "block_size"),
    [("offline", 16), ("offline", 64), ("http", 16), ("grpc", 64), ("grpc-prefill-budget", 64)],
)
def test_engine_entrypoint_startup(tmp_path: Path, entrypoint: str, block_size: int) -> None:
    import torch

    from examples.online_serving.grpc.prepare_model import prepare_model

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    prefill_budget_case = entrypoint == "grpc-prefill-budget"
    grpc_entrypoint = entrypoint == "grpc" or prefill_budget_case
    prefix_caching = entrypoint == "http" or prefill_budget_case
    if grpc_entrypoint:
        pytest.importorskip("smg_grpc_servicer", reason="install vllm-gr[grpc]")

    model, config = prepare_model(tmp_path)
    env = dict(
        os.environ,
        VLLM_ENABLE_V1_MULTIPROCESSING="1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        HF_HUB_OFFLINE="1",
    )
    env.pop("PYTHONPATH", None)
    env.pop("VLLM_USE_V2_MODEL_RUNNER", None)
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    address = f"127.0.0.1:{port}"
    if entrypoint == "offline":
        cmd = [sys.executable, "-I", __file__, str(model), str(config), str(block_size)]
    else:
        cmd = [
            sys.executable,
            "-I",
            "-m",
            "vllm_gr.entrypoints.cli.main",
            "serve",
            str(model),
            "--gr",
            "--config",
            str(config),
            "--dtype",
            "float16",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--async-scheduling",
            "--no-enable-chunked-prefill",
            "--enable-prefix-caching" if prefix_caching else "--no-enable-prefix-caching",
            "--max-model-len",
            "64",
            "--max-num-batched-tokens",
            "64" if prefix_caching else "128",
            "--max-num-seqs",
            "16",
            "--max-num-queued-reqs",
            str(len(ROWS)),
            "--max-num-queued-tokens",
            str(PREFIX_CACHE_QUEUE_TOKENS if prefix_caching else sum(map(len, ROWS))),
            "--kv-cache-memory-bytes",
            str(KV_CACHE_BYTES),
            "--block-size",
            str(block_size),
            "--enforce-eager",
        ]
        if grpc_entrypoint:
            cmd.append("--grpc")
        else:
            env["VLLM_SERVER_DEV_MODE"] = "1"
            env["VLLM_LOGGING_LEVEL"] = "INFO"

    log = tmp_path / "engine.log"
    with log.open("w") as stream:
        child = subprocess.Popen(
            cmd,
            cwd=tmp_path,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            if entrypoint == "offline":
                assert child.wait(timeout=300) == 0, log.read_text()[-8000:]
                return
            deadline = time.monotonic() + 240
            while time.monotonic() < deadline:
                assert child.poll() is None, log.read_text()[-8000:]
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=1):
                        break
                except OSError:
                    time.sleep(0.2)
            else:
                pytest.fail(f"Server startup timed out: {log.read_text()[-8000:]}")
            if entrypoint == "http":
                _http(address, model, log)
            else:
                _grpc(address, prefill_budget_case=prefill_budget_case)
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()


if __name__ == "__main__":
    _offline(*sys.argv[1:])
