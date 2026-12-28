# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host checks for the post-gate L4 diagnostic."""

import csv
import json
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest

from benchmarks.beam_search import measure_latency as driver
from tests.e2e import diagnose_l4_beam as probe

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


@pytest.mark.parametrize("status", [0, 1, 2, -15])  # type: ignore[misc]
def test_probe_never_replaces_gate_verdict(tmp_path: Path, status: int) -> None:
    (tmp_path / "setup.json").write_text("{}")
    with (
        patch.object(probe, "monitor", return_value=nullcontext()),
        patch.object(
            subprocess,
            "run",
            side_effect=[
                SimpleNamespace(returncode=status),
                subprocess.TimeoutExpired("trace", 900),
            ],
        ) as run,
    ):
        assert probe.run_gate(["pytest"], tmp_path) == (143 if status == -15 else status)
    assert run.call_count == (2 if status in (0, 1) else 1)
    if run.call_count == 2:
        assert run.call_args.args[0][-1] == "--trace"
        assert run.call_args.kwargs["timeout"] == 50 * 60
    timing = json.loads((tmp_path / "diagnostics/timing.json").read_text())
    assert timing["pytest_exit_code"] == status
    assert timing["trace_status"] == ("timeout" if status in (0, 1) else "skipped")


def test_script_time_separates_gate_calibration_and_idle(tmp_path: Path) -> None:
    (tmp_path / "setup.json").write_text("{}")
    tick = 0.0

    def command(args: list[str], **kwargs: Any) -> SimpleNamespace:
        nonlocal tick
        if args == ["pytest"]:
            tick = 2
            driver.mark_phase("engine", run="gate")
            tick = 7
            driver.mark_phase("measured", batch=4)
            tick = 10
            driver.mark_phase("engine", run="calibration-2")
            tick = 14
        else:
            tick = 15
            driver.mark_phase("idle", batch=4, label="B-1")
            tick = 75
            driver.mark_phase("warmup", batch=4, label="B-1")
            tick = 78
        return SimpleNamespace(returncode=0)

    with (
        patch.object(probe, "monitor", return_value=nullcontext()),
        patch.object(time, "monotonic", side_effect=lambda: tick),
        patch.object(subprocess, "run", side_effect=command),
    ):
        assert probe.run_gate(["pytest"], tmp_path) == 0
    result = json.loads((tmp_path / "diagnostics/timing.json").read_text())
    assert result["total_s"] == 78
    assert result["by_run_s"] == {"pytest": 2, "gate": 8, "calibration-2": 4, "diagnostic": 64}
    assert result["by_phase_s"]["diagnostic"]["idle"] == 60
    assert result["by_phase_s"]["formal"]["measured"] == 3
    assert sum(s["seconds"] for s in result["segments"]) == result["total_s"]


def test_gpu_sampler_stops_on_gate_error(tmp_path: Path) -> None:
    with (
        patch.object(
            subprocess, "run", return_value=SimpleNamespace(stdout="clocks_event_reasons.active")
        ),
        patch.object(subprocess, "Popen") as launch,
        pytest.raises(RuntimeError, match="interrupted"),
    ):
        launch.return_value.poll.return_value = None
        with probe.monitor(tmp_path):
            raise RuntimeError("interrupted")
    assert "clocks_event_reasons.active" in launch.call_args.args[0][1]
    launch.return_value.terminate.assert_called_once()
    launch.return_value.wait.assert_called_once()


def test_live_gpu_readings_use_only_the_call_window(tmp_path: Path) -> None:
    raw = tmp_path / "gpu-fast.csv"
    raw.write_text(
        "timestamp, uuid, clocks.current.sm [MHz], power.draw [W], temperature.gpu, power.draw.instant [W]\n"
        "1970/01/01 00:00:01.000, GPU-a, 900, 65, 55, 40\n"
        "1970/01/01 00:00:01.020, GPU-a, 1000, 71, 60, 69\n"
        "1970/01/01 00:00:01.040, GPU-a, 1100, 72, 61, 73\n"
        "1970/01/01 00:00:01.060, GPU-a, 800, 72, 62, 70\n"
    )
    gpu = probe.GpuReadings(raw)
    sample = gpu.window(1_020_000_000, 1_060_000_000)
    assert sample["gpu_n"] == 2 and sample["sm_mhz"] == 1050
    with patch.object(time, "time_ns", return_value=1_060_000_000):
        assert gpu.temperature() == 61
    assert sample["peak_c"] == 61
    assert sample["power_w"] == 71.5 and sample["instant_w"] == 71
    assert sample["first_c"] == 60 and sample["last_c"] == 61
    assert (sample["gpu_first_line"], sample["gpu_last_line"]) == (3, 4)
    assert gpu.window(1_060_000_000, 1_080_000_000)["first_c"] == 62
    assert gpu.window(1_080_000_000, 1_100_000_000) == {"gpu_n": 0}
    with raw.open("a") as file:
        file.write("1970/01/01 00:00:01.110, GPU-a, 980, 70, 63, N/A\n")
    last = gpu.window(1_100_000_000, 1_120_000_000)
    assert last["gpu_n"] == 1 and last["last_c"] == 63 and "instant_w" not in last


def test_gpu_partial_rows_and_ambiguous_devices(tmp_path: Path) -> None:
    path = tmp_path / "gpu-fast.csv"
    path.write_text("timestamp, uuid, temperature.gpu\n1970/01/01 00:00:01.020, GPU-a, ")
    gpu = probe.GpuReadings(path)
    assert gpu.window(0, 1_000_000_000) == {"gpu_n": 0}
    with path.open("a") as stream:
        stream.write("60\n")
    assert gpu.window(1_000_000_000, 1_040_000_000)["first_c"] == 60
    with path.open("a") as stream:
        stream.write("1970/01/01 00:00:01.050, GPU-b, 62\n")
    assert gpu.window(1_040_000_000, 1_060_000_000) == {"gpu_n": 0}


def test_boundary_temperature_expires_and_ignores_ambiguous_devices(tmp_path: Path) -> None:
    path = tmp_path / "gpu.csv"
    path.write_text("timestamp, uuid, temperature.gpu\n1970/01/01 00:00:00.500, GPU-a, 55\n")
    gpu = probe.GpuReadings(path)
    with patch.object(time, "time_ns", return_value=1_000_000_000):
        assert gpu.temperature() == 55
    with patch.object(time, "time_ns", return_value=2_000_000_000):
        assert gpu.temperature() is None
        with path.open("a") as stream:
            stream.write("1970/01/01 00:00:01.500, GPU-b, 55\n")
        assert gpu.temperature() is None


def test_fast_polling_only_for_diagnostics(tmp_path: Path) -> None:
    with (
        patch.object(subprocess, "run", return_value=SimpleNamespace(stdout="power.draw.instant")),
        patch.object(subprocess, "Popen") as launch,
    ):
        launch.return_value.poll.return_value = None
        with probe.monitor(tmp_path):
            gate = launch.call_args.args[0]
        with probe.monitor(tmp_path, fast=True):
            trace = launch.call_args.args[0]
    assert gate[-2:] == ["-l", "1"] and trace[-2:] == ["-lms", "20"]
    assert "power.draw.instant" not in " ".join(gate)
    assert "power.draw.instant" in " ".join(trace)
    assert (tmp_path / "gpu.csv").exists() and (tmp_path / "gpu-fast.csv").exists()


def test_cooling_requires_three_full_cool_intervals() -> None:
    gpu = Mock()
    # A hot spike, even with a cool last reading, and a gap both reset stability.
    cool = {"peak_c": 57.0, "last_c": 56.0}
    gpu.window.side_effect = [cool, dict(cool, peak_c=58), cool, {}, cool, cool, cool]
    clock = 0.0

    def advance(seconds: float) -> None:
        nonlocal clock
        clock += seconds

    with (
        patch.object(time, "sleep", advance),
        patch.object(time, "monotonic", lambda: clock),
        patch.object(time, "time_ns", lambda: int(clock * 1e9)),
    ):
        assert probe.cooldown(gpu, 57) == ("reached", 7.0)
        gpu.window.side_effect = None
        gpu.window.return_value = cool
        assert probe.cooldown(gpu, 55) == ("timeout", 60.0)
        gpu.window.return_value = {}
        assert probe.cooldown(gpu, 55) == ("unavailable", 60.0)
    assert clock == 127.0


def test_cooling_cost_pairs_the_same_pass() -> None:
    trials = [
        dict(arm=arm, repeat=i, total_s=duration, wait_s=wait, missed=missed)
        for i in (1, 2, 3)
        for arm, duration, wait, missed in [
            ("A", 10.0 * i, 0.0, 0),
            ("B", 10.0 * i + 3, 4.0, 0),
            ("C", 10.0 * i + 8, 9.0, int(i == 2)),
        ]
    ]
    summary = probe.cooling_summary(trials)
    assert summary["A"]["total_s"] == 60
    assert summary["B"]["mean_extra_s"] == 3
    assert summary["B"]["extra_pct"] == 15
    assert summary["B"]["mean_wait_s"] == 4
    assert summary["C"]["total_extra_s"] == 24
    assert summary["C"]["missed"] == 1
    assert [row["extra_s"] for row in trials] == [0, 3, 8] * 3


def test_continuous_batches_use_one_engine_and_exclude_warmup(tmp_path: Path) -> None:
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("example")
    setup = dict(
        model="model",
        revision="rev",
        prompt=str(prompt),
        beam_width=128,
        generated_steps=3,
        input_tokens_including_sid_begin=1024,
        warmup_runs=10,
        measured_runs=20,
        artifact_digest="table",
        tokenizer_digest="tokenizer",
        benchmark_driver_sha256="driver",
    )
    driver.write_json(tmp_path / "setup.json", setup)
    original = tmp_path / "prompt_token_ids.json"
    original.write_bytes(b"{}")
    llm = Mock()
    llm.collective_rpc.return_value = []
    scheduler = llm.llm_engine.engine_core.engine_core.scheduler
    scheduler.kv_cache_manager.block_pool.get_num_free_blocks.return_value = 50
    helper = SimpleNamespace(verify_model_runner=Mock(return_value=["v2"]))

    def offline(args: Any, text: str, result: dict[str, Any]) -> None:
        assert text == "example"
        (args.output_dir / "prompt_token_ids.json").write_bytes(original.read_bytes())
        for b in args.batch_sizes:
            for _ in range(30):
                driver._measure_offline_batch(llm, [], None, None, [[1]] * 4, b, 128)
            result["cases"].append(b)
        result["vllm_version"] = "test"

    with (
        patch.dict(sys.modules, {"tests.e2e.run_offline_benchmark_gpu": helper}),
        patch.object(time, "sleep") as pause,
        patch.object(probe, "cooldown", return_value=("reached", 3.0)) as wait_for_gpu,
        patch.object(driver, "run_offline", offline),
        patch.object(driver, "_measure_offline_batch", return_value=999.0) as warmup,
        patch.object(
            probe,
            "trace_batch",
            side_effect=lambda *_: {
                "start_unix_ns": time.time_ns(),
                "total_ms": 9.0,
                "prefill_ms": 6.0,
                "decode_ms": 2.0,
            },
        ) as trace,
    ):
        probe.trace(tmp_path)
    helper.verify_model_runner.assert_called_once_with(llm, "v2")
    assert [call.args[0] for call in pause.call_args_list] == [60] + [
        wait for label in "ADCBBCDA" for wait in ([60, 30, 30] if label in "CD" else [60])
    ]
    assert warmup.call_count == 620
    assert trace.call_count == 1240
    assert all(c.args[0] is llm for c in trace.call_args_list)
    data = json.loads((tmp_path / "diagnostics/stages.json").read_text())
    assert data["complete"]
    rounds = data["rounds"]
    assert [r["batch"] for r in rounds[:11]] == [1, 2, 4] + [4] * 5 + [4, 2, 1]
    for i, label in enumerate("ADCBBCDA"):
        arm = rounds[11 + i * 3 : 14 + i * 3]
        assert [r["label"] for r in arm] == [f"{label}-{1 + i // 4}"] * 3
        assert [r["batch"] for r in arm] == ([1, 2, 4] if label in "AC" else [4, 2, 1])
        gap = 30 if label in "CD" else 0
        assert [r["idle_seconds"] for r in arm] == [60, gap, gap]
    assert len(rounds) == 62
    expected = []
    for i, arm_name in enumerate("ABCBCACAB"):
        group = rounds[35 + i * 3 : 38 + i * 3]
        assert [v["batch"] for v in group] == [4, 2, 1]
        assert {v["label"] for v in group} == {f"cool-{arm_name}-{1 + i // 3}"}
        target = {"A": None, "B": 57, "C": 55}[arm_name]
        assert all(v["target_c"] == target for v in group)
        if target:
            expected.extend([target] * 3)
    assert [c.args[1] for c in wait_for_gpu.call_args_list] == expected
    assert len(data["cooling_trials"]) == 9
    assert data["cooling_summary"]["A"]["mean_wait_s"] == 0
    assert data["cooling_summary"]["C"]["mean_wait_s"] == 9
    assert [r["label"] for r in rounds[3:8]] == [f"continuous-{i}" for i in range(1, 6)]
    assert all(len(r["samples"]) == 20 and r["means"]["total_ms"] == 9.0 for r in rounds)
    assert all(r["before"]["free_kv_blocks"] == r["after"]["free_kv_blocks"] == 50 for r in rounds)
    assert not (tmp_path / "offline.json").exists()
    with (tmp_path / "diagnostics/requests.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 30 * (34 + 8 * 7 + 9 * 7)
    assert len({r["request_id"] for r in rows}) == len(rows)
    batch = [r for r in rows if r["call_id"] == "71"]
    assert len(batch) == 4
    assert {r["prompt_index"] for r in batch} == {"0", "1", "2", "3"}
    assert {r["phase"] for r in batch} == {"measured"}
    assert {r["gpu_n"] for r in batch} == {"0"}
    assert {r["total_ms"] for r in batch} == {"9.0"}
    assert rows[0]["phase"] == "warmup" and not rows[0]["prefill_ms"]


def test_nested_device_spans_are_not_added_to_host_total() -> None:
    accelerator = Mock()
    accelerator.memory_allocated.return_value = 10
    accelerator.memory_reserved.return_value = 20
    sid = ["<|sid_begin|>", "<s_a_1>", "<s_b_2>", "<s_c_3>", "<|sid_end|>"]
    tokenizer = Mock()
    tokenizer.convert_ids_to_tokens.return_value = sid
    tokenizer.decode.return_value = "".join(sid)
    llm = Mock()
    llm.beam_search.return_value = [
        SimpleNamespace(
            prompt_token_ids=[42],
            sequences=[SimpleNamespace(token_ids=range(5), cumulative_logprob=-1)],
        )
    ]

    def diagnose(model: Any, ids: Any, params: Any, api: str, call: Any) -> dict[str, float]:
        assert api == "v1" and model is llm
        call([{"prompt_token_ids": ids[0]}], params)
        return dict(
            prefill_ms=5,
            decode_ms=2,
            prefill_gpu_compute_ms=4,
            decode_gpu_compute_ms=1,
            prefill_dispatch_ms=1,
            prefill_device_idle_ms=1,
            decode_device_idle_ms=1,
        )

    modules = {
        "torch": SimpleNamespace(accelerator=accelerator),
        "tests.e2e.run_offline_benchmark_gpu": SimpleNamespace(measure_request_diagnostic=diagnose),
    }
    with (
        patch.dict(sys.modules, modules),
        patch.object(time, "perf_counter_ns", side_effect=[i * 1000000 for i in (0, 8, 9, 12, 13)]),
        patch.object(
            probe, "counters", side_effect=[{"caller_runqueue_ms": 1}, {"caller_runqueue_ms": 3}]
        ),
    ):
        row = probe.trace_batch(llm, [[42]], None, tokenizer, 1)
    assert row["total_ms"] == 13
    assert [row[k] for k in ("search_host_ms", "materialize_ms", "detokenize_ms", "sync_ms")] == [
        8,
        1,
        3,
        1,
    ]
    assert row["prefill_ms"] == 5 and row["decode_ms"] == 2
    assert row["caller_runqueue_ms"] == 2
    accelerator.synchronize.assert_called_once()
