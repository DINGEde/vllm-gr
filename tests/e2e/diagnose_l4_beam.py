# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Monitor the L4 gate and run a separate, non-gating Beam stage trace afterwards."""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator
from unittest.mock import patch

from benchmarks.beam_search import measure_latency as driver

IDLE_SECONDS = 60
POLL_MS = 20
TRACE_MINUTES = 50
COOLING_LIMIT_S = 60
STABLE_SECONDS = 3
# Rotate the starting arm. Use distinct labels from the fixed-wait experiment.
TARGETS = {"A": None, "B": 57, "C": 55}
COOLING = {
    f"cool-{arm}-{repeat}": (arm, repeat)
    for repeat, order in enumerate(("ABC", "BCA", "CAB"), 1)
    for arm in order
}
# (label, batch, seconds to rest before the first warmup). Keep the original
# sequence intact, then mirror the arm order to balance early/late positions.
PLAN = (
    [("forward", b, 0) for b in (1, 2, 4)]
    + [(f"continuous-{i}", 4, 0) for i in range(1, 6)]
    + [("after-idle", b, IDLE_SECONDS if b == 4 else 0) for b in (4, 2, 1)]
)
for repeat, order in enumerate(("ADCB", "BCDA"), 1):
    for arm in order:
        batches = (1, 2, 4) if arm in "AC" else (4, 2, 1)
        gap = 30 if arm in "CD" else 0
        PLAN.extend(
            (f"{arm}-{repeat}", b, IDLE_SECONDS if i == 0 else gap) for i, b in enumerate(batches)
        )
PLAN.extend((label, b, 0) for label in COOLING for b in (4, 2, 1))


@contextmanager
def monitor(output: Path, *, fast: bool = False) -> Iterator[None]:
    """Keep the high-rate poller out of the timed gate."""
    sampler = None
    try:
        output.mkdir(parents=True, exist_ok=True)
        fields = (
            "timestamp,uuid,pci.bus_id,clocks.current.sm,clocks.current.memory,"
            "power.draw,power.limit,temperature.gpu,utilization.gpu,memory.used"
        )
        help_text = subprocess.run(
            ["nvidia-smi", "--help-query-gpu"], capture_output=True, text=True, timeout=5
        ).stdout
        for reason in ("clocks_event_reasons.active", "clocks_throttle_reasons.active"):
            if reason in help_text:
                fields += "," + reason
                break
        prefix: list[str] = []
        interval = ["-l", "1"]
        if fast:
            if "power.draw.instant" in help_text:
                fields += ",power.draw.instant"
            if shutil.which("stdbuf"):
                prefix = ["stdbuf", "-oL"]
            interval = ["-lms", str(POLL_MS)]
        with (output / ("gpu-fast.csv" if fast else "gpu.csv")).open("w") as stream:
            sampler = subprocess.Popen(
                [*prefix, "nvidia-smi", "--query-gpu=" + fields, "--format=csv,nounits", *interval],
                env={**os.environ, "TZ": "UTC", "LC_ALL": "C"},
                stdout=stream,
            )
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"L4 GPU monitor unavailable: {exc}")
    try:
        yield
    finally:
        if sampler is not None:
            if sampler.poll() is None:
                sampler.terminate()
                try:
                    sampler.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    sampler.kill()
                    sampler.wait()
            else:
                print(f"L4 GPU monitor exited early: {sampler.returncode}")


def save_timing(path: Path, output: Path, status: int, trace_status: str) -> None:
    """Split the wrapper's elapsed time into non-overlapping wall intervals."""
    end = time.monotonic()
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if not events:
        raise ValueError("No wall-clock checkpoints")
    segments = []
    by_run: dict[str, float] = {}
    by_phase: dict[str, dict[str, float]] = {"formal": {}, "diagnostic": {}}
    run = label = ""
    for event, following in zip(events, [*events[1:], {"at": end}], strict=True):
        if event["run"]:
            run, label = event["run"], ""
        if event["label"] or event["phase"] == "warmup":
            label = event["label"]
        seconds = following["at"] - event["at"]
        phase = event["phase"]
        by_run[run] = by_run.get(run, 0.0) + seconds
        phases = by_phase["diagnostic" if run == "diagnostic" else "formal"]
        phases[phase] = phases.get(phase, 0.0) + seconds
        segments.append(
            dict(
                run=run,
                phase=phase,
                label=label if event["batch"] else "",
                batch=event["batch"],
                seconds=seconds,
            )
        )
    total = sum(by_run.values())
    summary = dict(
        total_s=total,
        by_run_s=by_run,
        by_phase_s=by_phase,
        pytest_exit_code=status,
        trace_status=trace_status,
    )
    print(f"L4_TIMING total={total:.2f}s by_run_s={json.dumps(by_run)}", flush=True)
    for scope, parts in by_phase.items():
        duration = sum(parts.values())
        if duration:
            print(f"L4_TIMING {scope}={duration:.2f}s ({duration / total:.1%} of total)")
            for name, value in sorted(parts.items(), key=lambda item: -item[1]):
                print(f"L4_TIMING {scope} {name}={value:.2f}s ({value / duration:.1%})", flush=True)
    driver.write_json(output / "timing.json", dict(**summary, segments=segments))


def run_gate(command: list[str], root: Path) -> int:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "timeline.jsonl"
        with patch.dict(os.environ, V1_PERF_TIMELINE=str(path)):
            status, trace_status = run_timed(command, root)
        try:
            save_timing(path, root / "diagnostics", status, trace_status)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"L4 timing unavailable: {exc}", flush=True)
    return status if status >= 0 else 128 - status


def run_timed(command: list[str], root: Path) -> tuple[int, str]:
    started = time.monotonic()
    driver.mark_phase("pytest_setup", run="pytest")
    trace_status = "skipped"
    with monitor(root / "diagnostics"):
        status = subprocess.run(command).returncode
    # A latency failure still leaves a usable workload. Reserve cleanup time
    # under the job's 180-minute timeout and never replace the gate verdict.
    if (
        status in (0, 1)
        and (root / "setup.json").is_file()
        and time.monotonic() - started < (180 - TRACE_MINUTES - 5) * 60
    ):
        driver.mark_phase("trace_launch", run="diagnostic")
        with monitor(root / "diagnostics", fast=True):
            try:
                subprocess.run(
                    [sys.executable, "-u", "-m", "tests.e2e.diagnose_l4_beam", "--trace"],
                    timeout=TRACE_MINUTES * 60,
                    check=True,
                )
                trace_status = "complete"
            except (OSError, subprocess.SubprocessError) as exc:
                trace_status = "timeout" if isinstance(exc, subprocess.TimeoutExpired) else "failed"
                print(f"L4 stage trace incomplete: {exc}")
    else:
        print("L4 stage trace skipped (gate interrupted, missing setup or time budget)")
    return status, trace_status


class GpuReadings:
    """Tail the single-L4 sampler outside timed calls, in UTC and call order."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.offset = 0
        self.line = 0
        self.fields: list[str] = []
        self.devices: set[str] = set()
        self.latest: tuple[int, float] | None = None
        self.pending: deque[tuple[int, dict[str, str]]] = deque()

    def temperature(self) -> float | None:
        """Read the most recent temperature for a boundary, never for a call window."""
        now = time.time_ns()
        self.window(now - 10**9, now)
        if self.latest and now - 10**9 <= self.latest[0] < now and len(self.devices) == 1:
            return self.latest[1]
        return None

    def window(self, start: int, end: int) -> dict[str, Any]:
        """Consume [start, end) once. Never substitute an adjacent sample."""
        try:
            with self.path.open("rb") as stream:
                stream.seek(self.offset)
                chunk = stream.read()
        except OSError:
            return {"gpu_n": 0}
        # Leave any partially written line for the next read.
        complete = chunk[: chunk.rfind(b"\n") + 1]
        self.offset += len(complete)
        for row in csv.reader(
            complete.decode(errors="replace").splitlines(), skipinitialspace=True
        ):
            self.line += 1
            if row and row[0] == "timestamp":
                self.fields = [key.split(" [")[0] for key in row]
                continue
            if not row or len(row) != len(self.fields):
                continue
            try:
                stamp = datetime.datetime.fromisoformat(row[0].replace("/", "-"))
                stamp = stamp.replace(tzinfo=datetime.timezone.utc)
                ns = int(stamp.timestamp()) * 10**9 + stamp.microsecond * 1000
            except ValueError:
                continue
            point = dict(zip(self.fields, row, strict=True))
            if not point.get("uuid"):
                continue
            self.devices.add(point["uuid"])
            if ns >= start:
                point["line"] = str(self.line)
                self.pending.append((ns, point))
        points = []
        while self.pending and self.pending[0][0] < end:
            ns, point = self.pending.popleft()
            if ns >= start:
                points.append(point)
                last_ns = ns
        if not points or len(self.devices) != 1:
            return {"gpu_n": 0}
        result: dict[str, Any] = {
            "gpu_n": len(points),
            "uuid": points[0]["uuid"],
            "gpu_first_line": int(points[0]["line"]),
            "gpu_last_line": int(points[-1]["line"]),
        }
        for key, name in (
            ("temperature.gpu", "temperature_c"),
            ("clocks.current.sm", "sm_mhz"),
            ("power.draw", "power_w"),
            ("power.draw.instant", "instant_w"),
        ):
            try:
                values = [float(p[key]) for p in points]
            except (KeyError, ValueError):
                continue
            result[name] = round(statistics.fmean(values), 2)
            if name == "temperature_c" and all(math.isfinite(v) for v in values):
                self.latest = (last_ns, values[-1])
                result.update(first_c=values[0], last_c=values[-1], peak_c=max(values))
        return result


def cooldown(gpu: GpuReadings, target: int) -> tuple[str, float]:
    """Check fresh, disjoint intervals. Any missing or hot interval resets the streak."""
    start = time.monotonic()
    previous = time.time_ns()
    stable = 0
    seen = False
    for second in range(1, COOLING_LIMIT_S + 1):
        elapsed = time.monotonic() - start
        if elapsed >= COOLING_LIMIT_S:
            break
        time.sleep(max(0.0, second - elapsed))
        now = time.time_ns()
        peak = gpu.window(previous, now).get("peak_c")
        previous = now
        seen = seen or peak is not None
        stable = stable + 1 if peak is not None and peak <= target else 0
        if stable == STABLE_SECONDS:
            return "reached", time.monotonic() - start
    return ("timeout" if seen else "unavailable"), time.monotonic() - start


def cooling_summary(trials: list[dict[str, Any]]) -> dict[str, Any]:
    """Pair each completed trial with A in its own pass, regardless of order."""
    controls = {r["repeat"]: r["total_s"] for r in trials if r["arm"] == "A"}
    baseline = sum(controls.values())
    result = {}
    for arm in TARGETS:
        group = [r for r in trials if r["arm"] == arm]
        for row in group:
            row["extra_s"] = row["total_s"] - controls[row["repeat"]]
        total = sum(r["total_s"] for r in group)
        extra = total - baseline
        result[arm] = dict(
            total_s=total,
            mean_s=total / len(group),
            mean_wait_s=statistics.fmean(r["wait_s"] for r in group),
            total_extra_s=extra,
            mean_extra_s=extra / len(group),
            extra_pct=100 * extra / baseline if baseline else None,
            missed=sum(r["missed"] for r in group),
        )
    return result


def counters() -> dict[str, float]:
    """Read cumulative counters outside the timed call. Missing counters stay absent."""
    result = {"process_cpu_ms": time.process_time_ns() / 1e6}
    try:
        fields = Path("/proc/thread-self/schedstat").read_text().split()
        result["caller_runqueue_ms"] = int(fields[1]) / 1e6
    except (OSError, ValueError, IndexError):
        pass
    try:
        line = Path("/sys/fs/cgroup/cpu.pressure").read_text().splitlines()[0]
        result["cpu_pressure_some_ms"] = int(line.split("total=")[1]) / 1000
    except (OSError, ValueError, IndexError):
        pass
    return result


def worker_state(worker: Any) -> dict[str, Any]:
    from vllm_gr.v1.worker.gr_context import get_beam_graph_runtime_stats

    runner = worker.model_runner
    sessions = getattr(runner, "_beam_sessions", None)
    return {
        "active_sessions": len(sessions) if sessions is not None else None,
        "graphs": get_beam_graph_runtime_stats(worker),
    }


def snapshot(llm: Any) -> dict[str, Any]:
    """Check retention at round boundaries, outside all timed intervals."""
    state: dict[str, Any] = {}
    try:
        state["workers"] = llm.collective_rpc(worker_state)
        scheduler = llm.llm_engine.engine_core.engine_core.scheduler
        state["free_kv_blocks"] = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
        state["rss_bytes"] = int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf(
            "SC_PAGE_SIZE"
        )
    except (AttributeError, OSError, RuntimeError, ValueError, IndexError) as exc:
        state["unavailable"] = str(exc)
    return state


def trace_batch(
    llm: Any, ids: list[list[int]], params: Any, tokenizer: Any, width: int
) -> dict[str, Any]:
    import torch

    from tests.e2e.run_offline_benchmark_gpu import measure_request_diagnostic

    row: dict[str, Any] = {}
    candidates: list[list[tuple[list[int], float]]] = []

    def call(prompts: list[Any], sampling: Any) -> list[Any]:
        before = counters()
        row["start_unix_ns"] = time.time_ns()
        start = time.perf_counter_ns()
        outputs: list[Any] = llm.beam_search(
            prompts, sampling, use_tqdm=False, output_mode="compact"
        )
        searched = time.perf_counter_ns()
        for output in outputs:
            candidates.append(
                [(list(s.token_ids), float(s.cumulative_logprob)) for s in output.sequences]
            )
        materialized = time.perf_counter_ns()
        texts = [
            tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            for group in candidates
            for tokens, _ in group
        ]
        decoded = time.perf_counter_ns()
        torch.accelerator.synchronize()
        end = time.perf_counter_ns()
        after = counters()
        row.update({key: after[key] - before[key] for key in after.keys() & before.keys()})
        row.update(
            total_ms=(end - start) / 1e6,
            search_host_ms=(searched - start) / 1e6,
            materialize_ms=(materialized - searched) / 1e6,
            detokenize_ms=(decoded - materialized) / 1e6,
            sync_ms=(end - decoded) / 1e6,
        )
        for output, expected in zip(outputs, ids, strict=True):
            if tuple(output.prompt_token_ids) != tuple(expected):
                raise RuntimeError("Diagnostic output prompt/order mismatch")
        for text in texts:
            driver.validate_sid_text(text, "L4 trace")
        return outputs

    # "v1" selects the persistent Beam API. The CUDA model runner is V2.
    stages = measure_request_diagnostic(llm, ids, params, "v1", call)
    for key in (
        "prefill_ms",
        "decode_ms",
        "prefill_gpu_compute_ms",
        "decode_gpu_compute_ms",
        "prefill_dispatch_ms",
        "prefill_device_idle_ms",
        "decode_device_idle_ms",
    ):
        row[key] = stages[key]
    for group in candidates:
        if len(group) != width:
            raise RuntimeError("Incomplete Beam output")
        for tokens, score in group:
            if not math.isfinite(score):
                raise RuntimeError("Non-finite Beam score")
            driver.validate_sid_tokens(tokenizer, tokens, "L4 trace")
    row["allocated_bytes"] = torch.accelerator.memory_allocated()
    row["reserved_bytes"] = torch.accelerator.memory_reserved()
    return row


def trace(root: Path) -> None:
    from tests.e2e.run_offline_benchmark_gpu import verify_model_runner

    output = root / "diagnostics"
    setup = json.loads((root / "setup.json").read_text())
    driver.write_json(output / "setup.json", setup)
    args = argparse.Namespace(
        **{
            **setup,
            "output_dir": output,
            "input_len": setup["input_tokens_including_sid_begin"],
            "batch_sizes": [b for _, b, _ in PLAN],
        }
    )
    path = output / "stages.json"
    report: dict[str, Any] = {
        "complete": False,
        "gpu_poll_ms": POLL_MS,
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "idle_seconds": IDLE_SECONDS,
        "settings": {
            k: setup[k]
            for k in (
                "model",
                "revision",
                "beam_width",
                "generated_steps",
                "input_tokens_including_sid_begin",
                "warmup_runs",
                "measured_runs",
                "artifact_digest",
                "tokenizer_digest",
                "benchmark_driver_sha256",
            )
        },
        "rounds": [],
        "cooling_trials": [],
    }
    driver.write_json(path, report)
    canonical = driver._measure_offline_batch
    index = 0
    trial_start = 0.0
    gpu = GpuReadings(output / "gpu-fast.csv")

    def measure(
        llm: Any,
        prompts: Any,
        params: Any,
        tokenizer: Any,
        ids: list[list[int]],
        count: int,
        width: int,
    ) -> float:
        nonlocal index, trial_start
        number, iteration = divmod(index, args.warmup_runs + args.measured_runs)
        index += 1
        label, expected, idle = PLAN[number]
        if count != expected:
            raise RuntimeError("Unexpected diagnostic batch order")
        if index == 1:
            report["runner"] = verify_model_runner(llm, "v2")
            if (root / "prompt_token_ids.json").read_bytes() != (
                output / "prompt_token_ids.json"
            ).read_bytes():
                raise RuntimeError("Diagnostic prompt IDs differ from the gate")
        if iteration == 0:
            if label in COOLING and count == 4:
                trial_start = time.monotonic()
            if idle:
                print(f"L4_IDLE {label} B={count} seconds={idle}", flush=True)
                driver.mark_phase("idle", batch=count, label=label)
                time.sleep(idle)
            row: dict[str, Any] = dict(label=label, batch=count, idle_seconds=idle, samples=[])
            if label in COOLING:
                arm, _ = COOLING[label]
                target = TARGETS[arm]
                row.update(target_c=target, start_c=gpu.temperature())
                status, wait = "disabled", 0.0
                if target is not None:
                    driver.mark_phase("cooldown", batch=count, label=label)
                    status, wait = cooldown(gpu, target)
                row.update(cooling_status=status, wait_s=wait)
            row["pre_warmup_c"] = gpu.temperature()
            if label in COOLING:
                prefix = "WARNING " if row["cooling_status"] in ("timeout", "unavailable") else ""
                print(f"{prefix}L4_COOL {json.dumps(row)}", flush=True)
            driver.mark_phase("warmup", batch=count, label=label)
            report["rounds"].append(row)
        current = report["rounds"][-1]
        samples = current["samples"]
        warmup = iteration < args.warmup_runs
        sample: dict[str, Any]
        if warmup:
            start = time.time_ns()
            elapsed = canonical(llm, prompts, params, tokenizer, ids, count, width)
            sample = {"start_unix_ns": start, "total_ms": elapsed}
        else:
            if not samples:
                current["before"] = snapshot(llm)
                current["pre_measure_c"] = gpu.temperature()
            sample = trace_batch(llm, ids[:count], params, tokenizer, width)
            samples.append(sample)
        start = sample["start_unix_ns"]
        end = start + round(sample["total_ms"] * 1e6)
        readings = gpu.window(start, end)
        sample.update(call_id=index, end_unix_ns=end, gpu=readings)
        phase = "warmup" if warmup else "measured"
        for slot in range(count):
            writer.writerow(
                {
                    "request_id": f"{index}-{slot}",
                    "prompt_index": slot,
                    "label": label,
                    "batch": count,
                    "phase": phase,
                    "pre_warmup_c": current["pre_warmup_c"],
                    **sample,
                    **readings,
                }
            )
        stream.flush()
        print(
            f"L4_CALL {label} B={count} {phase} id={index} ms={sample['total_ms']:.2f} "
            f"gpu_n={readings['gpu_n']} C={readings.get('first_c')}->{readings.get('last_c')} "
            f"MHz={readings.get('sm_mhz')} W={readings.get('power_w')} "
            f"instant_W={readings.get('instant_w')}",
            flush=True,
        )
        if len(samples) == args.measured_runs:
            if label in COOLING and count == 1:
                elapsed_s = time.monotonic() - trial_start
                group = report["rounds"][-3:]
                arm, repeat_id = COOLING[label]
                trial = dict(
                    arm=arm,
                    repeat=repeat_id,
                    total_s=elapsed_s,
                    wait_s=sum(r["wait_s"] for r in group),
                    missed=sum(r["cooling_status"] in ("timeout", "unavailable") for r in group),
                )
                report["cooling_trials"].append(trial)
                print(f"L4_TRIAL {json.dumps(trial)}", flush=True)
            current["after"] = snapshot(llm)
            current["means"] = {
                k: statistics.fmean(s[k] for s in samples)
                for k in sample
                if k.endswith("_ms") and all(k in s for s in samples)
            }
            driver.write_json(path, report)
            print(f"L4_TRACE {label} B={count} {json.dumps(current['means'])}", flush=True)
        return float(sample["total_ms"])

    # Reuse the gate's exact engine settings, padding, warmups and pinned inputs.
    result: dict[str, Any] = {"cases": []}
    fields = (
        "label batch phase call_id request_id prompt_index start_unix_ns end_unix_ns "
        "total_ms prefill_ms decode_ms uuid gpu_n gpu_first_line gpu_last_line pre_warmup_c first_c last_c "
        "temperature_c sm_mhz power_w instant_w"
    ).split()
    with (
        (output / "requests.csv").open("w", newline="") as stream,
        patch.object(driver, "_measure_offline_batch", measure),
    ):
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        driver.run_offline(args, Path(setup["prompt"]).read_text(encoding="utf-8").strip(), result)
    if len(result["cases"]) != len(PLAN) or index != len(PLAN) * (
        args.warmup_runs + args.measured_runs
    ):
        raise RuntimeError("Incomplete L4 trace")
    summary = cooling_summary(report["cooling_trials"])
    report["cooling_summary"] = summary
    print(f"L4_COOL_SUMMARY {json.dumps(summary)}", flush=True)
    report.update(complete=True, vllm_version=result["vllm_version"])
    driver.write_json(path, report)


if __name__ == "__main__":
    root = Path(os.environ["V1_PERF_OUTPUT_DIR"]).resolve()
    if sys.argv[1:] == ["--trace"]:
        os.environ.pop("VLLM_USE_V2_MODEL_RUNNER", None)
        os.environ.update(
            VLLM_ENABLE_V1_MULTIPROCESSING="0",
            VLLM_GR_TARGET_DEVICE="cuda",
            V1_PERF_REPO_ROOT=str(Path.cwd()),
            CUDA_DEVICE_ORDER="PCI_BUS_ID",
        )
        trace(root)
    else:
        sys.exit(run_gate(sys.argv[1:], root))
