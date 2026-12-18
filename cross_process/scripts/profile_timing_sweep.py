#!/usr/bin/env python3
"""
Offline timing calibration sweep for cross-process request-boundary placement.

Measures the elapsed time between POST /infer arrival and the first memory access
to the tracked tensor page inside `model_service.py`, reporting summary statistics
(min / p50 / mean / max / stdev) to guide RELEASE_DELAY_MS selection on any host.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

from common import (
    DEFAULT_FLAT_IDX,
    DEFAULT_TENSOR_KEY,
    cfg_get,
    http_post_json,
    load_env_file,
    resolve_weight_file,
    target_tensor_layout,
)


def read_until_ready(proc, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    lines = []
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if not line:
            if proc.poll() is not None:
                raise RuntimeError("model_service exited early:\n" + "".join(lines[-40:]))
            time.sleep(0.1)
            continue
        lines.append(line)
        print(line, end="", flush=True)
        if "MODEL_SERVICE_READY" in line:
            return
    raise TimeoutError("Timed out waiting for MODEL_SERVICE_READY")


def stop_process(proc) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10.0)


def summarize(values: list) -> dict:
    ordered = sorted(values)
    return {
        "count": len(ordered),
        "min_ms": round(min(ordered), 3),
        "max_ms": round(max(ordered), 3),
        "mean_ms": round(statistics.fmean(ordered), 3),
        "p50_ms": round(statistics.median(ordered), 3),
        "stdev_ms": round(statistics.stdev(ordered), 3) if len(ordered) > 1 else 0.0,
    }


def main() -> int:
    module_root = Path(__file__).resolve().parents[1]
    script_dir = Path(__file__).resolve().parent

    ap = argparse.ArgumentParser(description="Offline first-access timing calibration sweep.")
    ap.add_argument("--config", default="", help="Optional path to config.env.")
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--model", default="")
    ap.add_argument("--weight-file", default="")
    ap.add_argument("--tensor-key", default="")
    ap.add_argument("--flat-idx", type=int, default=-1)
    ap.add_argument("--profile-page", type=int, default=-1, help="Defaults to target tensor page index.")
    ap.add_argument("--lib", default="")
    ap.add_argument("--host", default="")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--cpu", type=int, default=None)
    ap.add_argument("--torch-threads", type=int, default=0)
    ap.add_argument("--startup-timeout-s", type=float, default=180.0)
    ap.add_argument("--request-timeout-s", type=float, default=180.0)
    ap.add_argument("--cooldown-s", type=float, default=1.0)
    ap.add_argument("--output-jsonl", default="")
    args = ap.parse_args()

    cfg_path = Path(args.config) if args.config else (module_root / "config.env")
    cfg = load_env_file(cfg_path)

    model_dir = args.model or cfg_get(cfg, "MODEL_DIR", "")
    weight_file = resolve_weight_file(model_dir, args.weight_file or cfg_get(cfg, "WEIGHT_FILE", ""))
    tensor_key = args.tensor_key or cfg_get(cfg, "TARGET_TENSOR_KEY", DEFAULT_TENSOR_KEY)
    flat_idx = args.flat_idx if args.flat_idx >= 0 else int(cfg_get(cfg, "TARGET_FLAT_IDX", str(DEFAULT_FLAT_IDX)))
    _, _, _, auto_page = target_tensor_layout(weight_file, tensor_key, flat_idx)
    profile_page = args.profile_page if args.profile_page >= 0 else auto_page

    host = args.host or cfg_get(cfg, "SERVICE_HOST", "127.0.0.1")
    port = args.port or int(cfg_get(cfg, "SERVICE_PORT", "18080"))
    cpu = args.cpu if args.cpu is not None else int(cfg_get(cfg, "CPU_CORE", "0"))
    torch_threads = args.torch_threads or int(cfg_get(cfg, "TORCH_THREADS", "1"))
    py_bin = cfg_get(cfg, "PYTHON_BIN", sys.executable)
    extra_py = cfg_get(cfg, "EXTRA_PYTHONPATH", "")
    lib_path = args.lib or str(module_root / "libpage_queue.so")

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["OMP_NUM_THREADS"] = str(torch_threads)
    env["MKL_NUM_THREADS"] = str(torch_threads)
    py_parts = [str(script_dir)]
    if extra_py:
        py_parts.append(extra_py)
    if env.get("PYTHONPATH"):
        py_parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(py_parts)

    jsonl = open(args.output_jsonl, "w", encoding="utf-8") if args.output_jsonl else None
    records = []
    try:
        for trial in range(1, args.trials + 1):
            cmd = [
                py_bin,
                str(script_dir / "model_service.py"),
                "--model",
                model_dir,
                "--weight-file",
                str(weight_file),
                "--tensor-key",
                tensor_key,
                "--host",
                host,
                "--port",
                str(port),
                "--cpu",
                str(cpu),
                "--torch-threads",
                str(torch_threads),
                "--lib",
                lib_path,
                "--profile-fault-page",
                str(profile_page),
            ]
            print("profile_trial_start: trial=%d profile_page=%d" % (trial, profile_page), flush=True)
            proc = subprocess.Popen(
                cmd,
                cwd=str(module_root),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            try:
                read_until_ready(proc, args.startup_timeout_s)
                t0_ns = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
                status, body_text = http_post_json(
                    "http://%s:%d/infer" % (host, port),
                    {"request": "timing-calibration", "trial": trial},
                    args.request_timeout_s,
                )
                req_ms = (time.clock_gettime_ns(time.CLOCK_MONOTONIC) - t0_ns) / 1_000_000.0
                body = json.loads(body_text)
                rec = {"trial": trial, "status_code": status, "request_elapsed_ms": req_ms, **body}
                records.append(rec)
                print("profile_trial_result:", json.dumps(rec, separators=(",", ":")), flush=True)
                if jsonl:
                    jsonl.write(json.dumps(rec, separators=(",", ":")) + "\n")
                    jsonl.flush()
            finally:
                stop_process(proc)
            if trial < args.trials and args.cooldown_s > 0:
                time.sleep(args.cooldown_s)
    finally:
        if jsonl:
            jsonl.close()

    fault_times = [r["profile_fault_ms"] for r in records if r.get("profile_fired") and "profile_fault_ms" in r]
    if fault_times:
        summary = summarize(fault_times)
        print("profile_fault_ms_summary:", json.dumps(summary, separators=(",", ":")), flush=True)
    else:
        print("profile_fault_ms_summary: no fault events recorded", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
