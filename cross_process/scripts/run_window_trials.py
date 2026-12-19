#!/usr/bin/env python3
"""
One-command runner for repeated Cross-Process request-boundary page placement trials.

Run as a normal unprivileged user; invokes `sudo` only for `placement_observer.py`
to read `/proc/<pid>/pagemap` PFNs for ground-truth verification.
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from common import (
    DEFAULT_FLAT_IDX,
    DEFAULT_TENSOR_KEY,
    cfg_get,
    load_env_file,
    resolve_weight_file,
)


def make_env(script_dir: Path, torch_threads: int, extra_py: str) -> dict:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["OMP_NUM_THREADS"] = str(torch_threads)
    env["MKL_NUM_THREADS"] = str(torch_threads)
    parts = [str(script_dir)]
    if extra_py:
        parts.append(extra_py)
    if env.get("PYTHONPATH"):
        parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def sudo_env_command(env: dict, cmd: list) -> list:
    keep = [
        "PYTHONUNBUFFERED=%s" % env.get("PYTHONUNBUFFERED", "1"),
        "PYTHONPATH=%s" % env.get("PYTHONPATH", ""),
        "OMP_NUM_THREADS=%s" % env.get("OMP_NUM_THREADS", "1"),
        "MKL_NUM_THREADS=%s" % env.get("MKL_NUM_THREADS", "1"),
    ]
    return ["sudo", "env", *keep, *cmd]


def wait_for_service_ready(proc, log_path: Path, timeout_s: float) -> int:
    deadline = time.monotonic() + timeout_s
    pid_re = re.compile(r"pid=(\d+)")
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError("model_service exited early; see %s" % log_path)
        if log_path.exists():
            text = log_path.read_text(encoding="utf-8", errors="replace")
            if "MODEL_SERVICE_READY" in text:
                for line in text.splitlines():
                    if "MODEL_SERVICE_READY" not in line:
                        continue
                    m = pid_re.search(line)
                    if m:
                        return int(m.group(1))
                raise RuntimeError("MODEL_SERVICE_READY line missing pid; see %s" % log_path)
        time.sleep(0.2)
    raise TimeoutError("Timed out waiting for model_service; see %s" % log_path)


def terminate_process(proc) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10.0)


def kill_pid(pid: int) -> None:
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        return


def summarize(results: list) -> dict:
    passed = sum(1 for r in results if r and r.get("pass"))
    reused = 0
    rows = []
    for idx, r in enumerate(results, 1):
        hit = None if r is None else r.get("nearest_target_hit")
        if hit is not None:
            reused += 1
        rows.append(
            {
                "trial": idx,
                "pass": None if r is None else bool(r.get("pass")),
                "span_index": None if hit is None else hit.get("span_index"),
                "window_index": None if hit is None else hit.get("window_index"),
                "target_hit_count": None if r is None else r.get("target_hit_count"),
            }
        )
    return {
        "trials": len(results),
        "passed": passed,
        "pass_rate": round(passed / len(results), 4) if results else 0.0,
        "target_reused": reused,
        "target_reuse_rate": round(reused / len(results), 4) if results else 0.0,
        "rows": rows,
    }


def main() -> int:
    module_root = Path(__file__).resolve().parents[1]
    script_dir = Path(__file__).resolve().parent

    ap = argparse.ArgumentParser(
        description="Multi-trial runner for Cross-Process request-boundary page placement."
    )
    ap.add_argument("--config", default="", help="Path to config.env (defaults to cross_process/config.env).")
    ap.add_argument("--trials", type=int, default=0)
    ap.add_argument("--release-delay-ms", type=float, default=None)
    ap.add_argument("--queue-span-pages", type=int, default=0)
    ap.add_argument("--window-pages", type=int, default=0)
    ap.add_argument("--window-skip-pages", type=int, default=-1)
    ap.add_argument("--cpu", type=int, default=None)
    ap.add_argument("--host", default="")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--torch-threads", type=int, default=0)
    ap.add_argument("--startup-timeout-s", type=float, default=180.0)
    ap.add_argument("--trial-timeout-s", type=float, default=240.0)
    ap.add_argument("--model", default="")
    ap.add_argument("--weight-file", default="")
    ap.add_argument("--tensor-key", default="")
    ap.add_argument("--flat-idx", type=int, default=-1)
    ap.add_argument("--lib", default="")
    ap.add_argument("--output-dir", default="")
    ap.add_argument("--skip-sudo-check", action="store_true")
    args = ap.parse_args()

    if os.geteuid() == 0:
        raise SystemExit(
            "Do not run the entire script as root; run as a normal user so sudo is used only by the observer."
        )

    cfg_path = Path(args.config) if args.config else (module_root / "config.env")
    cfg = load_env_file(cfg_path)

    model_dir = args.model or cfg_get(cfg, "MODEL_DIR", "")
    weight_file = resolve_weight_file(model_dir, args.weight_file or cfg_get(cfg, "WEIGHT_FILE", ""))
    tensor_key = args.tensor_key or cfg_get(cfg, "TARGET_TENSOR_KEY", DEFAULT_TENSOR_KEY)
    flat_idx = args.flat_idx if args.flat_idx >= 0 else int(cfg_get(cfg, "TARGET_FLAT_IDX", str(DEFAULT_FLAT_IDX)))

    trials = args.trials or int(cfg_get(cfg, "TRIALS", "10"))
    release_delay_ms = (
        args.release_delay_ms
        if args.release_delay_ms is not None
        else float(cfg_get(cfg, "RELEASE_DELAY_MS", "1000"))
    )
    queue_span = args.queue_span_pages or int(cfg_get(cfg, "QUEUE_SPAN_PAGES", "2048"))
    window_pages = args.window_pages or int(cfg_get(cfg, "WINDOW_PAGES", "20"))
    cfg_skip = cfg_get(cfg, "WINDOW_SKIP_PAGES", "")
    if args.window_skip_pages >= 0:
        window_skip = args.window_skip_pages
    elif cfg_skip != "":
        window_skip = int(cfg_skip)
    else:
        window_skip = queue_span - window_pages

    if window_skip < 0 or window_skip + window_pages > queue_span:
        raise SystemExit("Target window must fit inside queue span.")

    cpu = args.cpu if args.cpu is not None else int(cfg_get(cfg, "CPU_CORE", "0"))
    host = args.host or cfg_get(cfg, "SERVICE_HOST", "127.0.0.1")
    port = args.port or int(cfg_get(cfg, "SERVICE_PORT", "18080"))
    torch_threads = args.torch_threads or int(cfg_get(cfg, "TORCH_THREADS", "1"))
    py_bin = cfg_get(cfg, "PYTHON_BIN", sys.executable)
    extra_py = cfg_get(cfg, "EXTRA_PYTHONPATH", "")
    lib_path = Path(args.lib) if args.lib else (module_root / "libpage_queue.so")
    if not lib_path.is_file():
        raise SystemExit("Helper library not found: %s (run bash scripts/build_helper.sh)" % lib_path)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) if args.output_dir else (module_root / "trials" / ts)
    output_dir.mkdir(parents=True, exist_ok=True)

    env = make_env(script_dir, torch_threads, extra_py)
    if not args.skip_sudo_check:
        subprocess.run(["sudo", "-v"], check=True)

    print(
        "run_config:",
        json.dumps(
            {
                "trials": trials,
                "release_delay_ms": release_delay_ms,
                "queue_span_pages": queue_span,
                "window_pages": window_pages,
                "window_skip_pages": window_skip,
                "cpu": cpu,
                "port": port,
                "output_dir": str(output_dir),
            },
            separators=(",", ":"),
        ),
        flush=True,
    )

    results = []
    for trial in range(1, trials + 1):
        prefix = output_dir / ("trial%03d" % trial)
        sync_dir = output_dir / ("trial%03d.sync" % trial)
        sync_dir.mkdir(exist_ok=True)
        service_log = prefix.with_suffix(".service.log")
        peer_log = prefix.with_suffix(".peer.log")
        observer_log = prefix.with_suffix(".observer.log")
        result_json = prefix.with_suffix(".result.json")

        print("trial_start: %d/%d" % (trial, trials), flush=True)
        svc_proc = None
        obs_proc = None
        svc_pid = None
        try:
            with open(service_log, "w", encoding="utf-8") as out:
                svc_proc = subprocess.Popen(
                    [
                        py_bin,
                        str(script_dir / "model_service.py"),
                        "--cpu",
                        str(cpu),
                        "--torch-threads",
                        str(torch_threads),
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
                    ],
                    cwd=str(module_root),
                    env=env,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
            svc_pid = wait_for_service_ready(svc_proc, service_log, args.startup_timeout_s)

            obs_cmd = [
                py_bin,
                str(script_dir / "placement_observer.py"),
                "--sync-dir",
                str(sync_dir),
                "--service-pid",
                str(svc_pid),
                "--model",
                model_dir,
                "--weight-file",
                str(weight_file),
                "--tensor-key",
                tensor_key,
                "--flat-idx",
                str(flat_idx),
                "--timeout-s",
                str(args.trial_timeout_s),
                "--reuse-print-limit",
                "8",
                "--result-json",
                str(result_json),
            ]
            with open(observer_log, "w", encoding="utf-8") as out:
                obs_proc = subprocess.Popen(
                    sudo_env_command(env, obs_cmd),
                    cwd=str(module_root),
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    text=True,
                )

            peer_cmd = [
                py_bin,
                str(script_dir / "peer_placement.py"),
                "--cpu",
                str(cpu),
                "--url",
                "http://%s:%d" % (host, port),
                "--lib",
                str(lib_path),
                "--model",
                model_dir,
                "--weight-file",
                str(weight_file),
                "--tensor-key",
                tensor_key,
                "--flat-idx",
                str(flat_idx),
                "--window-pages",
                str(window_pages),
                "--window-skip-pages",
                str(window_skip),
                "--queue-span-pages",
                str(queue_span),
                "--release-delay-ms",
                str(release_delay_ms),
                "--drop-target-file-page",
                "--observer-sync-dir",
                str(sync_dir),
                "--observer-timeout-s",
                str(args.trial_timeout_s),
                "--no-phys-verify",
            ]
            with open(peer_log, "w", encoding="utf-8") as out:
                peer = subprocess.run(
                    peer_cmd,
                    cwd=str(module_root),
                    env=env,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=args.trial_timeout_s,
                )

            obs_rc = obs_proc.wait(timeout=30)
            result = json.loads(result_json.read_text(encoding="utf-8")) if result_json.exists() else None
            results.append(result)
            hit = None if result is None else result.get("nearest_target_hit")
            print(
                "trial_result:",
                json.dumps(
                    {
                        "trial": trial,
                        "peer_rc": peer.returncode,
                        "observer_rc": obs_rc,
                        "pass": None if result is None else bool(result.get("pass")),
                        "span_index": None if hit is None else hit.get("span_index"),
                        "window_index": None if hit is None else hit.get("window_index"),
                    },
                    separators=(",", ":"),
                ),
                flush=True,
            )
        except Exception as exc:
            results.append(None)
            print("trial_error:", json.dumps({"trial": trial, "error": str(exc)}, separators=(",", ":")), flush=True)
            if obs_proc and obs_proc.poll() is None:
                terminate_process(obs_proc)
        finally:
            if svc_pid is not None and svc_proc is not None and svc_pid != svc_proc.pid:
                kill_pid(svc_pid)
            if svc_proc is not None:
                terminate_process(svc_proc)
            time.sleep(1.0)

    summary = summarize(results)
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("summary:", json.dumps(summary, separators=(",", ":")), flush=True)
    print("summary_path: %s" % summary_path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
