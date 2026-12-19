#!/usr/bin/env python3
"""
Unprivileged peer process for cross-process request-boundary page placement.

Reserves an anonymous page queue, sends an ordinary HTTP POST /infer request
to `model_service.py`, waits the configured delay (`--release-delay-ms`), and
releases the queued pages with `madvise(MADV_DONTNEED)` so the Linux kernel's
page allocator may recycle them into the service process during demand paging.
"""
import argparse
import json
import os
import threading
import time
from pathlib import Path

from common import (
    DEFAULT_FLAT_IDX,
    DEFAULT_TENSOR_KEY,
    AnonymousPageQueue,
    atomic_write_json,
    drop_target_file_pages,
    http_get_json,
    http_post_json,
    infer_target_info_from_maps,
    load_helper_library,
    print_reuse_report,
    release_queue_span,
    resolve_weight_file,
    scan_process_reuse,
    target_tensor_layout,
    wait_for_json,
)


def wait_for_health(url: str, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    last_err = None
    while time.monotonic() < deadline:
        try:
            status, _ = http_get_json(url.rstrip("/") + "/health", timeout_s=2.0)
            if status == 200:
                return
            last_err = RuntimeError("health returned %d" % status)
        except Exception as exc:
            last_err = exc
        time.sleep(0.2)
    raise RuntimeError("model_service did not become healthy: %s" % last_err)


def post_infer(url: str, timeout_s: float, result: dict) -> None:
    start_ns = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
    try:
        status, body = http_post_json(
            url.rstrip("/") + "/infer",
            {"request": "cross-process-placement"},
            timeout_s,
        )
        elapsed_ms = (time.clock_gettime_ns(time.CLOCK_MONOTONIC) - start_ns) / 1_000_000.0
        result.update(
            {"ok": status == 200, "status_code": status, "elapsed_ms": elapsed_ms, "body": body}
        )
    except Exception as exc:
        elapsed_ms = (time.clock_gettime_ns(time.CLOCK_MONOTONIC) - start_ns) / 1_000_000.0
        result.update({"ok": False, "elapsed_ms": elapsed_ms, "error": str(exc)})


def main() -> int:
    module_root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(
        description="Unprivileged request-boundary page-queue release benchmark."
    )
    ap.add_argument("--url", default="http://127.0.0.1:18080")
    ap.add_argument("--service-pid", type=int, default=-1)
    ap.add_argument("--model", default="")
    ap.add_argument("--weight-file", default="")
    ap.add_argument("--tensor-key", default=DEFAULT_TENSOR_KEY)
    ap.add_argument("--flat-idx", type=int, default=DEFAULT_FLAT_IDX)
    ap.add_argument("--lib", default=str(module_root / "libpage_queue.so"))
    ap.add_argument("--window-pages", type=int, default=20)
    ap.add_argument("--window-skip-pages", type=int, default=-1)
    ap.add_argument("--queue-span-pages", type=int, default=2048)
    ap.add_argument("--release-delay-ms", type=float, default=1000.0)
    ap.add_argument("--cpu", type=int, default=-1)
    ap.add_argument("--health-timeout-s", type=float, default=60.0)
    ap.add_argument("--request-timeout-s", type=float, default=120.0)
    ap.add_argument("--drop-target-file-page", action="store_true")
    ap.add_argument("--drop-page-start", type=int, default=-1)
    ap.add_argument("--drop-page-count", type=int, default=1)
    ap.add_argument("--observer-sync-dir", default="")
    ap.add_argument("--observer-timeout-s", type=float, default=60.0)
    ap.add_argument("--no-phys-verify", action="store_true")
    ap.add_argument("--reuse-print-limit", type=int, default=16)
    args = ap.parse_args()

    if args.cpu >= 0 and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {args.cpu})
        print("peer_process_cpu: %d" % args.cpu, flush=True)

    window_skip = (
        args.window_skip_pages
        if args.window_skip_pages >= 0
        else args.queue_span_pages - args.window_pages
    )
    lib = load_helper_library(Path(args.lib))
    weight_file = resolve_weight_file(args.model, args.weight_file)
    tensor_file_offset, tensor_nbytes, target_tensor_byte_offset, target_tensor_page = (
        target_tensor_layout(weight_file, args.tensor_key, args.flat_idx)
    )

    print("placement_mode: request-boundary", flush=True)
    print("target_tensor_page: %d" % target_tensor_page, flush=True)
    print("release_delay_ms: %s" % args.release_delay_ms, flush=True)

    queue = AnonymousPageQueue(args.queue_span_pages, args.window_pages, window_skip)
    try:
        print(
            "reserved_queue: span_pages=%d window=%d:%d"
            % (queue.span_pages, queue.window_skip_pages, queue.window_skip_pages + queue.window_pages),
            flush=True,
        )

        sync_dir = Path(args.observer_sync_dir) if args.observer_sync_dir else None
        if sync_dir is not None:
            sync_dir.mkdir(parents=True, exist_ok=True)
            atomic_write_json(
                sync_dir / "peer_ready.json",
                {
                    "pid": os.getpid(),
                    "arena": int(queue.arena),
                    "arena_size": int(queue.arena_size),
                    "span_pages": queue.span_pages,
                    "window_pages": queue.window_pages,
                    "window_skip_pages": queue.window_skip_pages,
                    "target_tensor_page": target_tensor_page,
                    "target_tensor_byte_offset": target_tensor_byte_offset,
                    "target_tensor_nbytes": tensor_nbytes,
                    "release_delay_ms": args.release_delay_ms,
                },
            )
            obs_payload = wait_for_json(sync_dir / "observer_ready.json", args.observer_timeout_s)
            print("observer_sync_continue:", json.dumps(obs_payload, separators=(",", ":")), flush=True)

        if args.drop_target_file_page:
            first_pg = args.drop_page_start if args.drop_page_start >= 0 else target_tensor_page
            drop_target_file_pages(
                lib,
                weight_file,
                tensor_file_offset,
                tensor_nbytes,
                first_pg,
                args.drop_page_count,
            )

        wait_for_health(args.url, args.health_timeout_s)

        request_result = {}
        req_thread = threading.Thread(
            target=post_infer, args=(args.url, args.request_timeout_s, request_result), daemon=True
        )
        req_start_ns = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
        req_thread.start()
        if args.release_delay_ms > 0:
            time.sleep(args.release_delay_ms / 1000.0)

        rel_start_ns = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
        release_map = release_queue_span(lib, queue, collect_map=(not args.no_phys_verify))
        rel_elapsed_ms = (time.clock_gettime_ns(time.CLOCK_MONOTONIC) - rel_start_ns) / 1_000_000.0
        since_req_ms = (rel_start_ns - req_start_ns) / 1_000_000.0
        print(
            "queue_release_done: since_request_ms=%.3f release_elapsed_ms=%.3f"
            % (since_req_ms, rel_elapsed_ms),
            flush=True,
        )

        req_thread.join(args.request_timeout_s + 5.0)
        print("infer_request_result:", json.dumps(request_result, separators=(",", ":")), flush=True)

        if sync_dir is not None:
            atomic_write_json(
                sync_dir / "peer_done.json",
                {
                    "ok": bool(request_result.get("ok")),
                    "request_result": request_result,
                    "release_since_request_ms": since_req_ms,
                    "release_elapsed_ms": rel_elapsed_ms,
                },
            )

        if not request_result.get("ok"):
            print("placement_result: request_failed", flush=True)
            return 1

        if args.no_phys_verify:
            print("placement_result: request_completed_observer_deferred", flush=True)
            return 0

        if args.service_pid < 0:
            raise RuntimeError("Direct verification requires --service-pid")
        target_info = infer_target_info_from_maps(
            args.service_pid,
            weight_file,
            tensor_file_offset,
            tensor_nbytes,
            target_tensor_byte_offset,
        )
        if target_info is None:
            raise RuntimeError("Could not derive target tensor mapping from /proc/%d/maps" % args.service_pid)

        hits = scan_process_reuse(
            args.service_pid,
            target_info["target_tensor_ptr"],
            target_info["tensor_nbytes"],
            target_info["target_tensor_byte_offset"],
            release_map,
        )
        print_reuse_report(hits, len(release_map), args.reuse_print_limit)
        target_hits = [h for h in hits if h["tensor_page"] == target_info["target_tensor_page"]]
        win_hits = [h for h in target_hits if h["window_index"] >= 0]
        if win_hits:
            h = win_hits[0]
            print("matched_window_index: %d" % h["window_index"], flush=True)
            print("placed_phys_page: 0x%x" % h["phys_page"], flush=True)
            print("PASS", flush=True)
            return 0
        print("MISS", flush=True)
        return 1
    finally:
        queue.close()


if __name__ == "__main__":
    raise SystemExit(main())
