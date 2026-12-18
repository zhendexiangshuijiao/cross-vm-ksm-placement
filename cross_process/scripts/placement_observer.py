#!/usr/bin/env python3
"""
Privileged verification-only observer for cross-process page-queue placement.

Snapshots the peer process's reserved queue PFNs prior to release, waits for
inference completion, and inspects `/proc/<service-pid>/pagemap` to check whether
the service's target weight page reused any released physical frame.
"""
import argparse
import json
import time
from pathlib import Path

from common import (
    DEFAULT_FLAT_IDX,
    DEFAULT_TENSOR_KEY,
    PAGE_SIZE,
    atomic_write_json,
    infer_target_info_from_maps,
    print_reuse_report,
    read_pid_pagemap,
    resolve_weight_file,
    scan_process_reuse,
    target_tensor_layout,
    wait_for_json,
)


def collect_peer_release_map(
    peer_pid: int, arena: int, span_pages: int, window_skip: int, window_pages: int
) -> list:
    release_map = []
    win_end = window_skip + window_pages
    for idx in range(span_pages):
        addr = arena + idx * PAGE_SIZE
        present, phys = read_pid_pagemap(peer_pid, addr, require_pfn=True)
        if not present or phys is None:
            continue
        win_idx = idx - window_skip if window_skip <= idx < win_end else -1
        release_map.append({"phys_page": phys, "span_index": idx, "window_index": win_idx})
    return release_map


def main() -> int:
    ap = argparse.ArgumentParser(description="Root-only verification observer for page-reuse trials.")
    ap.add_argument("--sync-dir", required=True)
    ap.add_argument("--service-pid", type=int, required=True)
    ap.add_argument("--model", default="")
    ap.add_argument("--weight-file", default="")
    ap.add_argument("--tensor-key", default=DEFAULT_TENSOR_KEY)
    ap.add_argument("--flat-idx", type=int, default=DEFAULT_FLAT_IDX)
    ap.add_argument("--timeout-s", type=float, default=180.0)
    ap.add_argument("--reuse-print-limit", type=int, default=16)
    ap.add_argument("--release-map-json", default="")
    ap.add_argument("--result-json", default="")
    args = ap.parse_args()

    sync_dir = Path(args.sync_dir)
    sync_dir.mkdir(parents=True, exist_ok=True)

    ready = wait_for_json(sync_dir / "peer_ready.json", args.timeout_s)
    peer_pid = int(ready["pid"])
    arena = int(ready["arena"])
    span_pages = int(ready["span_pages"])
    window_pages = int(ready["window_pages"])
    window_skip = int(ready["window_skip_pages"])
    print(
        "observer_peer_ready: pid=%d arena=0x%x span_pages=%d window=%d:%d"
        % (peer_pid, arena, span_pages, window_skip, window_skip + window_pages),
        flush=True,
    )

    t0_ns = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
    release_map = collect_peer_release_map(peer_pid, arena, span_pages, window_skip, window_pages)
    collect_ms = (time.clock_gettime_ns(time.CLOCK_MONOTONIC) - t0_ns) / 1_000_000.0
    print(
        "observer_release_map_collected: pages=%d elapsed_ms=%.3f" % (len(release_map), collect_ms),
        flush=True,
    )
    if args.release_map_json:
        atomic_write_json(Path(args.release_map_json), release_map)

    atomic_write_json(
        sync_dir / "observer_ready.json",
        {"release_map_pages": len(release_map), "collect_elapsed_ms": collect_ms},
    )

    done = wait_for_json(sync_dir / "peer_done.json", args.timeout_s)
    print("observer_peer_done:", json.dumps(done, separators=(",", ":")), flush=True)

    weight_file = resolve_weight_file(args.model, args.weight_file)
    tensor_file_offset, tensor_nbytes, target_tensor_byte_offset, _ = target_tensor_layout(
        weight_file, args.tensor_key, args.flat_idx
    )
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

    result = {
        "target_tensor_page": target_info["target_tensor_page"],
        "released_pages": len(release_map),
        "target_hit_count": len(target_hits),
        "window_hit_count": len(win_hits),
        "pass": bool(win_hits),
        "nearest_target_hit": target_hits[0] if target_hits else None,
    }
    if win_hits:
        h = win_hits[0]
        print("matched_window_index: %d" % h["window_index"], flush=True)
        print("placed_phys_page: 0x%x" % h["phys_page"], flush=True)
        print("PASS", flush=True)
    else:
        print("MISS", flush=True)

    if args.result_json:
        atomic_write_json(Path(args.result_json), result)
    return 0 if win_hits else 1


if __name__ == "__main__":
    raise SystemExit(main())
