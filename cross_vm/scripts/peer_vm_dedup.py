#!/usr/bin/env python3
"""
Guest-side co-tenant KSM placement agent running inside `peer-vm`.

Allocates an anonymous memory pool, selects N pre-designated target frames
V_0..V_{N-1} together with lower-GPA helper frames D_0..D_{N-1} (GPA_D < GPA_V),
writes XOR-decoded public template pages in two phases (D first, optional delay,
then V so Linux ksmd deterministically promotes V in-place into the KSM stable
tree), and measures unprivileged Canary Copy-on-Write (CoW) write latency.

Hardware-agnostic: uses only standard POSIX mmap and Linux /proc/self/pagemap.
"""
import argparse
import ctypes
import hashlib
import json
import mmap
import os
import struct
import time

PAGE_SIZE = 4096


def load_page_bytes(pages_dir: str, prefix: str, idx: int) -> bytes:
    xp = os.path.join(pages_dir, "%s_%d.xor" % (prefix, idx))
    if os.path.exists(xp):
        with open(xp, "rb") as f:
            return bytes(b ^ 0xA5 for b in f.read())
    bp = os.path.join(pages_dir, "%s_%d.bin" % (prefix, idx))
    with open(bp, "rb") as f:
        return f.read()


def gva_to_gpa(gva: int) -> int:
    with open("/proc/self/pagemap", "rb") as f:
        f.seek((gva // PAGE_SIZE) * 8)
        entry = struct.unpack("Q", f.read(8))[0]
    if not ((entry >> 63) & 1):
        raise RuntimeError("GVA %s not present in guest RAM!" % hex(gva))
    return ((entry & ((1 << 55) - 1)) * PAGE_SIZE) + (gva % PAGE_SIZE)


def save_state(path: str, state: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2)
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Guest-side KSM directional page placement agent.")
    ap.add_argument("--pages-dir", required=True, help="Directory containing target_*.xor and canary_*.xor files.")
    ap.add_argument("--num-trials", type=int, default=10, help="Number of target/canary page pairs to place.")
    ap.add_argument(
        "--delay-v-sec",
        type=float,
        default=1.5,
        help="Delay in seconds between writing helper pages D and target frames V.",
    )
    ap.add_argument(
        "--helper-layout",
        choices=["low_end", "adjacent"],
        default="low_end",
        help="Placement of lower-GPA helper D relative to V ('low_end' or immediately 'adjacent').",
    )
    ap.add_argument("--pool-pages", type=int, default=0, help="Override anonymous pool size in 4 KiB pages.")
    ap.add_argument("--state-file", default="/tmp/peer_state.json")
    ap.add_argument("--trigger-write", default="/tmp/do_write")
    ap.add_argument("--trigger-cow", default="/tmp/do_cow")
    args = ap.parse_args()

    n = args.num_trials
    pool_pages = args.pool_pages if args.pool_pages > 0 else max(512, n * 20)
    buf = mmap.mmap(
        -1,
        pool_pages * PAGE_SIZE,
        flags=mmap.MAP_PRIVATE,
        prot=mmap.PROT_READ | mmap.PROT_WRITE,
    )
    base_gva = ctypes.addressof(ctypes.c_char.from_buffer(buf))
    for i in range(pool_pages):
        buf[i * PAGE_SIZE : i * PAGE_SIZE + 16] = struct.pack("QQ", 0xABCDEF0123456789, i)

    gpa_list = sorted((gva_to_gpa(base_gva + i * PAGE_SIZE), i) for i in range(pool_pages))
    trials = []
    for t in range(n):
        t_bytes = load_page_bytes(args.pages_dir, "target", t)
        c_bytes = load_page_bytes(args.pages_dir, "canary", t)
        if len(t_bytes) != PAGE_SIZE or len(c_bytes) != PAGE_SIZE:
            raise ValueError("Template page %d must be exactly %d bytes." % (t, PAGE_SIZE))

        if args.helper_layout == "adjacent":
            # Place D immediately below V in GPA order (minimizes GPA_V - GPA_D gap)
            gpa_v, idx_v = gpa_list[pool_pages - 1 - t * 4]
            gpa_d, idx_d = gpa_list[pool_pages - 2 - t * 4]
            mid = pool_pages // 2
            gpa_c, idx_c = gpa_list[mid - t * 4]
            gpa_cd, idx_cd = gpa_list[mid - 1 - t * 4]
            gpa_p, idx_p = gpa_list[t * 4]
        else:
            # Place helpers at the low GPA end and target frames at the high GPA end
            gpa_d, idx_d = gpa_list[t * 4]
            gpa_cd, idx_cd = gpa_list[n * 4 + t * 4]
            gpa_v, idx_v = gpa_list[pool_pages - 1 - t * 4]
            gpa_c, idx_c = gpa_list[pool_pages - 1 - n * 4 - t * 4]
            gpa_p, idx_p = gpa_list[n * 8 + t * 4]

        if not (gpa_d < gpa_v and gpa_cd < gpa_c):
            raise AssertionError("Expected GPA_D < GPA_V and GPA_CD < GPA_C")

        trials.append(
            {
                "trial": t,
                "idx_v": idx_v,
                "gpa_v": hex(gpa_v),
                "idx_d": idx_d,
                "gpa_d": hex(gpa_d),
                "gpa_gap_v_d_bytes": gpa_v - gpa_d,
                "idx_c": idx_c,
                "gpa_c": hex(gpa_c),
                "idx_cd": idx_cd,
                "gpa_cd": hex(gpa_cd),
                "idx_p": idx_p,
                "gpa_p": hex(gpa_p),
                "target_sha256": hashlib.sha256(t_bytes).hexdigest(),
                "canary_sha256": hashlib.sha256(c_bytes).hexdigest(),
            }
        )

    state = {
        "pid": os.getpid(),
        "helper_layout": args.helper_layout,
        "delay_v_sec": args.delay_v_sec,
        "written": False,
        "write_timestamp": None,
        "cow_done": False,
        "cow_results": [],
        "trials": trials,
    }
    save_state(args.state_file, state)
    print(
        "[PEER-VM] Allocated %d pages (%d trial pairs, layout=%s). Ready for BEFORE-HPA snapshot."
        % (pool_pages, n, args.helper_layout),
        flush=True,
    )

    while not os.path.exists(args.trigger_write):
        time.sleep(0.15)
    os.remove(args.trigger_write)

    # Phase 1: write lower-GPA helper pages D first
    for item in trials:
        t = item["trial"]
        buf[item["idx_d"] * PAGE_SIZE : (item["idx_d"] + 1) * PAGE_SIZE] = load_page_bytes(
            args.pages_dir, "target", t
        )
        buf[item["idx_cd"] * PAGE_SIZE : (item["idx_cd"] + 1) * PAGE_SIZE] = load_page_bytes(
            args.pages_dir, "canary", t
        )

    if args.delay_v_sec > 0:
        time.sleep(args.delay_v_sec)

    # Phase 2: write higher-GPA target frames V so ksmd promotes V in-place
    for item in trials:
        t = item["trial"]
        buf[item["idx_v"] * PAGE_SIZE : (item["idx_v"] + 1) * PAGE_SIZE] = load_page_bytes(
            args.pages_dir, "target", t
        )
        buf[item["idx_c"] * PAGE_SIZE : (item["idx_c"] + 1) * PAGE_SIZE] = load_page_bytes(
            args.pages_dir, "canary", t
        )

    state["written"] = True
    state["write_timestamp"] = time.time()
    save_state(args.state_file, state)
    print(
        "[PEER-VM] Populated %d target & canary pairs (delay_v=%ss)." % (n, args.delay_v_sec),
        flush=True,
    )

    while not os.path.exists(args.trigger_cow):
        time.sleep(0.15)
    os.remove(args.trigger_cow)

    cow_results = []
    _ = time.perf_counter_ns()
    for item in trials:
        p_off = item["idx_p"] * PAGE_SIZE
        c_off = item["idx_c"] * PAGE_SIZE
        t0 = time.perf_counter_ns()
        buf[p_off] = buf[p_off] ^ 0x01
        t1 = time.perf_counter_ns()
        t2 = time.perf_counter_ns()
        buf[c_off] = buf[c_off] ^ 0x01
        t3 = time.perf_counter_ns()
        t4 = time.perf_counter_ns()
        buf[c_off] = buf[c_off] ^ 0x01
        t5 = time.perf_counter_ns()
        cow_results.append(
            {
                "trial": item["trial"],
                "private_write_ns": t1 - t0,
                "canary_first_write_ns": t3 - t2,
                "canary_second_write_ns": t5 - t4,
            }
        )

    state["cow_done"] = True
    state["cow_results"] = cow_results
    save_state(args.state_file, state)
    print("[PEER-VM] CoW latency probe completed.", flush=True)

    while True:
        time.sleep(10)


if __name__ == "__main__":
    main()
