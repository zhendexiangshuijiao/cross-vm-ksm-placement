#!/usr/bin/env python3
"""
Kernel-agnostic Linux KSM directional-merge diagnostic.

Tests whether Linux `ksmd` deterministically promotes the higher-address page V
in-place when lower-address helper D and higher-address target V receive identical
content (for both 4 KiB base pages and 2 MiB Transparent Huge Pages).
Automatically detects whether the host kernel exposes `/sys/kernel/mm/ksm/smart_scan`
(Linux 6.x+) and always restores all original KSM settings on exit.

Run with: sudo python3 scripts/diag_ksm.py
"""
import ctypes
import mmap
import os
import struct
import sys
import time

MADV_MERGEABLE = 12
MADV_HUGEPAGE = 14
MADV_NOHUGEPAGE = 15
PAGE_SIZE = 4096
KSM_DIR = "/sys/kernel/mm/ksm"


def va_info(va: int):
    with open("/proc/self/pagemap", "rb") as f:
        f.seek((va // PAGE_SIZE) * 8)
        entry = struct.unpack("Q", f.read(8))[0]
    pfn = entry & ((1 << 55) - 1)
    with open("/proc/kpagecount", "rb") as f:
        f.seek(pfn * 8)
        cnt = struct.unpack("Q", f.read(8))[0]
    with open("/proc/kpageflags", "rb") as f:
        f.seek(pfn * 8)
        fl = struct.unpack("Q", f.read(8))[0]
    return pfn, cnt, bool(fl & (1 << 21)), bool(fl & (1 << 22))


def read_sys(key: str) -> str:
    with open(os.path.join(KSM_DIR, key), "r") as f:
        return f.read().strip()


def write_sys(key: str, val) -> None:
    path = os.path.join(KSM_DIR, key)
    if os.path.exists(path):
        with open(path, "w") as f:
            f.write("%s\n" % val)


def run_probe(libc, label: str, advice_flag: int, smart_label: str) -> None:
    sz = 8 * 1024 * 1024
    buf = mmap.mmap(-1, sz, flags=mmap.MAP_PRIVATE, prot=mmap.PROT_READ | mmap.PROT_WRITE)
    try:
        base = ctypes.addressof(ctypes.c_char.from_buffer(buf))
        libc.madvise(base, sz, advice_flag)
        libc.madvise(base, sz, MADV_MERGEABLE)
        for i in range(sz // PAGE_SIZE):
            buf[i * PAGE_SIZE : i * PAGE_SIZE + 8] = struct.pack("Q", 0x55AA000000000000 + i)
        time.sleep(0.3)

        pairs = [(10 + i, 1800 - i) for i in range(5)]
        before = [(va_info(base + d * PAGE_SIZE), va_info(base + v * PAGE_SIZE)) for d, v in pairs]
        for d, v in pairs:
            pat = os.urandom(PAGE_SIZE)
            buf[d * PAGE_SIZE : (d + 1) * PAGE_SIZE] = pat
            buf[v * PAGE_SIZE : (v + 1) * PAGE_SIZE] = pat

        t0 = time.time()
        after = before
        for _ in range(100):
            after = [(va_info(base + d * PAGE_SIZE), va_info(base + v * PAGE_SIZE)) for d, v in pairs]
            if all(ad[0] == av[0] and av[2] for ad, av in after):
                break
            time.sleep(0.05)
        dt = time.time() - t0
        high_wins = sum(1 for (_, bv), (_, av) in zip(before, after) if av[0] == bv[0] and av[2])
        low_wins = sum(1 for (bd, _), (_, av) in zip(before, after) if av[0] == bd[0] and av[2])
        thp_cnt = sum(1 for _, bv in before if bv[3])
        print(
            "[%s %s] merged_in=%.2fs high_wins=%d/5 low_wins=%d/5 init_thp=%d/5"
            % (smart_label, label, dt, high_wins, low_wins, thp_cnt)
        )
    finally:
        buf.close()


def main() -> None:
    if os.geteuid() != 0:
        sys.exit("ERROR: Run with sudo.")
    if not os.path.isdir(KSM_DIR):
        sys.exit("ERROR: Linux KSM sysfs not available at %s" % KSM_DIR)

    libc = ctypes.CDLL("libc.so.6")
    libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]

    has_smart = os.path.exists(os.path.join(KSM_DIR, "smart_scan"))
    keys = ["run", "pages_to_scan", "sleep_millisecs"] + (["smart_scan"] if has_smart else [])
    orig = {k: read_sys(k) for k in keys}
    print("Host KSM original:", orig)

    try:
        write_sys("run", 1)
        write_sys("pages_to_scan", 20000)
        write_sys("sleep_millisecs", 5)

        modes = [("smart_scan=1", 1), ("smart_scan=0", 0)] if has_smart else [("smart_scan=N/A", None)]
        for smart_label, smart_val in modes:
            if smart_val is not None:
                write_sys("smart_scan", smart_val)
            for label, flag in [("4KB", MADV_NOHUGEPAGE), ("2MB_THP", MADV_HUGEPAGE)]:
                run_probe(libc, label, flag, smart_label)
    finally:
        for k, v in orig.items():
            write_sys(k, v)
        print("Restored host KSM:", {k: read_sys(k) for k in keys})


if __name__ == "__main__":
    main()
