#!/usr/bin/env python3
"""
Host-side physical frame verifier using QEMU HMP `gpa2hva` (strict GPA-matched)
and Host /proc/<pid>/pagemap, /proc/kpagecount, /proc/kpageflags.

Hardware-agnostic: relies exclusively on standard Linux kernel /proc interfaces
and QEMU's Human Monitor Protocol (HMP) over Unix domain sockets.
"""
import re
import socket
import struct
import time

PAGE_SIZE = 4096
KPF_KSM_BIT = 21
KPF_THP_BIT = 22


def _drain(sock: socket.socket, wait_s: float = 0.1) -> None:
    sock.settimeout(wait_s)
    while True:
        try:
            data = sock.recv(4096)
            if not data:
                break
        except socket.timeout:
            break


def hmp_gpa2hva_batch(sock_path: str, gpa_hex_list):
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect(sock_path)
    _drain(sock, 0.1)
    out_map = {}
    try:
        for gpa_hex in gpa_hex_list:
            gpa_int = int(gpa_hex, 16)
            gpa_norm = hex(gpa_int)
            sock.sendall(("gpa2hva %s\n" % gpa_norm).encode())
            sock.settimeout(3.0)
            buf = b""
            pat = re.compile(
                r"for\s+0x0*%x\b[^\n]*?is\s+(0x[0-9a-fA-F]+)" % gpa_int,
                re.IGNORECASE,
            )
            hva_val = None
            deadline = time.time() + 5.0
            while time.time() < deadline:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                buf += chunk
                clean = re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", buf.decode(errors="ignore"))
                match = pat.search(clean)
                if match and clean.rstrip().endswith("(qemu)"):
                    hva_val = int(match.group(1), 16)
                    break
            if hva_val is None:
                clean = re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", buf.decode(errors="ignore"))
                match = pat.search(clean)
                if match:
                    hva_val = int(match.group(1), 16)
                else:
                    raise RuntimeError(
                        "Failed to parse gpa2hva for %s on %s:\n%r"
                        % (gpa_norm, sock_path, clean)
                    )
            out_map[gpa_hex] = hva_val
    finally:
        sock.close()
    return out_map


def hva_to_hpa(qemu_pid: int, hva: int):
    with open("/proc/%d/pagemap" % qemu_pid, "rb") as f:
        f.seek((hva // PAGE_SIZE) * 8)
        entry = struct.unpack("Q", f.read(8))[0]
    present = bool((entry >> 63) & 1)
    pfn = entry & ((1 << 55) - 1)
    hpa = (pfn * PAGE_SIZE) + (hva % PAGE_SIZE)
    return present, pfn, hpa


def inspect_pfn(pfn: int):
    with open("/proc/kpagecount", "rb") as f:
        f.seek(pfn * 8)
        cnt = struct.unpack("Q", f.read(8))[0]
    with open("/proc/kpageflags", "rb") as f:
        f.seek(pfn * 8)
        flags = struct.unpack("Q", f.read(8))[0]
    return cnt, bool(flags & (1 << KPF_KSM_BIT)), bool(flags & (1 << KPF_THP_BIT))


def resolve_vm_gpas_batch(sock_path: str, qemu_pid: int, gpa_hex_list):
    hva_map = hmp_gpa2hva_batch(sock_path, gpa_hex_list)
    res = []
    for gpa_hex in gpa_hex_list:
        hva = hva_map[gpa_hex]
        present, pfn, hpa = hva_to_hpa(qemu_pid, hva)
        cnt, is_ksm, is_thp = (
            inspect_pfn(pfn) if (present and pfn > 0) else (0, False, False)
        )
        res.append(
            {
                "gpa": gpa_hex,
                "hva": hex(hva),
                "present": present,
                "pfn": hex(pfn),
                "hpa": hex(hpa),
                "kpagecount": cnt,
                "is_ksm": is_ksm,
                "is_thp": is_thp,
            }
        )
    return res
