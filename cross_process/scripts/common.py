#!/usr/bin/env python3
"""
Shared pure-Python utilities for the hardware-agnostic Cross-Process
request-boundary page-queue placement workflow.
"""
import ctypes
import json
import mmap
import os
import struct
import time
import urllib.error
import urllib.request
from pathlib import Path

PAGE_SIZE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
DEFAULT_TENSOR_KEY = "down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_v.weight"
DEFAULT_FLAT_IDX = 164297


def load_env_file(path: Path) -> dict:
    cfg = {}
    if not path or not path.is_file():
        return cfg
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip()
            if len(v) >= 2 and ((v[0] == v[-1] == '"') or (v[0] == v[-1] == "'")):
                v = v[1:-1]
            cfg[k] = v
    return cfg


def cfg_get(file_cfg: dict, key: str, default: str = "") -> str:
    env_val = os.environ.get(key)
    if env_val is not None and env_val != "":
        return env_val
    file_val = file_cfg.get(key)
    if file_val is not None and file_val != "":
        return file_val
    return default


def resolve_weight_file(model_dir: str, weight_file: str) -> Path:
    if weight_file:
        p = Path(weight_file)
        if p.is_file():
            return p
        raise FileNotFoundError("Weight file not found: %s" % p)
    if not model_dir:
        raise ValueError("Set MODEL_DIR / --model or WEIGHT_FILE / --weight-file.")
    candidate = Path(model_dir) / "unet" / "diffusion_pytorch_model.safetensors"
    if candidate.is_file():
        return candidate
    raise FileNotFoundError("Could not locate UNet safetensors at %s" % candidate)


def load_helper_library(path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path.resolve()))
    lib.discard_virtual_page.argtypes = [ctypes.c_void_p]
    lib.discard_virtual_page.restype = ctypes.c_int

    lib.drop_file_page_cache.argtypes = [ctypes.c_char_p, ctypes.c_uint64]
    lib.drop_file_page_cache.restype = ctypes.c_int

    lib.probe_virtual_page.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.probe_virtual_page.restype = ctypes.c_int

    lib.install_fault_timing_probe.argtypes = [ctypes.c_void_p]
    lib.install_fault_timing_probe.restype = ctypes.c_int

    lib.fault_timing_probe_status.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
    lib.fault_timing_probe_status.restype = ctypes.c_int

    lib.uninstall_fault_timing_probe.argtypes = []
    lib.uninstall_fault_timing_probe.restype = ctypes.c_int
    return lib


def target_tensor_layout(weight_file: Path, tensor_key: str, flat_idx: int):
    """Parse safetensors JSON header without requiring PyTorch."""
    with open(weight_file, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
    if tensor_key not in header:
        raise KeyError("Tensor key '%s' not found in %s" % (tensor_key, weight_file))
    meta = header[tensor_key]
    dtype = meta["dtype"]
    elem_sizes = {"F32": 4, "F16": 2, "BF16": 2, "F64": 8, "I32": 4, "I64": 8}
    if dtype not in elem_sizes:
        raise ValueError("Unsupported tensor dtype: %s" % dtype)
    elem_size = elem_sizes[dtype]
    start_off, end_off = meta["data_offsets"]
    tensor_nbytes = end_off - start_off
    target_tensor_byte_offset = flat_idx * elem_size
    if not (0 <= target_tensor_byte_offset < tensor_nbytes):
        raise IndexError("flat_idx=%d out of bounds for %d-byte tensor" % (flat_idx, tensor_nbytes))
    tensor_file_offset = 8 + header_len + start_off
    target_tensor_page = target_tensor_byte_offset // PAGE_SIZE
    return tensor_file_offset, tensor_nbytes, target_tensor_byte_offset, target_tensor_page


class AnonymousPageQueue:
    """Holds a faulted anonymous mmap arena representing the page-release queue."""

    def __init__(self, span_pages: int, window_pages: int, window_skip_pages: int):
        if span_pages <= 0 or window_pages <= 0:
            raise ValueError("span_pages and window_pages must be positive")
        if window_skip_pages < 0 or window_skip_pages + window_pages > span_pages:
            raise ValueError("target window must fit inside queue span")
        self.span_pages = span_pages
        self.window_pages = window_pages
        self.window_skip_pages = window_skip_pages
        self.arena_size = span_pages * PAGE_SIZE
        self._buf = mmap.mmap(
            -1,
            self.arena_size,
            flags=mmap.MAP_PRIVATE,
            prot=mmap.PROT_READ | mmap.PROT_WRITE,
        )
        self.arena = ctypes.addressof(ctypes.c_char.from_buffer(self._buf))
        # Touch every page so the kernel backs the entire queue with physical frames
        for i in range(span_pages):
            self._buf[i * PAGE_SIZE] = i & 0xFF

    def window_index_for(self, span_index: int) -> int:
        if self.window_skip_pages <= span_index < self.window_skip_pages + self.window_pages:
            return span_index - self.window_skip_pages
        return -1

    def close(self) -> None:
        if self._buf is not None:
            self._buf.close()
            self._buf = None


def probe_phys_page(lib: ctypes.CDLL, address: int):
    phys_page = ctypes.c_uint64(0)
    present = ctypes.c_int(0)
    rc = lib.probe_virtual_page(
        ctypes.c_void_p(address),
        ctypes.byref(phys_page),
        ctypes.byref(present),
    )
    if rc != 0 or not present.value:
        return None
    return int(phys_page.value)


def release_queue_span(lib: ctypes.CDLL, queue: AnonymousPageQueue, collect_map: bool = False):
    release_map = []
    released_window = 0
    released_padding = 0
    for index in range(queue.span_pages):
        page = queue.arena + index * PAGE_SIZE
        win_idx = queue.window_index_for(index)
        if collect_map:
            phys = probe_phys_page(lib, page)
            if phys is not None:
                release_map.append(
                    {"phys_page": phys, "span_index": index, "window_index": win_idx}
                )
        rc = lib.discard_virtual_page(ctypes.c_void_p(page))
        if rc != 0:
            raise RuntimeError("discard_virtual_page failed with code %d" % rc)
        if win_idx >= 0:
            released_window += 1
        else:
            released_padding += 1
    print(
        "queue_release_summary: span_pages=%d window_pages=%d padding_pages=%d"
        % (queue.span_pages, released_window, released_padding),
        flush=True,
    )
    return release_map


def drop_target_file_pages(
    lib: ctypes.CDLL,
    weight_file: Path,
    tensor_file_offset: int,
    tensor_nbytes: int,
    first_page: int,
    page_count: int,
) -> None:
    tensor_pages = (tensor_nbytes + PAGE_SIZE - 1) // PAGE_SIZE
    first_page = max(0, min(first_page, tensor_pages))
    last_page = min(tensor_pages, first_page + page_count) if page_count > 0 else tensor_pages
    print(
        "page_cache_drop: range=%d:%d total_pages=%d" % (first_page, last_page, tensor_pages),
        flush=True,
    )
    encoded = os.fsencode(weight_file)
    for page_index in range(first_page, last_page):
        rc = lib.drop_file_page_cache(encoded, tensor_file_offset + page_index * PAGE_SIZE)
        if rc != 0:
            raise RuntimeError("drop_file_page_cache failed with code %d" % rc)


def read_pid_pagemap(pid: int, address: int, require_pfn: bool = True):
    path = Path("/proc/%d/pagemap" % pid)
    offset = (address // PAGE_SIZE) * 8
    with open(path, "rb") as f:
        f.seek(offset)
        data = f.read(8)
    if len(data) != 8:
        return False, None
    entry = int.from_bytes(data, "little")
    if (entry & (1 << 63)) == 0:
        return False, None
    pfn = entry & ((1 << 54) - 1)
    if pfn == 0:
        if not require_pfn:
            return True, None
        raise RuntimeError("PFN hidden by kernel; run observer with root or CAP_SYS_ADMIN.")
    return True, pfn * PAGE_SIZE


def infer_target_info_from_maps(
    pid: int,
    weight_file: Path,
    tensor_file_offset: int,
    tensor_nbytes: int,
    target_tensor_byte_offset: int,
):
    target_path = Path(weight_file).resolve()
    maps_path = Path("/proc/%d/maps" % pid)
    try:
        lines = maps_path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return None

    candidates = []
    seen = set()
    for line in lines:
        fields = line.split(maxsplit=5)
        if len(fields) < 6:
            continue
        addr_range, _perms, offset_text, mapped_path = fields[0], fields[1], fields[2], fields[5]
        try:
            if Path(mapped_path).resolve() != target_path:
                continue
        except OSError:
            continue
        start_s, end_s = addr_range.split("-", 1)
        start = int(start_s, 16)
        end = int(end_s, 16)
        file_offset = int(offset_text, 16)
        file_end = file_offset + (end - start)
        if file_offset <= tensor_file_offset < file_end:
            tensor_ptr = start + (tensor_file_offset - file_offset)
            if tensor_ptr in seen:
                continue
            seen.add(tensor_ptr)
            candidates.append(
                {
                    "pid": pid,
                    "target_tensor_ptr": tensor_ptr,
                    "tensor_nbytes": tensor_nbytes,
                    "target_tensor_byte_offset": target_tensor_byte_offset,
                    "target_tensor_page": target_tensor_byte_offset // PAGE_SIZE,
                }
            )
    return candidates[-1] if candidates else None


def scan_process_reuse(
    pid: int,
    target_tensor_ptr: int,
    tensor_nbytes: int,
    target_tensor_byte_offset: int,
    release_map: list,
) -> list:
    by_phys = {}
    for entry in release_map:
        by_phys.setdefault(entry["phys_page"], []).append(entry)

    target_tensor_page = target_tensor_byte_offset // PAGE_SIZE
    tensor_pages = (tensor_nbytes + PAGE_SIZE - 1) // PAGE_SIZE
    hits = []
    for tensor_page in range(tensor_pages):
        present, phys = read_pid_pagemap(
            pid, target_tensor_ptr + tensor_page * PAGE_SIZE, require_pfn=True
        )
        if not present or phys is None:
            continue
        for entry in by_phys.get(phys, []):
            hits.append(
                {
                    "tensor_page": tensor_page,
                    "target_page_delta": tensor_page - target_tensor_page,
                    "phys_page": phys,
                    "span_index": entry["span_index"],
                    "window_index": entry["window_index"],
                }
            )
    return hits


def print_reuse_report(hits: list, released_pages: int, print_limit: int) -> None:
    print(
        "reuse_summary: released_pages=%d target_tensor_reused_pages=%d"
        % (released_pages, len(hits)),
        flush=True,
    )
    for hit in hits[:print_limit]:
        wtxt = "window_index=%d" % hit["window_index"] if hit["window_index"] >= 0 else "window_index=none"
        print(
            "reuse_hit: tensor_page=%d span_index=%d %s phys=0x%x target_page_delta=%d"
            % (hit["tensor_page"], hit["span_index"], wtxt, hit["phys_page"], hit["target_page_delta"]),
            flush=True,
        )
    if hits:
        nearest = min(hits, key=lambda h: abs(h["target_page_delta"]))
        print(
            "nearest_reuse_hit: tensor_page=%d span_index=%d window_index=%d phys=0x%x target_page_delta=%d"
            % (
                nearest["tensor_page"],
                nearest["span_index"],
                nearest["window_index"],
                nearest["phys_page"],
                nearest["target_page_delta"],
            ),
            flush=True,
        )


def atomic_write_json(path: Path, payload: dict) -> None:
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
        f.write("\n")
    os.replace(tmp, path)


def wait_for_json(path: Path, timeout_s: float) -> dict:
    path = Path(path)
    deadline = time.monotonic() + timeout_s
    last_err = None
    while time.monotonic() < deadline:
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as exc:
            last_err = exc
        time.sleep(0.05)
    raise TimeoutError("Timed out waiting for %s: %s" % (path, last_err))


def http_get_json(url: str, timeout_s: float):
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def http_post_json(url: str, payload: dict, timeout_s: float):
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        text = resp.read().decode("utf-8")
        return resp.status, text
