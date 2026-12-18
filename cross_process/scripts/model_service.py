#!/usr/bin/env python3
"""
Standard HTTP UNet inference service for cross-process page-reuse benchmarking.

Exposes GET /health and POST /infer with no inter-process coordination hooks.
Optionally supports `--profile-fault-page` for offline first-access timing calibration.
"""
import argparse
import ctypes
import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from common import (
    DEFAULT_TENSOR_KEY,
    PAGE_SIZE,
    load_helper_library,
    resolve_weight_file,
)


def find_submodule(module, dotted_path: str):
    current = module
    for part in dotted_path.split("."):
        current = current[int(part)] if part.isdigit() else getattr(current, part)
    return current


def load_unet(model_dir: Path, weight_file: Path, tensor_key: str):
    from diffusers import UNet2DConditionModel
    import safetensors.torch

    print("MODEL_SERVICE_PHASE load_config", flush=True)
    config = UNet2DConditionModel.load_config(model_dir / "unet")
    unet = UNet2DConditionModel.from_config(config)
    print("MODEL_SERVICE_PHASE load_safetensors", flush=True)
    state_dict = safetensors.torch.load_file(str(weight_file), device="cpu")
    target_tensor = state_dict[tensor_key]
    print("MODEL_SERVICE_PHASE assign_state_dict", flush=True)
    load_result = unet.load_state_dict(state_dict, strict=True, assign=True)
    if load_result.missing_keys or load_result.unexpected_keys:
        raise RuntimeError(
            "UNet state_dict mismatch: missing=%s unexpected=%s"
            % (load_result.missing_keys, load_result.unexpected_keys)
        )
    module_path = tensor_key.rsplit(".weight", 1)[0]
    current = find_submodule(unet, module_path)
    if current.weight.data_ptr() != target_tensor.data_ptr():
        raise RuntimeError("Assigned UNet parameter does not share safetensors storage.")
    unet.eval()
    return unet, target_tensor


class ServiceState:
    def __init__(self, torch_mod, unet, target_tensor, profile_lib, profile_page: int):
        self.torch = torch_mod
        self.unet = unet
        self.target_tensor = target_tensor
        self.profile_lib = profile_lib
        self.profile_page = profile_page

    def forward_once(self) -> dict:
        torch = self.torch
        probe_installed = False
        if self.profile_lib and self.profile_page >= 0:
            addr = self.target_tensor.data_ptr() + self.profile_page * PAGE_SIZE
            rc = self.profile_lib.install_fault_timing_probe(ctypes.c_void_p(addr))
            if rc != 0:
                raise RuntimeError("install_fault_timing_probe failed with code %d" % rc)
            probe_installed = True

        device = next(self.unet.parameters()).device
        sample = torch.randn(1, 4, 64, 64, dtype=torch.float32, device=device)
        timestep = torch.tensor([1], dtype=torch.long, device=device)
        encoder_hidden_states = torch.randn(1, 77, 1024, dtype=torch.float32, device=device)
        start_ns = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
        try:
            with torch.no_grad():
                out = self.unet(
                    sample, timestep, encoder_hidden_states=encoder_hidden_states
                ).sample
        finally:
            elapsed_ms = (time.clock_gettime_ns(time.CLOCK_MONOTONIC) - start_ns) / 1_000_000.0
            fired_time_ns = ctypes.c_uint64(0)
            fired = 0
            if probe_installed:
                fired = self.profile_lib.fault_timing_probe_status(ctypes.byref(fired_time_ns))
                self.profile_lib.uninstall_fault_timing_probe()

        result = {
            "shape": list(out.shape),
            "mean": float(out.mean()),
            "elapsed_ms": elapsed_ms,
        }
        if probe_installed:
            result["profile_page"] = self.profile_page
            result["profile_fired"] = bool(fired)
            if fired:
                result["profile_fault_ms"] = (fired_time_ns.value - start_ns) / 1_000_000.0
        return result


def make_handler(state: ServiceState):
    class Handler(BaseHTTPRequestHandler):
        server_version = "ModelService/1.0"

        def log_message(self, fmt, *args):
            print("MODEL_SERVICE_HTTP", self.address_string(), fmt % args, flush=True)

        def send_json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self.send_json(200, {"status": "ok"})
                return
            self.send_json(404, {"error": "not_found"})

        def do_POST(self):
            if self.path != "/infer":
                self.send_json(404, {"error": "not_found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            if length:
                self.rfile.read(length)
            try:
                result = state.forward_once()
            except Exception as exc:
                self.send_json(500, {"error": str(exc)})
                return
            self.send_json(200, result)

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description="HTTP UNet service for cross-process page-reuse tests.")
    ap.add_argument("--model", required=True, help="Local Diffusers model directory.")
    ap.add_argument("--weight-file", default="", help="Optional explicit UNet .safetensors path.")
    ap.add_argument("--tensor-key", default=DEFAULT_TENSOR_KEY)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--torch-threads", type=int, default=1)
    ap.add_argument("--cpu", type=int, default=-1)
    ap.add_argument("--lib", default="", help="Path to libpage_queue.so (for --profile-fault-page).")
    ap.add_argument(
        "--profile-fault-page",
        type=int,
        default=-1,
        help="Offline calibration only: record first access latency of this tensor page index.",
    )
    args = ap.parse_args()

    if args.cpu >= 0 and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {args.cpu})
        print("MODEL_SERVICE_CPU %d" % args.cpu, flush=True)

    import torch

    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)
    if args.seed >= 0:
        torch.manual_seed(args.seed)

    weight_path = resolve_weight_file(args.model, args.weight_file)
    unet, target_tensor = load_unet(Path(args.model), weight_path, args.tensor_key)

    profile_lib = None
    if args.profile_fault_page >= 0:
        lib_path = Path(args.lib) if args.lib else (Path(__file__).resolve().parents[1] / "libpage_queue.so")
        profile_lib = load_helper_library(lib_path)
        print("MODEL_SERVICE_PROFILE_PROBE page=%d" % args.profile_fault_page, flush=True)

    state = ServiceState(torch, unet, target_tensor, profile_lib, args.profile_fault_page)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(
        "MODEL_SERVICE_READY pid=%d url=http://%s:%d" % (os.getpid(), args.host, args.port),
        flush=True,
    )
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
