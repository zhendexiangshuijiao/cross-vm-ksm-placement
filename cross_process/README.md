# Cross-Process Request-Boundary Page Placement

Hardware-agnostic toolkit for cross-process timed page-queue release placement on Linux.

## Structure

- `config.env.example` — Model, CPU pinning, timing delay, and page-queue window parameters
- `scripts/build_helper.sh` & `scripts/page_queue.cc` — Minimal POSIX/Linux helper library (`libpage_queue.so`)
- `scripts/model_service.py` — Standard HTTP UNet inference service (`GET /health`, `POST /infer`)
- `scripts/profile_timing_sweep.py` — Offline calibration of target weight page first-access timing
- `scripts/peer_placement.py` — Unprivileged peer process (reserve queue → `/infer` → wait delay → release queue)
- `scripts/placement_observer.py` — Verification-only privileged observer (`/proc/<pid>/pagemap`)
- `scripts/run_window_trials.py` — Multi-trial runner

## Requirements

- Linux host with `g++`, `python3`, and a local FP32 Diffusers checkpoint + Python environment (`torch`, `diffusers`, `safetensors`)

## Quick Start

```bash
cp config.env.example config.env
# Edit config.env: set MODEL_DIR, CPU_CORE, and optional PYTHON_BIN / EXTRA_PYTHONPATH

bash scripts/build_helper.sh

# 1. Calibrate target page first-access latency on your host
python3 scripts/profile_timing_sweep.py --trials 5

# 2. Update RELEASE_DELAY_MS in config.env, then run placement trials (do not wrap with sudo)
python3 scripts/run_window_trials.py --trials 10
```
