# Cross-VM KSM Page Placement

Hardware-agnostic toolkit for cross-VM directional page placement under Linux KVM/QEMU and KSM.

## Structure

- `config.env.example` — Host/VM/KSM configuration template
- `scripts/setup_env.sh` — Prepare SSH key, cloud image, seed ISOs, model disk, and XOR page templates
- `scripts/run_cross_vm_benchmark.py` — Run dual-scenario (`--mode scenarios`) or repeated single-page (`--mode repeated`) benchmarks
- `scripts/model_vm_service.py` & `scripts/peer_vm_dedup.py` — Guest-side services for `model-vm` and `peer-vm`
- `scripts/host_pfn_verify.py` & `scripts/diag_ksm.py` — Host GPA-to-HPA verification and KSM diagnostic

## Requirements

- x86-64 Linux host with `/dev/kvm` and `/sys/kernel/mm/ksm`
- `qemu-system-x86`, `qemu-utils`, `e2fsprogs`, `openssh-client`, `python3`, and `cloud-image-utils` (or `genisoimage`)
- Local FP32 Diffusers checkpoint + Python environment (`torch`, `diffusers`, `safetensors`, `Pillow`)

## Quick Start

```bash
cp config.env.example config.env
# Edit config.env: set MODEL_SRC_DIR, PY_MOUNT_MODE, PY_HOST_PATH, and VM RAM/vCPU sizing

bash scripts/setup_env.sh

# Optional: verify host KSM behavior
sudo python3 scripts/diag_ksm.py

# Run benchmark (restores host KSM settings and stops VMs automatically)
sudo python3 scripts/run_cross_vm_benchmark.py --mode scenarios --scenario both
# Or independent repeated trials on primary target page:
sudo python3 scripts/run_cross_vm_benchmark.py --mode repeated --num-trials 10
```
