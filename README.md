# Cross-VM KSM Directional Page Placement

Standalone, hardware-agnostic toolkit for verifying **cross-VM directional page placement** under Linux Kernel Same-page Merging (KSM) across two isolated KVM/QEMU virtual machines.

This workflow depends **only** on standard x86-64 Linux virtualization (KVM/QEMU with `mem-merge=on`) and the Linux KSM subsystem (`mm/ksm.c`). It contains **no** hardware-specific memory geometry, **no** platform-specific offsets, and runs on any Linux x86-64 host regardless of CPU generation, memory technology, RAM capacity, or kernel version (Linux 5.x and 6.x+).

---

## Overview

Two completely isolated KVM/QEMU virtual machines run concurrently on the same host with **no shared disk** and **no shared memory devices**:

- **`model-vm`**: Boots from its own root overlay and private virtio-blk model disk (`model_disk.ext4`), loads an unmodified FP32 Diffusers model (`safetensors` zero-copy `mmap`), and executes live CPU inference passes.
- **`peer-vm`**: Boots independently with no access to `model-vm`'s disk. It allocates an anonymous memory pool, selects pre-designated guest-physical frames `V_i` and lower-GPA helper frames `D_i` (`GPA(D_i) < GPA(V_i)`), and populates XOR-decoded public 4 KiB template pages in two phases (`D` first, configurable delay, then `V`).

Because Linux `ksmd` scans a VM's virtual memory in ascending order and promotes the newly matched page (`V`) in place when merging two identical unstable pages (`try_to_merge_two_pages`), `V` is promoted in place into the KSM stable tree. Subsequently, `model-vm`'s matching weight page merges onto `V`'s exact host physical frame (`HPA_model_after == HPA_peer_before`) without modifying `model-vm`'s execution or breaking sharing during inference.

An unprivileged **Canary Copy-on-Write (CoW) write-latency probe** inside `peer-vm` verifies KSM merging without host privileges, while host-side verification (`host_pfn_verify.py`) provides exact GPA → HVA → HPA ground truth via QEMU HMP `gpa2hva`, `/proc/<pid>/pagemap`, `/proc/kpagecount`, and `/proc/kpageflags`.

---

## Repository Structure

```text
cross-vm-ksm-placement/
├── README.md                          # Documentation and usage guide
├── .gitignore                         # Ignores config.env, workdir/, images, keys, results
├── config.env.example                 # Template for all configurable host/VM/KSM parameters
└── scripts/
    ├── setup_env.sh                   # Prepares SSH key, Ubuntu cloud image, seed ISOs, ext4 model disk & XOR templates
    ├── extract_public_pages.py        # Pure-stdlib extractor creating XOR-0xA5 4 KiB target & canary templates
    ├── start_vm.sh                    # Parameterized KVM/QEMU launcher for model-vm and peer-vm
    ├── stop_vms.sh                    # Clean VM teardown and runtime cleanup
    ├── host_pfn_verify.py             # Host ground-truth verifier (HMP gpa2hva + /proc pagemap/kpage*)
    ├── model_vm_service.py            # Guest service inside model-vm (model load, GPA tracking, CPU inference)
    ├── peer_vm_dedup.py               # Guest agent inside peer-vm (two-phase D/V placement + Canary CoW probe)
    ├── run_cross_vm_benchmark.py      # Unified host orchestrator (--mode scenarios | --mode repeated)
    └── diag_ksm.py                    # Standalone kernel-agnostic KSM merge-direction diagnostic
```

---

## Host Requirements

- **Architecture**: x86-64 Linux with hardware virtualization (`/dev/kvm`, Intel VT-x or AMD-V)
- **Kernel**: Linux with KSM enabled (`CONFIG_KSM=y`, `/sys/kernel/mm/ksm/` present; auto-detects `smart_scan` on Linux 6.x+)
- **Packages**: `qemu-system-x86`, `qemu-utils`, `e2fsprogs`, `openssh-client`, `python3`, and one ISO builder (`cloud-image-utils` / `genisoimage` / `mkisofs`)
- **Model & Python Runtime** (for `model-vm`):
  - A local unpacked FP32 Diffusers checkpoint (e.g., `stable-diffusion-2-base` containing `unet/diffusion_pytorch_model.safetensors`).
  - A Python environment with `torch`, `diffusers`, `transformers`, `safetensors`, `accelerate`, and `Pillow` — supplied to `model-vm` via one of three configurable modes (`PY_MOUNT_MODE` in `config.env`):
    - `site_packages`: mounts a host `site-packages` directory read-only via `virtio-9p` (when host and guest share the same Python minor version).
    - `prefix`: mounts a self-contained host conda/venv prefix read-only via `virtio-9p` at the identical path inside the guest (works across differing host/guest OS Python versions).
    - `guest`: uses packages installed directly inside the guest image (`GUEST_PYTHON_BIN`).

---

## Quick Start

### 1. Configure for Your Host

```bash
cp config.env.example config.env
```

Edit `config.env` to set:
- `MODEL_SRC_DIR`: path to your local unpacked FP32 Diffusers model directory.
- `PY_MOUNT_MODE` and `PY_HOST_PATH`: how `model-vm` accesses `torch` / `diffusers` (e.g., your host `site-packages` or conda env prefix).
- `MODEL_VM_MEM_MB`, `PEER_VM_MEM_MB`, `MODEL_VM_CPUS`, `GUEST_SWAP_GB`: size the two VMs to fit comfortably within your host's RAM and CPU core count.

### 2. Prepare Workspace Artifacts

```bash
bash scripts/setup_env.sh
```

This creates `workdir/` (gitignored) containing:
- a locally generated `ed25519` guest SSH key (`workdir/vm_key`),
- the base Ubuntu Server cloud image,
- cloud-init seed ISOs (`seed_model.iso`, `seed_peer.iso`),
- the private model block disk (`model_disk.ext4`), and
- XOR-masked (`0xA5`) public 4 KiB target/canary templates (`workdir/public_pages_xor/`).

### 3. (Optional) Verify Host Kernel KSM Behavior

```bash
sudo python3 scripts/diag_ksm.py
```

Tests in-place promotion direction for both 4 KiB base pages and 2 MiB Transparent Huge Pages (and compares `smart_scan=1` vs `smart_scan=0` on Linux 6.x+ kernels). Original host KSM parameters are always restored automatically.

### 4. Run the Cross-VM Benchmark

**Mode A — Dual-Scenario Multi-Page Suite (`model_first` and `peer_first`)**:

```bash
sudo python3 scripts/run_cross_vm_benchmark.py --mode scenarios --scenario both --num-trials 10
```

- **`model_first`**: `model-vm` loads the model and runs a warm-up inference pass first; `peer-vm` then boots and places `N` tracked target/canary pairs onto its pre-selected frames `V_0..V_{N-1}`, followed by a post-merge inference check and Canary CoW probe.
- **`peer_first`**: `peer-vm` pre-locks `V_0..V_{N-1}` in the host KSM stable tree first; `model-vm` then boots and loads the model, measuring merge latency, strict directional placement, post-inference sharing persistence, and Canary CoW latency.

**Mode B — Independent Repeated Single-Target (`T0`) Trials**:

```bash
sudo python3 scripts/run_cross_vm_benchmark.py --mode repeated --num-trials 10
```

Every trial starts from fresh VMs and asserts zero residual host KSM sharing (`pages_shared == 0, pages_sharing == 0`), placing only the primary target page `T0` and its adjacent canary `C0`, verifying post-inference HPA persistence and CoW write latency, and writing incremental JSON results to `workdir/results/`.

---

## Key Design Notes

- **Kernel-Agnostic KSM Handling**: On Linux 6.x+ kernels where `/sys/kernel/mm/ksm/smart_scan` exists, `smart_scan` defaults to `1` and incrementally skips scanning unmerged pages. `run_cross_vm_benchmark.py` automatically detects this sysfs knob, sets `smart_scan=0` during the run (configurable via `KSM_SMART_SCAN`), and restores every original host KSM parameter in a `finally` block.
- **Zero Accidental Page-Cache Duplicates**: Public 4 KiB templates are stored XOR-masked (`0xA5`) on disk inside `peer-vm` and decoded directly into the anonymous memory pool, preventing guest page-cache pages from racing with `peer-vm`'s selected frames `V`.
- **Live Post-Inference GPA Tracking**: `model_vm_service.py` re-reads `/proc/self/pagemap` for all tracked pages after every inference pass so host-side HPA verification always reflects live guest mappings.
- **No Persistent Side Effects**: Both benchmark modes cleanly terminate QEMU processes and restore all host `/sys/kernel/mm/ksm/*` settings on exit or error.
