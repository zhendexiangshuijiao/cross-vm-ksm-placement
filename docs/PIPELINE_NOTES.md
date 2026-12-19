# Workflow & Per-Host Calibration Notes

This document summarizes how the upstream submodules (`third_party/DRAMDig`, `third_party/blacksmith`) and the placement workflows (`cross_vm/`, `cross_process/`) fit together conceptually, and lists the parameters that must be calibrated on each physical host.

Upstream submodules are kept unmodified. All numerical values below use a **16 GiB DDR4** host as an illustrative reference only and must be measured on the target machine before use.

---

## Stage 1 — DRAM Address Mapping Discovery (`third_party/DRAMDig`)

DRAM bank/rank/row/column address functions depend on the target CPU memory controller and DIMM geometry, and should be recovered directly on the host machine.

1. Follow `third_party/DRAMDig/README.md` to load SPD/I2C kernel modules (`ee1004` for DDR4, `i2c-i801`, `i2c-dev`) and verify `decode-dimms`.
2. Generate `config.ini` with `sudo python3 detect_setups.py` and run `sudo ./run_dramdig.sh`.
3. **Reference example (16 GiB DDR4, 1 channel, 1 DIMM, dual-rank)**:
   - Geometry: `BANKS_NUMBER_TOTAL 32` (16 banks per rank × 2 ranks), `SPEC_ROW_BITS_NUMBER 16`, `SPEC_COLUMN_BITS_NUMBER 13`, `AVAILABLELENGTH 34` (replace with values reported by `detect_setups.py` on your host).
   - Record the uncovered bank XOR bit-masks, row bit range, and column bit range for Stage 2.

---

## Stage 2 — Blacksmith Calibration & Cross-VM Memory Notes (`third_party/blacksmith`)

Upstream `third_party/blacksmith` ships with default matrices and timing constants for a specific reference platform. Before running it on another host, calibrate the following upstream parameters to match Stage 1 output:

- **`src/Memory/DRAMAddr.cpp`**: Update the address mapping matrices (`DRAM_MTX`, `ADDR_MTX`) and bit shifts/masks (`BK_SHIFT`, `ROW_SHIFT`, `COL_SHIFT`) according to the functions recovered by `DRAMDig`.
- **`include/GlobalDefines.hpp`**:
  - `THRESH`: Row-buffer conflict latency threshold (CPU cycles); calibrate via same-bank vs. different-bank access latency measurements on the target host.
  - `NUM_BANKS`, `DIMM`, `CHANNEL`: Match the host DIMM topology (e.g., `NUM_BANKS 16`, `DIMM 1`, `CHANNEL 1` for a single-channel 16 GiB DDR4 module; adjust for dual-channel / dual-rank setups).
  - `MEM_SIZE`: Contiguous allocation size (default `GB(1)` on a 16 GiB host).
- **CLI flags**: Pass `--ranks <1|2>` and `--dimm-id <id>` matching the physical DIMM.

### Memory-Backing & Virtualization Considerations (Cross-VM Context)

- **Explicit `hugetlbfs` vs. KSM**: Linux KSM skips explicit `hugetlbfs` pages (1 GiB / 2 MiB hugetlbfs). When evaluating Cross-VM KSM page sharing alongside contiguous memory allocations, guest RAM must use standard anonymous memory (4 KiB pages or 2 MiB Transparent Huge Pages with `MADV_MERGEABLE` enabled via QEMU `mem-merge=on`).
- **THP Splitting Behavior**: When host KSM merges a `4 KiB` guest page inside a `2 MiB` THP, Linux splits only the containing `2 MiB` THP into `4 KiB` base pages while leaving other `2 MiB` THPs intact.
- **GPA-to-HPA Offset Preservation**: Inside a `2 MiB`-backed guest region, the low 21 address bits (`[20:0]`) are preserved across KVM EPT/NPT translation (`GPA -> HPA`), whereas higher-order bits (`[21+]`) depend on host physical frame allocation. Address functions that rely on physical bits above bit 20 therefore require host-level verification (e.g., via `cross_vm/scripts/host_pfn_verify.py` in controlled experiments) or superpage-aligned evaluation.

---

## Stage 3 — Page Placement Workflows (`cross_vm/` & `cross_process/`)

- **`cross_vm/` (KVM/QEMU + KSM)**:
  - Copy `cross_vm/config.env.example` to `cross_vm/config.env`. Default sizing targets a **16 GiB DDR4** host (`MODEL_VM_MEM_MB=8192`, `MODEL_VM_CPUS=4`, `PEER_VM_MEM_MB=1024`, `PEER_VM_CPUS=2`, `GUEST_SWAP_GB=0`); adjust to match available host RAM and CPU cores.
  - Set `KSM_SMART_SCAN=0` on Linux 6.x+ hosts for deterministic KSM promotion (`peer_first` pre-locked stable-tree frames vs. `model_first`).
  - Calibrate `KSM_PAGES_TO_SCAN`, `KSM_SLEEP_MS`, and `DELAY_V_SEC` if host scan speed differs.
- **`cross_process/` (Timed Page-Queue Release)**:
  - Copy `cross_process/config.env.example` to `cross_process/config.env`.
  - Always calibrate `RELEASE_DELAY_MS` (and `QUEUE_SPAN_PAGES` if needed) on the physical host using `python3 scripts/profile_timing_sweep.py` before running `scripts/run_window_trials.py`.
