# Page Placement Workflows (Cross-VM & Cross-Process)

Linux page placement workflows alongside unmodified upstream DRAM analysis submodules (`DRAMDig` and `Blacksmith`):

- [`cross_vm/`](cross_vm/README.md) — **Cross-VM KSM Directional Page Placement** across two isolated KVM/QEMU virtual machines using Linux KSM.
- [`cross_process/`](cross_process/README.md) — **Cross-Process Request-Boundary Page Placement** across two host processes using timed anonymous page-queue release.
- [`third_party/DRAMDig`](third_party/DRAMDig) — Upstream DRAM address mapping discovery tool (Git submodule, unmodified).
- [`third_party/blacksmith`](third_party/blacksmith) — Upstream frequency-domain Rowhammer fuzzer (Git submodule, unmodified).
- [`docs/PIPELINE_NOTES.md`](docs/PIPELINE_NOTES.md) — Per-host calibration notes and cross-VM memory-backing considerations (DDR4 16 GiB reference examples).

## Clone

```bash
git clone --recursive https://github.com/zhendexiangshuijiao/cross-vm-ksm-placement.git
```

Each placement subdirectory (`cross_vm/`, `cross_process/`) is self-contained with its own `config.env.example`, scripts, and quick-start instructions.

## Third-Party Attribution & Citations

- **DRAMDig** (Apache-2.0, DAC 2020) — Wang et al., *"DRAMDig: A Knowledge-assisted Tool to Uncover DRAM Address Mapping"*.
- **Blacksmith** (MIT, IEEE S&P 2022) — Jattke et al., *"BLACKSMITH: Scalable Rowhammering in the Frequency Domain"*.

See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for full license references, pinned commit hashes, and BibTeX entries.
