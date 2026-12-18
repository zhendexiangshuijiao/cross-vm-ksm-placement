# Page Placement Toolkits (Cross-VM & Cross-Process)

Hardware-agnostic Linux toolkits containing two independent page placement workflows:

- [`cross_vm/`](cross_vm/README.md) — **Cross-VM KSM Directional Page Placement** across two isolated KVM/QEMU virtual machines using Linux KSM.
- [`cross_process/`](cross_process/README.md) — **Cross-Process Request-Boundary Page Placement** across two host processes using timed anonymous page-queue release.

Each subdirectory is self-contained with its own `config.env.example`, scripts, and quick-start instructions.
