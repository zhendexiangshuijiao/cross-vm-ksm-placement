// Minimal, hardware-agnostic Linux helper library for cross-process page-queue
// release, page-cache eviction, /proc/self/pagemap probing, and offline
// first-access fault-timing calibration.
//
// Depends strictly on standard POSIX / Linux interfaces; contains no hardware
// or memory-controller geometry assumptions.

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

namespace {

size_t SystemPageSize() {
  static size_t cached = 0;
  if (cached == 0) {
    long ps = sysconf(_SC_PAGESIZE);
    cached = (ps > 0) ? static_cast<size_t>(ps) : 4096ULL;
  }
  return cached;
}

uint8_t* PageBase(void* addr) {
  uintptr_t mask = ~(static_cast<uintptr_t>(SystemPageSize()) - 1ULL);
  return reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(addr) & mask);
}

uint64_t MonotonicTimeNs() {
  struct timespec ts;
  if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
    return 0;
  }
  return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL +
         static_cast<uint64_t>(ts.tv_nsec);
}

struct FaultTimingProbeState {
  volatile sig_atomic_t installed = 0;
  volatile sig_atomic_t fired = 0;
  uint8_t* page = nullptr;
  size_t page_size = 4096;
  volatile uint64_t fired_time_ns = 0;
  struct sigaction previous {};
};

FaultTimingProbeState g_fault_probe;

void FaultTimingProbeHandler(int signum, siginfo_t* info, void* context) {
  (void)context;
  uintptr_t fault_addr = reinterpret_cast<uintptr_t>(info ? info->si_addr : nullptr);
  uintptr_t hook_page = reinterpret_cast<uintptr_t>(g_fault_probe.page);
  if (g_fault_probe.installed && hook_page != 0 &&
      fault_addr >= hook_page &&
      fault_addr < hook_page + g_fault_probe.page_size) {
    if (!g_fault_probe.fired) {
      g_fault_probe.fired_time_ns = MonotonicTimeNs();
      g_fault_probe.fired = 1;
    }
    mprotect(g_fault_probe.page, g_fault_probe.page_size, PROT_READ);
    return;
  }

  sigaction(SIGSEGV, &g_fault_probe.previous, nullptr);
  if (g_fault_probe.previous.sa_flags & SA_SIGINFO) {
    if (g_fault_probe.previous.sa_sigaction) {
      g_fault_probe.previous.sa_sigaction(signum, info, context);
      return;
    }
  } else if (g_fault_probe.previous.sa_handler == SIG_IGN) {
    return;
  } else if (g_fault_probe.previous.sa_handler &&
             g_fault_probe.previous.sa_handler != SIG_DFL) {
    g_fault_probe.previous.sa_handler(signum);
    return;
  }
  raise(signum);
}

}  // namespace

extern "C" {

int discard_virtual_page(void* address) {
  if (!address) return 2;
  uint8_t* page = PageBase(address);
  if (madvise(page, SystemPageSize(), MADV_DONTNEED) != 0) {
    perror("madvise(MADV_DONTNEED)");
    return 1;
  }
  return 0;
}

int drop_file_page_cache(const char* path, uint64_t absolute_file_offset) {
  if (!path) return 2;
  int fd = open(path, O_RDONLY);
  if (fd < 0) {
    perror("open for page-cache drop");
    return 1;
  }
  size_t ps = SystemPageSize();
  off_t page_start = static_cast<off_t>(absolute_file_offset & ~(static_cast<uint64_t>(ps) - 1ULL));
  int rc = posix_fadvise(fd, page_start, static_cast<off_t>(ps), POSIX_FADV_DONTNEED);
  close(fd);
  if (rc != 0) {
    errno = rc;
    perror("posix_fadvise(POSIX_FADV_DONTNEED)");
    return 1;
  }
  return 0;
}

int probe_virtual_page(void* address, uint64_t* phys_page, int* present) {
  if (!address || !phys_page || !present) return 2;
  *phys_page = 0;
  *present = 0;

  size_t ps = SystemPageSize();
  uintptr_t vpn = reinterpret_cast<uintptr_t>(PageBase(address)) / ps;
  int fd = open("/proc/self/pagemap", O_RDONLY);
  if (fd < 0) {
    perror("open /proc/self/pagemap");
    return 1;
  }
  uint64_t entry = 0;
  ssize_t n = pread(fd, &entry, sizeof(entry), static_cast<off_t>(vpn * sizeof(entry)));
  close(fd);
  if (n != static_cast<ssize_t>(sizeof(entry))) {
    return 1;
  }
  if ((entry & (1ULL << 63)) == 0) {
    return 0;
  }
  *present = 1;
  uint64_t pfn = entry & ((1ULL << 54) - 1ULL);
  if (pfn == 0) {
    return 1;
  }
  *phys_page = pfn * static_cast<uint64_t>(ps);
  return 0;
}

int install_fault_timing_probe(void* address) {
  if (!address) return 2;
  if (g_fault_probe.installed) return 3;

  memset(&g_fault_probe.previous, 0, sizeof(g_fault_probe.previous));
  g_fault_probe.page_size = SystemPageSize();
  g_fault_probe.page = PageBase(address);
  g_fault_probe.fired = 0;
  g_fault_probe.fired_time_ns = 0;

  struct sigaction action {};
  action.sa_sigaction = FaultTimingProbeHandler;
  sigemptyset(&action.sa_mask);
  action.sa_flags = SA_SIGINFO;
  if (sigaction(SIGSEGV, &action, &g_fault_probe.previous) != 0) {
    perror("sigaction(SIGSEGV)");
    return 1;
  }
  if (mprotect(g_fault_probe.page, g_fault_probe.page_size, PROT_NONE) != 0) {
    perror("mprotect(PROT_NONE)");
    sigaction(SIGSEGV, &g_fault_probe.previous, nullptr);
    return 1;
  }
  g_fault_probe.installed = 1;
  return 0;
}

int fault_timing_probe_status(uint64_t* fired_time_ns) {
  if (fired_time_ns) {
    *fired_time_ns = static_cast<uint64_t>(g_fault_probe.fired_time_ns);
  }
  return g_fault_probe.fired ? 1 : 0;
}

int uninstall_fault_timing_probe() {
  if (!g_fault_probe.installed) return 0;
  mprotect(g_fault_probe.page, g_fault_probe.page_size, PROT_READ);
  sigaction(SIGSEGV, &g_fault_probe.previous, nullptr);
  g_fault_probe.installed = 0;
  return 0;
}

}  // extern "C"
