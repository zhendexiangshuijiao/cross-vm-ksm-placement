#!/usr/bin/env bash
# Cleanly terminate running model-vm and peer-vm QEMU instances.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [ -n "${CONFIG_FILE:-}" ] && [ -f "${CONFIG_FILE}" ]; then
  # shellcheck disable=SC1090
  source "${CONFIG_FILE}"
elif [ -f "${REPO_ROOT}/config.env" ]; then
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/config.env"
fi

RUNTIME_DIR="${RUNTIME_DIR:-/tmp/cross_vm_ksm}"

for f in "${RUNTIME_DIR}/vm_model.pid" "${RUNTIME_DIR}/vm_peer.pid"; do
  if [ -f "${f}" ]; then
    pid="$(cat "${f}")"
    if [ -n "${pid}" ] && kill -0 "${pid}" 2>/dev/null; then
      kill "${pid}" 2>/dev/null || true
      sleep 1
      kill -9 "${pid}" 2>/dev/null || true
    fi
    rm -f "${f}"
  fi
done
rm -f "${RUNTIME_DIR}/vm_model.mon" "${RUNTIME_DIR}/vm_peer.mon"
echo "Stopped VMs (runtime dir: ${RUNTIME_DIR})."
