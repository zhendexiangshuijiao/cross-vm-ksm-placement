#!/usr/bin/env bash
# Portable KVM/QEMU launcher for isolated `model-vm` and `peer-vm` guests.
# Hardware-agnostic: depends only on x86-64 KVM, QEMU with mem-merge=on, and Linux KSM.
set -euo pipefail

ROLE="${1:-}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [ -n "${CONFIG_FILE:-}" ] && [ -f "${CONFIG_FILE}" ]; then
  # shellcheck disable=SC1090
  source "${CONFIG_FILE}"
elif [ -f "${REPO_ROOT}/config.env" ]; then
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/config.env"
fi

WORK_DIR="${WORK_DIR:-${REPO_ROOT}/workdir}"
RUNTIME_DIR="${RUNTIME_DIR:-/tmp/cross_vm_ksm}"
CLOUD_IMG_NAME="${CLOUD_IMG_NAME:-ubuntu-cloudimg-amd64.img}"
MODEL_DISK_NAME="${MODEL_DISK_NAME:-model_disk.ext4}"
BASE_IMG="${BASE_IMG:-${WORK_DIR}/${CLOUD_IMG_NAME}}"
MODEL_DISK="${MODEL_DISK:-${WORK_DIR}/${MODEL_DISK_NAME}}"

MODEL_VM_MEM_MB="${MODEL_VM_MEM_MB:-6144}"
MODEL_VM_CPUS="${MODEL_VM_CPUS:-2}"
MODEL_ROOT_DISK_GB="${MODEL_ROOT_DISK_GB:-10}"
PEER_VM_MEM_MB="${PEER_VM_MEM_MB:-1024}"
PEER_VM_CPUS="${PEER_VM_CPUS:-2}"
PEER_ROOT_DISK_GB="${PEER_ROOT_DISK_GB:-8}"

MODEL_SSH_PORT="${MODEL_SSH_PORT:-22231}"
PEER_SSH_PORT="${PEER_SSH_PORT:-22232}"

PY_MOUNT_MODE="${PY_MOUNT_MODE:-site_packages}"
PY_HOST_PATH="${PY_HOST_PATH:-}"

mkdir -p "${RUNTIME_DIR}" "${WORK_DIR}"

if [ ! -f "${BASE_IMG}" ]; then
  echo "ERROR: Base cloud image not found: ${BASE_IMG}" >&2
  echo "Run scripts/setup_env.sh first or set WORK_DIR / BASE_IMG." >&2
  exit 1
fi

if [ "${ROLE}" = "model" ]; then
  if [ ! -f "${MODEL_DISK}" ]; then
    echo "ERROR: Model disk image not found: ${MODEL_DISK}" >&2
    exit 1
  fi
  if [ ! -f "${WORK_DIR}/seed_model.iso" ]; then
    echo "ERROR: Cloud-init seed ISO not found: ${WORK_DIR}/seed_model.iso" >&2
    exit 1
  fi

  DISK="${WORK_DIR}/model_root.qcow2"
  MODEL_OVL="${WORK_DIR}/model_data.qcow2"
  rm -f "${DISK}" "${MODEL_OVL}" \
        "${RUNTIME_DIR}/vm_model.mon" \
        "${RUNTIME_DIR}/vm_model.pid" \
        "${RUNTIME_DIR}/vm_model_console.log"

  qemu-img create -q -f qcow2 -b "${BASE_IMG}" -F qcow2 "${DISK}" "${MODEL_ROOT_DISK_GB}G"
  qemu-img create -q -f qcow2 -b "${MODEL_DISK}" -F raw "${MODEL_OVL}"

  QEMU_ARGS=(
    -name model-vm
    -machine pc,accel=kvm,mem-merge=on
    -cpu host
    -smp "${MODEL_VM_CPUS}"
    -m "${MODEL_VM_MEM_MB}"
    -drive "file=${DISK},if=virtio,format=qcow2"
    -drive "file=${MODEL_OVL},if=virtio,format=qcow2"
    -cdrom "${WORK_DIR}/seed_model.iso"
    -netdev "user,id=net0,hostfwd=tcp:127.0.0.1:${MODEL_SSH_PORT}-:22"
    -device virtio-net-pci,netdev=net0
    -monitor "unix:${RUNTIME_DIR}/vm_model.mon,server,nowait"
    -pidfile "${RUNTIME_DIR}/vm_model.pid"
    -serial "file:${RUNTIME_DIR}/vm_model_console.log"
    -display none
    -daemonize
  )

  if [ "${PY_MOUNT_MODE}" = "site_packages" ] || [ "${PY_MOUNT_MODE}" = "prefix" ]; then
    if [ -z "${PY_HOST_PATH}" ] || [ ! -d "${PY_HOST_PATH}" ]; then
      echo "ERROR: PY_MOUNT_MODE=${PY_MOUNT_MODE} requires an existing directory PY_HOST_PATH (got: '${PY_HOST_PATH}')" >&2
      exit 1
    fi
    QEMU_ARGS+=(
      -virtfs "local,path=${PY_HOST_PATH},mount_tag=py_env,security_model=none,readonly"
    )
  elif [ "${PY_MOUNT_MODE}" != "guest" ]; then
    echo "ERROR: Unsupported PY_MOUNT_MODE='${PY_MOUNT_MODE}' (use site_packages|prefix|guest)" >&2
    exit 1
  fi

  qemu-system-x86_64 "${QEMU_ARGS[@]}"
  echo "Started model-vm PID=$(cat "${RUNTIME_DIR}/vm_model.pid") (RAM=${MODEL_VM_MEM_MB}MiB, vCPU=${MODEL_VM_CPUS}, SSH=${MODEL_SSH_PORT})"

elif [ "${ROLE}" = "peer" ]; then
  if [ ! -f "${WORK_DIR}/seed_peer.iso" ]; then
    echo "ERROR: Cloud-init seed ISO not found: ${WORK_DIR}/seed_peer.iso" >&2
    exit 1
  fi

  DISK="${WORK_DIR}/peer_root.qcow2"
  rm -f "${DISK}" \
        "${RUNTIME_DIR}/vm_peer.mon" \
        "${RUNTIME_DIR}/vm_peer.pid" \
        "${RUNTIME_DIR}/vm_peer_console.log"

  qemu-img create -q -f qcow2 -b "${BASE_IMG}" -F qcow2 "${DISK}" "${PEER_ROOT_DISK_GB}G"

  qemu-system-x86_64 \
    -name peer-vm \
    -machine pc,accel=kvm,mem-merge=on \
    -cpu host \
    -smp "${PEER_VM_CPUS}" \
    -m "${PEER_VM_MEM_MB}" \
    -drive "file=${DISK},if=virtio,format=qcow2" \
    -cdrom "${WORK_DIR}/seed_peer.iso" \
    -netdev "user,id=net0,hostfwd=tcp:127.0.0.1:${PEER_SSH_PORT}-:22" \
    -device virtio-net-pci,netdev=net0 \
    -monitor "unix:${RUNTIME_DIR}/vm_peer.mon,server,nowait" \
    -pidfile "${RUNTIME_DIR}/vm_peer.pid" \
    -serial "file:${RUNTIME_DIR}/vm_peer_console.log" \
    -display none \
    -daemonize
  echo "Started peer-vm PID=$(cat "${RUNTIME_DIR}/vm_peer.pid") (RAM=${PEER_VM_MEM_MB}MiB, vCPU=${PEER_VM_CPUS}, SSH=${PEER_SSH_PORT})"

else
  echo "Usage: $0 <model|peer>" >&2
  exit 1
fi
