#!/usr/bin/env bash
# Portable host environment setup for Cross-VM KSM Page Placement.
#
# Performs:
#   1. Prerequisite checks (KVM, QEMU, KSM sysfs, ISO builder, mkfs.ext4).
#   2. Local ed25519 SSH keypair generation inside WORK_DIR (never committed).
#   3. Ubuntu cloud image download (skipped if already present).
#   4. Cloud-init seed ISO generation for `model-vm` and `peer-vm`.
#   5. Private ext4 virtual block disk creation from MODEL_SRC_DIR.
#   6. XOR-masked 4 KiB target/canary template extraction via extract_public_pages.py.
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

WORK_DIR="${WORK_DIR:-${REPO_ROOT}/workdir}"
MODEL_SRC_DIR="${MODEL_SRC_DIR:-}"
CLOUD_IMG_URL="${CLOUD_IMG_URL:-https://cloud-images.ubuntu.com/jammy/current/jammy-server-cloudimg-amd64.img}"
CLOUD_IMG_NAME="${CLOUD_IMG_NAME:-ubuntu-cloudimg-amd64.img}"
MODEL_DISK_NAME="${MODEL_DISK_NAME:-model_disk.ext4}"
GUEST_USER="${GUEST_USER:-ubuntu}"
TARGET_TENSOR_KEY="${TARGET_TENSOR_KEY:-down_blocks.2.attentions.1.transformer_blocks.0.attn2.to_k.weight}"
TARGET_FLAT_IDX="${TARGET_FLAT_IDX:-1068489}"
NUM_TRIALS="${NUM_TRIALS:-10}"

mkdir -p "${WORK_DIR}"

echo "[1/6] Checking host prerequisites..."
for bin in qemu-system-x86_64 qemu-img ssh-keygen python3; do
  if ! command -v "${bin}" >/dev/null 2>&1; then
    echo "ERROR: Missing required tool '${bin}'. Install qemu-system-x86, qemu-utils, openssh-client, python3." >&2
    exit 1
  fi
done

ISO_TOOL=""
if command -v cloud-localds >/dev/null 2>&1; then
  ISO_TOOL="cloud-localds"
elif command -v genisoimage >/dev/null 2>&1; then
  ISO_TOOL="genisoimage"
elif command -v mkisofs >/dev/null 2>&1; then
  ISO_TOOL="mkisofs"
else
  echo "ERROR: Install 'cloud-image-utils' (cloud-localds) or 'genisoimage'/'mkisofs'." >&2
  exit 1
fi

if [ ! -e /dev/kvm ]; then
  echo "WARNING: /dev/kvm not found. Enable hardware virtualization (VT-x / AMD-V) before starting VMs." >&2
fi
if [ ! -d /sys/kernel/mm/ksm ]; then
  echo "WARNING: /sys/kernel/mm/ksm not found. Host kernel must be built with CONFIG_KSM=y." >&2
fi

echo "[2/6] Preparing local guest SSH keypair..."
KEY_PATH="${WORK_DIR}/vm_key"
if [ ! -f "${KEY_PATH}" ]; then
  ssh-keygen -t ed25519 -N "" -C "cross-vm-ksm-guest" -f "${KEY_PATH}" >/dev/null
  chmod 600 "${KEY_PATH}"
  echo "  Generated ${KEY_PATH}"
else
  chmod 600 "${KEY_PATH}"
  echo "  Reusing existing ${KEY_PATH}"
fi
PUB_KEY="$(cat "${KEY_PATH}.pub")"

echo "[3/6] Preparing base Ubuntu cloud image..."
BASE_IMG="${WORK_DIR}/${CLOUD_IMG_NAME}"
if [ ! -f "${BASE_IMG}" ]; then
  echo "  Downloading ${CLOUD_IMG_URL} -> ${BASE_IMG}"
  if command -v curl >/dev/null 2>&1; then
    curl -fL --progress-bar -o "${BASE_IMG}.tmp" "${CLOUD_IMG_URL}"
  elif command -v wget >/dev/null 2>&1; then
    wget -O "${BASE_IMG}.tmp" "${CLOUD_IMG_URL}"
  else
    echo "ERROR: Neither curl nor wget is installed." >&2
    exit 1
  fi
  mv "${BASE_IMG}.tmp" "${BASE_IMG}"
else
  echo "  Reusing existing ${BASE_IMG}"
fi

echo "[4/6] Generating cloud-init seed ISOs (${ISO_TOOL})..."
build_seed() {
  local role="$1"
  local host_name="$2"
  local seed_dir="${WORK_DIR}/seed_${role}"
  local seed_iso="${WORK_DIR}/seed_${role}.iso"
  mkdir -p "${seed_dir}"

  cat > "${seed_dir}/meta-data" <<EOF
instance-id: ${host_name}
local-hostname: ${host_name}
EOF

  cat > "${seed_dir}/user-data" <<EOF
#cloud-config
users:
  - name: ${GUEST_USER}
    sudo: ALL=(ALL) NOPASSWD:ALL
    groups: sudo
    shell: /bin/bash
    ssh_authorized_keys:
      - ${PUB_KEY}
ssh_pwauth: false
package_update: false
EOF

  if [ "${ISO_TOOL}" = "cloud-localds" ]; then
    cloud-localds "${seed_iso}" "${seed_dir}/user-data" "${seed_dir}/meta-data"
  else
    "${ISO_TOOL}" -quiet -output "${seed_iso}" -volid cidata -joliet -rock \
      "${seed_dir}/user-data" "${seed_dir}/meta-data"
  fi
  echo "  Built ${seed_iso}"
}

build_seed "model" "model-vm"
build_seed "peer" "peer-vm"

echo "[5/6] Packaging private ext4 model disk..."
MODEL_DISK="${WORK_DIR}/${MODEL_DISK_NAME}"
if [ -z "${MODEL_SRC_DIR}" ]; then
  echo "  Skipped (MODEL_SRC_DIR is not set). Set MODEL_SRC_DIR in config.env and re-run to package the model disk."
elif [ ! -d "${MODEL_SRC_DIR}" ]; then
  echo "ERROR: MODEL_SRC_DIR does not exist: ${MODEL_SRC_DIR}" >&2
  exit 1
elif [ -f "${MODEL_DISK}" ]; then
  echo "  Reusing existing ${MODEL_DISK}"
else
  if ! command -v mkfs.ext4 >/dev/null 2>&1; then
    echo "ERROR: mkfs.ext4 not found (install e2fsprogs)." >&2
    exit 1
  fi
  MODEL_MB="$(du -smL "${MODEL_SRC_DIR}" | awk '{print $1}')"
  DISK_MB="$((MODEL_MB + 600))"
  echo "  Creating ${MODEL_DISK} (${DISK_MB} MiB) from ${MODEL_SRC_DIR}..."
  truncate -s "${DISK_MB}M" "${MODEL_DISK}.tmp"
  mkfs.ext4 -q -F -d "${MODEL_SRC_DIR}" "${MODEL_DISK}.tmp"
  mv "${MODEL_DISK}.tmp" "${MODEL_DISK}"
  echo "  Built ${MODEL_DISK}"
fi

echo "[6/6] Extracting XOR-masked 4 KiB target and canary templates..."
if [ -n "${MODEL_SRC_DIR}" ] && [ -d "${MODEL_SRC_DIR}" ]; then
  python3 "${SCRIPT_DIR}/extract_public_pages.py" \
    --model-path "${MODEL_SRC_DIR}" \
    --out-dir "${WORK_DIR}/public_pages_xor" \
    --tensor-key "${TARGET_TENSOR_KEY}" \
    --flat-idx "${TARGET_FLAT_IDX}" \
    --num-trials "${NUM_TRIALS}"
else
  echo "  Skipped (MODEL_SRC_DIR is not set)."
fi

echo ""
echo "[SETUP COMPLETE] Workspace ready at: ${WORK_DIR}"
echo "Next steps:"
echo "  1. Optional KSM diagnostic:  sudo python3 scripts/diag_ksm.py"
echo "  2. Run dual scenarios:       sudo python3 scripts/run_cross_vm_benchmark.py --mode scenarios"
echo "  3. Run independent repeats:  sudo python3 scripts/run_cross_vm_benchmark.py --mode repeated --num-trials 10"
