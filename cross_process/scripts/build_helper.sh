#!/usr/bin/env bash
# Build the minimal hardware-agnostic helper shared library (libpage_queue.so).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODULE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT="${1:-${MODULE_ROOT}/libpage_queue.so}"

g++ -O2 -std=c++17 -fPIC -shared "${SCRIPT_DIR}/page_queue.cc" -o "${OUT}"
echo "Built ${OUT}"
