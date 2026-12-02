#!/usr/bin/env bash
# Benchmark sustained AICPU READ from the K node's prefilled DDR staging.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -lt 1 ]]; then
  echo "Usage: bash $0 build-npu [--devices 6 7] [--peer K_IP:21110] [--gather-sgl-size 1 --token-bytes 65536] [options...]" >&2
  exit 2
fi
if [[ "$1" == --help || "$1" == -h ]]; then
  exec bash "$root/run_remote_cpu_batch_get_multicard_perf.sh" build-npu --backend gather_read --help
fi
build_dir="$1"
shift
exec bash "$root/run_remote_cpu_batch_get_multicard_perf.sh" "$build_dir" \
  --backend gather_read --aicpu-read-only --devices "${DEVICE_ID:-0}" \
  --table-capacity 1 --source-access-pattern contiguous "$@"
