#!/usr/bin/env bash
# Prebuilt one-to-six SGL READs using Gather's wave-tail completion policy.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -lt 1 ]]; then
  echo "Usage: bash $0 build-npu --peer K_IP:21110 --devices 6 7 [options...]" >&2
  exit 2
fi
if [[ "$1" == --help || "$1" == -h ]]; then
  exec bash "$root/run_remote_cpu_batch_get_multicard_perf.sh" --help --backend gather_read
fi
build_dir="$1"
shift
exec bash "$root/run_remote_cpu_aicpu_read_perf.sh" "$build_dir" \
  --requests 8192 --table-capacity 16384 --token-bytes 656 --gather-sgl-size 6 \
  --source-access-pattern random --output-access-pattern contiguous \
  --aicpu-workers 6 --jettys-per-worker 1 --aicpu-read-repeats 256 \
  --graph-calls 1 --seconds 5 "$@"
