#!/usr/bin/env bash
# Sweep remote CPU BatchPut and summarize synchronous and Host dispatch latency.
set -euo pipefail

usage() {
  cat <<EOF
Usage: bash $0 /path/to/build-npu [options] [batch-put-perf-options...]

  --transport urma|ubmem   Default: urma
  --executor aiv|aicpu    Default: aiv; aicpu requires urma
  --no-host-trace         Measure synchronous latency without Host tracing
  -h, --help              Show this help

Sweep overrides (space-separated):
  KVAF_BATCH_PUT_SWEEP_TOKEN_BYTES       128 256 512 656 1024 2048 4096
  KVAF_BATCH_PUT_SWEEP_PUT_COUNTS        32 64 128 256 512 1024 2048 4096 8192
  KVAF_BATCH_PUT_SWEEP_AIV_CORES         1 2 4 8 16 32 (1 2 4 8 for AICPU workers)
  KVAF_BATCH_PUT_SWEEP_JETTYS_PER_CORE   1 2 (URMA AIV only)

Put count is the number of blocks per call. Each block contains
KVAF_NPU_TOKENS_PER_BLOCK tokens. The CPU service must be running.
Service address, device, sampling, binding and timeout use the single-run
benchmark environment. KVAF_BATCH_PUT_SWEEP_LOG_DIR selects the parent of
a fresh run directory. KVAF_BATCH_PUT_SWEEP_CSV overrides the summary path.
Host submit and completion columns are in microseconds.
EOF
}

die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 2
}

integer_between() {
  local value="$1" minimum="$2" maximum="$3"
  [[ "$value" =~ ^(0|[1-9][0-9]*)$ && ${#value} -le 10 ]] &&
    ((value >= minimum && value <= maximum))
}

read_sweep() {
  local -n target="$1"
  local name="$2" default="$3" minimum="$4" maximum="$5" value
  local raw="${!name:-$default}"
  local -a values=()
  local -A seen=()
  read -r -a values <<< "${raw//$'\n'/ }"
  [[ -n "${values[*]-}" ]] || die "$name must contain at least one integer"
  target=()
  for value in "${values[@]}"; do
    integer_between "$value" "$minimum" "$maximum" ||
      die "$name must contain integers in [$minimum, $maximum], got $value"
    if [[ ! ${seen[$value]+set} ]]; then
      target+=("$value")
      seen[$value]=1
    fi
  done
}

read_perf_result() {
  local log="$1" rows="$2" cores="$3" block_bytes="$4"
  LC_ALL=C awk -v transport="$transport" -v executor="$executor" -v rows="$rows" \
    -v cores="$cores" -v block_bytes="$block_bytes" -v samples="$iterations" '
    $1 == "PERF_RESULT" {
      for (key in fields) delete fields[key]
      for (i = 2; i <= NF; ++i) {
        n = split($i, pair, "=")
        if (n == 2) fields[pair[1]] = pair[2]
      }
      if (fields["operation"] != "batch_put" ||
          fields["metric"] != "runtime_batch_put_sync_call_to_return") next
      ++matches
      if (fields["transport"] != transport || fields["executor"] != executor ||
          fields["rows"] != rows || fields["npu_cores"] != cores ||
          fields["block_bytes"] != block_bytes || fields["samples"] != samples ||
          fields["warmup_excluded"] !~ /^[0-9]+$/ || fields["input_binding"] == "") next

      count = split("mean_ms p50_ms p90_ms p99_ms useful_GBps p50_GBps payload_bytes_per_call", keys)
      line = ""
      for (i = 1; i <= count; ++i) {
        value = fields[keys[i]]
        if (value !~ /^[0-9]+([.][0-9]+)?$/) next
        line = line value " "
      }
      result = line fields["input_binding"] " " fields["warmup_excluded"]
    }
    END {
      if (matches != 1 || result == "") {
        print "Expected one complete synchronous BatchPut PERF_RESULT for the requested shape" > "/dev/stderr"
        exit 1
      }
      print result
    }' "$log"
}

read_host_timing() {
  local trace="$1" column="$2" warmup="$3"
  LC_ALL=C awk -F, -v stage="$column" -v transport="$transport" -v executor="$executor" \
    -v warmup="$warmup" -v samples="$iterations" '
    NR == 1 {
      for (i = 1; i <= NF; ++i) columns[$i] = i
      header_ok = columns[stage] && columns["event"] && columns["result"] &&
                  columns["transport"] && columns["executor"]
      next
    }
    header_ok && $(columns["event"]) == "batch_put" && $(columns["result"]) == "0" &&
        $(columns["transport"]) == transport && $(columns["executor"]) == executor {
      # The benchmark runs one metadata validation Put, then warmup, then measurement.
      if (++rows > warmup + 1) {
        value = $(columns[stage])
        if (value ~ /^[0-9]+$/) print value
        else bad_value = 1
      }
    }
    END {
      expected = 1 + warmup + samples
      if (!header_ok || bad_value || rows != expected) {
        printf "Invalid Put trace for %s: expected %.0f successful samples including validation and warmup, got %.0f\n",
               stage, expected, rows > "/dev/stderr"
        exit 1
      }
    }' "$trace" | LC_ALL=C sort -n | LC_ALL=C awk -v samples="$iterations" '
    { value[NR] = $1 / 1000; sum += value[NR] }
    function quantile(fraction, index_at, lower, upper) {
      index_at = 1 + fraction * (NR - 1)
      lower = int(index_at)
      upper = lower < NR ? lower + 1 : lower
      return value[lower] + (value[upper] - value[lower]) * (index_at - lower)
    }
    END {
      if (NR != samples) exit 1
      printf "%.6f %.6f %.6f %.6f\n", sum / NR, quantile(0.5), quantile(0.9), quantile(0.99)
    }'
}

append_csv_row() {
  local field separator=""
  for field in "$@"; do
    printf '%s"%s"' "$separator" "${field//\"/\"\"}"
    separator=,
  done
  printf '\n'
}

shape_failed() {
  local status="$1" reason="$2"
  printf 'BATCH_PUT_SWEEP_FAILED %s status=%s rows_written=%s log=%s csv=%s error=%s\n' \
    "$label" "$status" "$completed" "$log_file" "$csv_path" "$reason" >&2
  exit "$status"
}

if (($# == 0)); then
  usage >&2
  exit 2
fi
for argument in "$@"; do
  case "$argument" in
    -h|--help) usage; exit 0 ;;
  esac
done

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
build_dir="$1"
shift
[[ -d "$build_dir/python/kvaf" ]] || die "expected Python binding under $build_dir/python/kvaf"
build_dir="$(cd "$build_dir" && pwd)"
transport=urma
executor=aiv
host_trace=1
extra=()
while (($#)); do
  case "$1" in
    --transport|--executor)
      (($# >= 2)) || die "$1 requires a value"
      if [[ "$1" == --transport ]]; then transport="$2"; else executor="$2"; fi
      shift
      ;;
    --transport=*) transport="${1#*=}" ;;
    --executor=*) executor="${1#*=}" ;;
    --no-host-trace) host_trace=0 ;;
    *) extra+=("$1") ;;
  esac
  shift
done

case "$transport/$executor" in
  urma/aiv|ubmem/aiv) default_cores="1 2 4 8 16 32"; max_cores=48 ;;
  urma/aicpu) default_cores="1 2 4 8"; max_cores=8 ;;
  *) die "unsupported BatchPut transport/executor $transport/$executor" ;;
esac

read_sweep token_sizes KVAF_BATCH_PUT_SWEEP_TOKEN_BYTES "128 256 512 656 1024 2048 4096" 1 2147483647
read_sweep put_counts KVAF_BATCH_PUT_SWEEP_PUT_COUNTS "32 64 128 256 512 1024 2048 4096 8192" 1 65536
read_sweep core_counts KVAF_BATCH_PUT_SWEEP_AIV_CORES "$default_cores" 1 "$max_cores"
if [[ "$transport/$executor" == urma/aiv ]]; then
  read_sweep jetty_counts KVAF_BATCH_PUT_SWEEP_JETTYS_PER_CORE "1 2" 1 2
else
  jetty_counts=(na)
  if [[ -n ${KVAF_BATCH_PUT_SWEEP_JETTYS_PER_CORE:-} ]]; then
    printf 'Ignoring KVAF_BATCH_PUT_SWEEP_JETTYS_PER_CORE for %s/%s\n' "$transport" "$executor" >&2
  fi
fi

tokens_per_block="${KVAF_NPU_TOKENS_PER_BLOCK-128}"
iterations="${KVAF_NPU_ITERATIONS-500}"
integer_between "$tokens_per_block" 1 4294967295 || die "KVAF_NPU_TOKENS_PER_BLOCK must be a positive uint32"
[[ "$iterations" =~ ^[1-9][0-9]*$ ]] || die "KVAF_NPU_ITERATIONS must be a positive integer"
for token_bytes in "${token_sizes[@]}"; do
  ((token_bytes <= 4294967295 / tokens_per_block)) ||
    die "token_bytes * KVAF_NPU_TOKENS_PER_BLOCK must fit a positive uint32"
  if [[ ${KVAF_NPU_BLOCK_BYTES+x} && "${KVAF_NPU_BLOCK_BYTES-}" != "$((token_bytes * tokens_per_block))" ]]; then
    die "KVAF_NPU_BLOCK_BYTES must match token_bytes * KVAF_NPU_TOKENS_PER_BLOCK for every shape"
  fi
done

valid_pairs=0
for put_count in "${put_counts[@]}"; do
  for cores in "${core_counts[@]}"; do
    if ((cores <= put_count)); then
      valid_pairs=$((valid_pairs + 1))
    fi
  done
done
((valid_pairs > 0)) || die "no valid shapes: core/worker count must be at most put_count"
shapes_per_pair=$((${#token_sizes[@]} * ${#jetty_counts[@]}))
combinations=$((valid_pairs * shapes_per_pair))
skipped=$(((${#put_counts[@]} * ${#core_counts[@]} - valid_pairs) * shapes_per_pair))

log_root="${KVAF_BATCH_PUT_SWEEP_LOG_DIR:-${TMPDIR:-/tmp}}"
mkdir -p -- "$log_root"
log_root="$(cd "$log_root" && pwd)"
log_dir="$(mktemp -d -- "$log_root/kvaf_batch_put_sweep.XXXXXX")"
csv_path="${KVAF_BATCH_PUT_SWEEP_CSV:-$log_dir/batch_put_sweep_summary.csv}"
mkdir -p -- "$(dirname -- "$csv_path")"
csv_header=(
  token_bytes put_count npu_cores jettys_per_core transport executor
  active_jettys_per_core_min active_jettys_per_core_max tokens_per_block samples input_binding
  mean_ms p50_ms p90_ms p99_ms useful_GBps p50_GBps payload_bytes
  host_submit_mean_us host_submit_p50_us host_submit_p90_us host_submit_p99_us
  host_completion_mean_us host_completion_p50_us host_completion_p90_us host_completion_p99_us
  log_path trace_path
)
(IFS=,; printf '%s\n' "${csv_header[*]}") > "$csv_path"

printf 'BATCH_PUT_SWEEP_LOG_DIR path=%s\n' "$log_dir"
printf 'BATCH_PUT_SWEEP_PLAN transport=%s executor=%s combinations=%s skipped_cores_exceed_put_count=%s host_trace=%s csv=%s\n' \
  "$transport" "$executor" "$combinations" "$skipped" "$host_trace" "$csv_path"
completed=0
for token_bytes in "${token_sizes[@]}"; do
  block_bytes=$((token_bytes * tokens_per_block))
  for put_count in "${put_counts[@]}"; do
    for cores in "${core_counts[@]}"; do
      if ((cores > put_count)); then continue; fi
      for jettys in "${jetty_counts[@]}"; do
        label="token_bytes=$token_bytes put_count=$put_count npu_cores=$cores jettys_per_core=$jettys"
        stem="token_bytes_${token_bytes}_put_count_${put_count}_npu_cores_${cores}_jettys_per_core_${jettys}"
        log_file="$log_dir/$stem.log"
        trace_file=""
        if ((host_trace)); then trace_file="$log_dir/$stem.trace.csv"; fi

        jettys_env=1
        active_jettys_min=""
        active_jettys_max=""
        if [[ "$jettys" != na ]]; then
          jettys_env="$jettys"
          min_posts=$(((put_count / cores + 31) / 32))
          max_posts=$((((put_count + cores - 1) / cores + 31) / 32))
          active_jettys_min=$((min_posts < jettys ? min_posts : jettys))
          active_jettys_max=$((max_posts < jettys ? max_posts : jettys))
        fi

        printf 'BATCH_PUT_CONFIG_SWEEP_BEGIN %s\n' "$label"
        status=0
        KVAF_NPU_TOKEN_BYTES="$token_bytes" KVAF_NPU_REQUESTS="$put_count" \
          KVAF_NPU_CORE_COUNT="$cores" KVAF_NPU_JETTYS_PER_CORE="$jettys_env" \
          KVAF_NPU_TOKENS_PER_BLOCK="$tokens_per_block" KVAF_NPU_ITERATIONS="$iterations" \
          KVAF_PUT_DISPATCH_TRACE="$trace_file" PYTHONUNBUFFERED=1 \
          bash "$script_dir/run_remote_cpu_batch_put_perf.sh" "$build_dir" \
            --transport "$transport" --executor "$executor" "${extra[@]}" \
          2>&1 | tee -- "$log_file" || status=$?
        ((status == 0)) || shape_failed "$status" "benchmark failed"

        perf_result="$(read_perf_result "$log_file" "$put_count" "$cores" "$block_bytes")" ||
          shape_failed 1 "invalid benchmark output"
        read -r mean_ms p50_ms p90_ms p99_ms useful_gbps p50_gbps payload_bytes input_binding warmup <<< "$perf_result"

        host_values=("" "" "" "" "" "" "" "")
        if ((host_trace)); then
          submit="$(read_host_timing "$trace_file" provider_submit_ns "$warmup")" ||
            shape_failed 1 "invalid Host submit trace"
          completion="$(read_host_timing "$trace_file" provider_completion_ns "$warmup")" ||
            shape_failed 1 "invalid Host completion trace"
          read -r -a host_values <<< "$submit $completion"
        fi

        append_csv_row "$token_bytes" "$put_count" "$cores" "$jettys" "$transport" "$executor" \
          "$active_jettys_min" "$active_jettys_max" "$tokens_per_block" "$iterations" "$input_binding" \
          "$mean_ms" "$p50_ms" "$p90_ms" "$p99_ms" "$useful_gbps" "$p50_gbps" "$payload_bytes" \
          "${host_values[@]}" "$log_file" "$trace_file" >> "$csv_path"
        completed=$((completed + 1))
        result=("$label" "mean_ms=$mean_ms" "p50_ms=$p50_ms" "p90_ms=$p90_ms" "p99_ms=$p99_ms"
                "useful_GBps=$useful_gbps" "p50_GBps=$p50_gbps" "payload_bytes=$payload_bytes")
        if ((host_trace)); then
          result+=("host_submit_p50_us=${host_values[1]}" "host_completion_p50_us=${host_values[5]}")
        fi
        printf 'BATCH_PUT_SWEEP_RESULT %s\n' "${result[*]}"
      done
    done
  done
done
printf 'BATCH_PUT_SWEEP_SUMMARY combinations=%s units=ms host_units=us aggregation=sync_call_to_return\n' "$completed"
printf 'BATCH_PUT_SWEEP_CSV_WRITTEN path=%s rows=%s\n' "$csv_path" "$completed"
