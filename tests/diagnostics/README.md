# Paired bandwidth timing scopes

Run from KVAF on ak-batchget-test, using its matching build-npu. Existing
benchmark and kernel files are not modified. The runner instruments a copy of
the benchmark source in memory and refuses unknown source layouts.

```bash
KVAF_CPU_SERVICE_ADDR=127.0.0.1:29876 DEVICE_ID=0 \
python3 tests/diagnostics/bandwidth_scopes.py \
  --build build-npu --output bandwidth-5000.json --clock-mhz 1000 \
  --backend aiv --execution eager --get-timing async-drain \
  --token-bytes 656 --request-length 32768 --miss-count 5000 \
  --aiv-cores 2 --jettys-per-core 1 --warmup 3 --iterations 30
```

Repeat with miss-count 2048 and 8192, using different output names. Keep the
same machine, runtime build and network configuration for V9. Clock MHz is an
explicit assumption, not autodetection; retain raw ticks and confirm frequency.

Each JSON sample pairs host elapsed, external NPU event elapsed, kernel wall
elapsed, and first-doorbell-to-last-completion elapsed with payload bytes.
Host/event instrumentation itself has overhead. Kernel wall uses cross-core
min/max timestamps, so it requires a common clock. Transfer overlaps posting:
do not add those durations. Original correctness preflight remains active.
The independent upstream script remains the uninstrumented control.

Instrumentation follows the current eager sampling loop, including its
`async-drain` / `sync-call` completion branches. It exports paired samples after
the loop, independently of the optional submit-only output. The Event end is
waited outside the measured Host interval before reading elapsed time; input
generation, output validation, and profile snapshots remain in their existing
locations. Use `--get-timing sync-call` to diagnose the synchronous call path.
This diagnostic pairs eager samples; use the main benchmark for Graph timing.

Validation: python3 -m unittest discover -s tests/diagnostics -p 'test_*.py'.
Actual device execution must be validated on an NPU.

## CPU DDR → NPU HBM 的 payload WRITE 带宽

用带 URMA 的 `./build.sh cpu` 构建 `build-cpu/runtime/kvaf_hbm_write_probe_sender`，
用默认 `./build.sh npu` 构建 `build-npu/runtime/kvaf_hbm_write_probe_target`。
两端使用同一版本。测试进程自己建链，可与常规 CPU 服务使用不同端口。

在 N 端启动一次接收。将变量 `NPU_EID` 设为要测的 16 字节路由 EID 的十六进制值。

```bash
./build-npu/runtime/kvaf_hbm_write_probe_target \
  --device-id 0 --npu-eid "$NPU_EID" --listen 127.0.0.1:29950
```

在 K 端固定 `CPU_UB_DEVICE` 和 `CPU_EID_INDEX`。同机测用上面的回环地址，
跨主机时将 `--listen` 和 `--peer` 改为可达的 N 端地址。每次运行 sender 前启动一次 target。

```bash
mkdir -p results

# 连续 DDR → 连续 HBM，每条 payload WR 使用一个源 SGE
./build-cpu/runtime/kvaf_hbm_write_probe_sender \
  --peer 127.0.0.1:29950 --ub-device "$CPU_UB_DEVICE" --eid-index "$CPU_EID_INDEX" \
  --source-layout contiguous --rows 8192 --token-bytes 656 --jettys 4 \
  --warmup 5 --iterations 100 --csv results/write-contiguous.csv

# 重新启动 target 后测离散 DDR → 连续 HBM
./build-cpu/runtime/kvaf_hbm_write_probe_sender \
  --peer 127.0.0.1:29950 --ub-device "$CPU_UB_DEVICE" --eid-index "$CPU_EID_INDEX" \
  --source-layout sgl --sgl 16 --source-stride 4096 --source-slots 262144 \
  --rows 8192 --token-bytes 656 --jettys 4 \
  --warmup 5 --iterations 100 --csv results/write-sgl.csv
```

`sgl` 模式用固定种子选取不同 DDR 槽位，按请求行顺序写入连续 HBM。
每轮复用同一批源地址。省略 `--sgl` 使用设备上限，最多 16 个源 SGE。
`--source-slots` 和 `--source-stride` 决定离散源的覆盖范围，默认槽位数等于行数。
`--memory-page-mode` 默认 `thp`，可改为 `default` 或已配置的 HugeTLB 页型。
`--write-bytes` 可为两种布局设置相同的单 WR 字节上限。实际 SGE、WR 和提交数见
`CPU_HBM_WRITE_PLAN`。本测试支持 1–4 条 payload Jetty，单样本最多 65,536 行。

`CPU_HBM_WRITE_CONFIG` 输出实际使用的 CPU UB device、EID index、CPU EID 和 NPU EID。
比较不同 EID 组合时固定 sender 的 CPU 亲和性、内存 NUMA 策略和页配置。
`CPU_HBM_WRITE_RESULT` 的 GB/s 用有效 payload 字节除以 K 端从首条 WRITE 提交到
所有 Jetty 的最后 payload CQE 被回收的时间。该窗口包含提交、传输和 CQ 回收，
跳过建链、WR 构建、地址更新、CPU Gather、Ready/Done 消息、AIV Scatter 和结果校验。
测试在最后回读 HBM payload 和尾部 guard，校验通过后才输出带宽和可选的逐样本 CSV。

## Get recovery fault injection (Host only)

CPU/NPU Pull integration checks are available through
`tests/diagnostics/run_pull_host_checks.sh /tmp/kvaf-pull-checks`. They build the
portable Core and exercise real control protocols, metadata transactions, Region
leases, raw Host/kernel models and Python helpers. CMake and a C++17 compiler are
required; TCP cases need local loopback access. Set `PYBIND11_INCLUDE` for binding
metadata checks and `KVAF_TEST_URMA_INCLUDE_DIR` for the UMDK 24.12 fake provider
check. Missing optional dependencies are reported as skipped. These tests do not
replace two-card Ascend/URMA correctness and performance runs.

`get_recovery.cc` uses the real Dispatcher, RuntimeCore and MetaManager with a
fault-injecting operator. Run from the repository root without CANN or URMA:

```bash
c++ -std=c++17 -pthread \
  -Icommon/include -Iaccess_operator/include -Iruntime/include -Imeta_manager/include \
  tests/diagnostics/get_recovery.cc \
  runtime/execution/execution_config.cc \
  runtime/execution/execution_dispatcher.cc \
  runtime/execution/execution_resource_manager.cc \
  runtime/src/runtime.cc runtime/src/connector_runtime.cc \
  meta_manager/src/in_memory_meta_manager.cc \
  -o /tmp/kvaf-get-recovery
/tmp/kvaf-get-recovery
```

It checks persistent synchronous/asynchronous device failures, close and rebuild
retries, table pin retention/release, failed output unbinding, unrelated pending
requests and live-graph recovery guards. Add `-fsanitize=address,undefined -g`
with a supporting compiler for sanitizer checks. This standalone regression does
not test real DMA completion or restore the removed full C++ test suite.

## URMA DDR page modes (Host only)

The regression wraps Linux mapping calls to check HugeTLB flags, rounded
mapping lengths, release retries, and allocation failures without huge pages
or an NPU. It also checks the ordinary and THP allocation paths.

```bash
c++ -std=c++17 -Icommon/include -Iaccess_operator/include -Imeta_manager/include -Iruntime/include -Iruntime \
  tests/diagnostics/cpu_ddr_page_modes.cc runtime/memory/cpu_ddr_allocation.cc \
  -Wl,--wrap=mmap,--wrap=munmap,--wrap=madvise -o /tmp/kvaf-cpu-ddr-page-modes
/tmp/kvaf-cpu-ddr-page-modes
```
