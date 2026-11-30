# AIV Gather 与 Scatter 性能验证

本页的入口用于 URMA AIV Gather Read 及两种 Scatter。
数据通路与调度参数见 [AIV Gather 与 Scatter 实现与配置](aiv_gather_scatter.md)，
配套构建、部署与通用回归见[执行框架验证](cache_transport_execution_validation.md)。

## 环境与正确性

先在 K 端构建并启动 CPU 服务。以下参数是在随机源、656 B × 8192 miss 的 Gather 负载上用于对照的起点。
纯 SGL Push 可省略 Gather 线程参数。

```bash
./build.sh cpu
KVAF_CPU_GATHER_INTERLEAVE=1 ./build-cpu/runtime/kvaf_cpu_service \
  --listen 0.0.0.0 --port 28890 --gather-threads 32 --gather-mode adaptive \
  --gather-affinity on --memory-page-mode thp
```

在 N 端加载 CANN 环境，构建并设置连接参数。替换 CPU 地址与设备号。

```bash
./build.sh npu
export PYTHONPATH="$PWD/build-npu/python"
export KVAF_RUN_NPU_TESTS=1
export KVAF_CPU_SERVICE_ADDR=CPU_IP:28890
export DEVICE_ID=0
export KVAF_BATCH_PUT_KERNEL="$PWD/build-npu/bin/kvaf_execute_batch_put_kernels.o"
```

```bash
KVAF_BATCH_GET_KERNEL="$PWD/build-npu/bin/kvaf_gather_batch_get_kernels.o" \
  python tests/python/test_aiv_gather_batch_get.py

export KVAF_BATCH_GET_KERNEL="$PWD/build-npu/bin/kvaf_scatter_batch_get_kernels.o"
for gather in 0 1; do
  KVAF_SCATTER_CPU_GATHER="$gather" python tests/python/test_aiv_scatter_batch_get.py
done
```

功能入口验证零请求、部分前缀、重复源、离散输出、保护行、缓冲区复用和切换 stream。
Scatter 还会在同一 Runtime 内替换源 payload 和地址表。分窗、图租约和异常恢复的完整验收范围见
[执行框架验证中的 AIV 用例](cache_transport_execution_validation.md#aiv-gather-与-scatter-的验收范围)。

## Scatter 性能

下面的配置使用 4 个 AIV 核、4 条共享 payload Jetty 和每图 8 次 BatchGet。
将 `KVAF_SCATTER_CPU_GATHER` 设为 0 可测同一形状的 SGL Push Scatter。

```bash
KVAF_SCATTER_CPU_GATHER=1 bash tests/run_remote_cpu_scatter_miss_count_perf.sh "$PWD/build-npu" \
  --single --token-bytes 656 --request-length 32768 --miss-count 8192 --aiv-cores 4 \
  --table-capacity 16384 --tokens-per-block 128 \
  --acl-graph --graph-calls 8 --completion-scope stream \
  --pipeline 1 --jetty-cursors 1 --overlap-head-cq 1 \
  --kernel-profile --host-profile \
  --json results/scatter-t656.json --csv results/scatter-t656.csv
```

省略图参数测单次 eager。用 `--no-kernel-profile --no-host-profile` 做无插桩对照。
加 `--dry-run` 查看参数，加 `--multi-graph-check` 在计时前验证同一实例的图和 eager 交替执行。
测试分窗时，建议先固定 `--request-length 131073`，分别测
`--miss-count` 65535、65536、65537 和 131073。图模式先用 `--graph-calls 1` 隔离分窗与重复回放，
然后用 8 覆盖多节点。

| 字段 | 口径 |
| --- | --- |
| `end_to_end_us` | 提交至同步完成。图模式下为整图总耗时除以节点数，带宽为整图有效字节数除以整图总耗时。 |
| `cpu_comm_us` / `cpu_write_us` | 首条 payload WRITE 提交到末次 payload/Ready CQE。该区间含提交和波间空档。WriteBatch 还包含此区间前的计划准备或首批供数，流水中的后续 Gather 可与提交、传输重叠。 |
| `aiv_notify_to_done_us` / `aiv_scatter_tail_us` | AIV 从 notify 到观察 Done，以及观察到 Done 至最后一核完成。Scatter 可在 Done 前根据 Ready 执行。 |
| `aiv_wall_us` / `call_outside_aiv_us` | 从最早 AIV 核开始到最后一核完成，以及端到端减去该墙钟的剩余部分。仅在单调用单窗时使用这组完整拆解。 |

多节点图只导出末节点的阶段数据，跨窗使用 `last_window_*`，相应阶段带宽使用末窗有效字节数。
图准备、输入刷新和状态检查在样本计时之外。正文中的端到端比较使用相同完成范围和数据布局。

## Gather Read 性能

以下起点使用 2 核、SGL=5、随机目标和小首块。性能脚本默认 SGL=5，
token 大小、源表规模、输出目录和诊断样本数在脚本顶部配置。

```bash
export KVAF_BATCH_GET_KERNEL="$PWD/build-npu/bin/kvaf_gather_batch_get_kernels.o"
export KVAF_NPU_CORE_COUNT=2
export KVAF_GATHER_OUTPUT_LAYOUT=random
export KVAF_AIV_GATHER_COALESCE_SGES=0
export KVAF_AIV_GATHER_CHUNK_BYTES=131072
export KVAF_AIV_GATHER_FIRST_CHUNK_DIVISOR=32
export KVAF_AIV_GATHER_COOPERATIVE_CHUNKS=4
export KVAF_AIV_GATHER_PREPARE_AHEAD=1
python tests/python/test_aiv_gather_batch_get_perf.py --request-count 8192 --acl-graph
```

Gather 脚本的性能图每次重放一个节点并等待设备完成。加 `--multi-graph-check` 可在计时前覆盖多图、多节点和 eager。
省略 `--acl-graph` 可测 eager，脚本另外采集同步的 Host 和逐核诊断样本。
开启 SGE 合并时，将 `KVAF_GATHER_OUTPUT_LAYOUT` 设为 `segmented` 或 `contiguous`。
分窗使用相同的 65,535／65,536／65,537 条与多窗尾块对照。

`summary.csv` 和 `e2e.csv` 记录端到端延迟和 GiB/s；
`profile_host.csv` 和 `profile_core.csv` 分别记录同步诊断样本的 Host 和逐核信息。
逐核报告覆盖该 lane 的末窗。`notify → ACK` 是 AIV 观察到的区间，READ 或 WQE 准备可与它重叠。
不要将重叠阶段或各核耗时相加。AIV 按 `GetSystemCycle` 频率换算，脚本默认 Ascend 950DT 的
1000 MHz。换设备时确认计数器频率。Host 和 K 端以各自的时钟记录耗时。
对比两种 Scatter 的 GB/s 与 Gather 的 GiB/s 时先统一单位。

### K 端 Gather 诊断

设置 `KVAF_GATHER_PROFILE=1` 后启动 K 端服务，运行同轮样本并正常关闭客户端。
K 端在会话结束时导出缓冲日志，可按 session、lane 和 sequence 对照逐核数据。
`prepare_ns`、`copy_ns` 和 `join_wait_ns` 用于识别派工、拷贝或慢线程等待。
需要汇总时使用现有解析工具，正式吞吐对照关闭诊断计时。

```bash
python tests/python/analyze_gather_cpu_profile.py 'cpu-logs/*.log' -o cpu_summary.csv \
  --fields total copy prepare join_wait --first-sequence 123 --last-sequence 132
```
