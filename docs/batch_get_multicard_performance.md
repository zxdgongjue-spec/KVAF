# 四种 Get 的多卡带宽测试

多卡入口支持 `aiv`、`ubmem`、`gather_read`、`cpu_push_scatter`。
CPU service 须先启动，各卡使用相同构建与已安装的 AICPU 包。
例如在 CPU 端运行：

```bash
./build-cpu/runtime/kvaf_cpu_service \
  --listen 0.0.0.0 --port 21111 \
  --gather-threads 8 --gather-mode active
```

在 NPU 仓库根目录测 device 1、2 的 Gather：

```bash
KVAF_CPU_SERVICE_ADDR=127.0.0.1:21111 \
bash tests/run_remote_cpu_batch_get_multicard_perf.sh build-npu \
  --backend gather_read --devices 1 2 --aicpu-workers 5 \
  --request-length 32768 --miss-count 4096 --table-capacity 4096 \
  --token-bytes 656 --tokens-per-block 128 \
  --source-access-pattern random --output-access-pattern contiguous \
  --no-sort-input-indices --seed 20260903 \
  --warmup 10 --seconds 10
```

设备号由 `--devices` 指定；每卡启动一个进程。脚本先逐卡测独立带宽，再同时启动各卡
测并发带宽。所有阶段使用已有 CPU service，脚本不会启动或重启服务。
每卡单独初始化 DDR 数据区；测试的是这些访问对共享 CPU、内存与通信资源的竞争。

每卡捕获一张 ACL 图，默认图内串行执行 256 个 Get。各 Get 使用独立的请求方案，
共用输出缓冲区。只有需要改变图大小时才传 `--graph-calls N`。
预热和测量都每轮回放一次、同步一次。测量前后按最后一个 Get 的请求检查对应输出行。
有效字节数为 `已完成的回放次数 × graph_calls × miss_count × token_bytes`，
带宽按实际测量时间计算。

## 四种后端使用相同负载

| backend | 并行度参数 | 通信参数 |
|---|---|---|
| `aiv` | 本机 3 核，远端 A+K 4 核 | 每核 1 个 Jetty，每卡在途 READ 上限默认本机 1280、远端 2432 |
| `ubmem` | `--aiv-cores 16` | 不使用 Jetty / READ 在途预算 |
| `gather_read` | `--aicpu-workers 5` | 使用算法自身的通信布局 |
| `cpu_push_scatter` | `--aicpu-workers 5` | 使用算法自身的通信布局 |

依次测试全部后端：

```bash
bash <<'BASH'
set -euo pipefail
report_root="reports/multicard-$(date +%Y%m%d-%H%M%S)"
for backend in aiv ubmem gather_read cpu_push_scatter; do
  case "$backend" in
    aiv) resources=() ;;
    ubmem) resources=(--aiv-cores 16) ;;
    *) resources=(--aicpu-workers 5) ;;
  esac
  KVAF_CPU_SERVICE_ADDR=127.0.0.1:21111 \
  bash tests/run_remote_cpu_batch_get_multicard_perf.sh build-npu \
    --backend "$backend" --devices 1 2 "${resources[@]}" \
    --request-length 32768 --miss-count 4096 --table-capacity 4096 \
    --token-bytes 656 --tokens-per-block 128 \
    --source-access-pattern random --output-access-pattern contiguous \
    --no-sort-input-indices --seed 20260903 \
    --warmup 10 --seconds 10 \
    --output "$report_root/$backend"
done
BASH
```

多卡入口的 `--aiv-cores 1 2 4` 或 `--aicpu-workers 1 2 4 5` 可以扫描并行度。
旧 `--requests N` 继续表示请求容量，省略 `--miss-count` 时全部请求有效。
现在也可分别配置容量与有效请求数、源/输出访问模式、输入排序、EID 和源数据填充批次，
含义与单卡入口一致。

## 单卡与多卡复用数据路径，保留各自计时方式

| 入口 | 测量方式 | profiling |
|---|---|---|
| `run_remote_cpu_batch_get_perf.sh` | eager/graph 逐次采样，输出延迟分位数和带宽 | 默认采集算子时间；`--kernel-profile` 增加分段明细 |
| `run_remote_cpu_batch_get_multicard_perf.sh` | 持续回放一张 ACL 图，每次回放同步一次，按时间窗口计算独立/并发吞吐 | 默认关闭；`--kernel-profile` 启用设备记录，在窗口结束后回读末次回放的末节点 |

多卡控制器调用单卡入口的持续回放 worker；两者复用负载准备、建表和数据校验。
公共参数/校验在 `tests/python/utils/get_options.py`，图输入更新、捕获与租约释放在
`tests/python/utils/get_graph.py`。多卡协调 worker 位于 `utils/multicard.py`，
控制器只负责设备进程、起跑屏障、测量窗口、扫描和报告。

单卡入口支持动态输入校验；多卡入口固定各节点的请求，校验在测量窗口外。
单卡和多卡均默认使用 ACL Graph。单卡的其他后端可通过 `--graph-api torch` 切换图接口，AICPU Scatter 固定使用 ACL Graph。
持续吞吐包含回放、等待及循环控制成本，与单卡 `scope=kernel` 的带宽口径不同。

## 多卡设备打点

`--kernel-profile` 可用于 `aiv`、`ubmem`、`gather_read`、`cpu_push_scatter` 和
`aiv_scatter`。`aiv_gather` 的设备打点目前只支持单卡 eager sync-call，多卡图模式会明确报错。
AIV 用 `--kernel-profile-clock-mhz` 指定计时频率，默认 1000 MHz；AICPU 使用纳秒时间戳，
不使用此参数。开启后设备计时本身的开销计入带宽，须与不带开关的基线分开比较。

分析 AICPU Gather 要选择 `--backend gather_read`；`--backend aiv` 是 AIV Direct，
不会执行 CPU Gather，也就不会产生 CPU Gather 指标。下面以卡 6、7 为例，CPU 地址需替换：

```bash
bash tests/run_remote_cpu_batch_get_multicard_perf.sh "$PWD/build-npu" \
  --backend gather_read --devices 6 7 --peer CPU_IP:21110 \
  --requests 8192 --token-bytes 656 --table-capacity 8192 --tokens-per-block 128 \
  --graph-calls 8 --seconds 2 --kernel-profile \
  --output reports/gather-profile-6-7
```

可继续使用 `--graph-calls 256`；短诊断用较小图便于减少预热、图准备和 CPU profile 样本消耗。
独立和并发阶段均保存以下文件，例如 `concurrent/device_6.profile.json`：

- `device_N.profile.json`：最终一轮图回放、末个 Get 节点的完整设备快照，Gather 附关键 worker 分解和线程时间线。
- `device_N.profile.csv`：分段时间与每个 worker/core 的指标。
- `device_N.log`：原有详细计时文本，新增 `MULTICARD_PROFILE_CONTRACT` 标记范围。

快照读取发生在吞吐测量结束后、图租约释放前，不在回放循环中追加 Host 回读。
它代表一个 Get 节点，不是整张图的 256 次 Get 合计，也不是测量窗口的平均或 p99。
`config.json`、设备原始结果和汇总报告均记录是否开启 profiling，避免混用两种带宽结果。

CPU 服务的 `KVAF_GATHER_PROFILE=1` 独立开启，仍按 lane 保存前 512 个请求并在会话释放时
输出；它是早期样本，不能与 NPU 末节点快照按序号逐请求配对。需要逐次采样时使用
[单卡 Gather 定界入口](aicpu_gather_read.md#跨机-ak--多-fe-性能定界)。

## 查看帮助和结果

```bash
bash tests/run_remote_cpu_batch_get_multicard_perf.sh build-npu --backend gather_read --help
bash tests/run_remote_cpu_batch_get_perf.sh build-npu --backend gather_read --help
```

选定 backend 后，帮助只显示适用的资源参数；查看帮助不要求构建产物或 NPU。

结果目录包含 `config.json`、各阶段/各设备日志与原始 JSON，以及：

- `summary.csv`：各卡图数、独立/并发带宽、保留比例和下降比例。
- `aggregate.csv`、`aggregate.json`：总吞吐、窗口重叠率与起跑偏差。
- `report.md`：配置和结果表；AICPU 单独标记 worker 数。

并发总吞吐使用所有卡的有效字节之和除以最早开始至最晚结束的实际窗口。
窗口重叠率低于 95% 时保留报告并返回失败，需检查日志后再判断竞争。
扫描时各并行度存入 `cores_N/` 或 `workers_N/`，顶层汇总全部配置。

重新生成已有目录的汇总，无需设备：

```bash
bash tests/run_remote_cpu_batch_get_multicard_perf.sh build-npu --summarize reports/某次测试
```
