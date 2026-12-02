# AICPU GatherRead

CPU 按源地址清单 gather 到 DDR staging，AICPU 再 READ 到 `output_indices` 指定的输出行，
支持离散输出。算法选择：`GetExecutionConfig("urma", "aicpu", "gather")`。

## 构建与启动

CPU 端：

```bash
./build.sh cpu
./build-cpu/runtime/kvaf_cpu_service --listen 0.0.0.0 --port 21111
```

NPU 端先加载 CANN `set_env.sh`，再构建并安装设备包：

```bash
./build.sh npu
./build.sh npu --check-kernel
export PYTHONPATH="$PWD/build-npu/python${PYTHONPATH:+:$PYTHONPATH}"
```

两端使用配套代码，更新后重启进程。仅构建 AICPU Gather/Put 可用 `./build.sh aicpu-urma`。

## 默认配置

| 配置 | 默认值 | 覆盖方式 |
| --- | --- | --- |
| CPU Gather 线程总预算 | **12** | 服务参数 `--gather-threads N` |
| AICPU Get worker 数 | **6** | `ExecutionResources(cores=N)`；压测参数 `--aicpu-workers N` |
| 每 worker 数据 Jetty 数 | 1，另有 1 条控制链 | `ExecutionResources(jettys=N)` 或压测参数 `--jettys-per-worker N`，范围 1–8 |
| 每次发送的地址块数 | **3** | `ExecutionResources(gather_address_groups_per_post=N)` 或 `KVAF_GATHER_ADDRESS_GROUPS_PER_POST=N` |

地址块数接受任意正整数，优先级：显式资源配置 > 环境变量 > 默认值 3。
初始化日志 `GATHER_READ_CONFIG` 显示生效值；不同 Runtime 可独立配置。

CPU 线程预算在 worker 间均分，须不小于 worker 数；默认等待模式为 `active`。
需要 NUMA 绑定时，在 CPU 服务命令前加 `numactl --cpunodebind=N --membind=N`。
NPU EID 自动探测；CPU 多 FE 与 AIV 共用 `peer_ub_device="A,B"` 或压测参数 `--peer-ub-device A,B`。
建链时按 `worker_id % FE数` 固定分配 CPU 设备，每个 worker 的控制链和数据链绑定同一 FE。
例如两个 FE 时，worker 0/2/4 固定绑定 A，1/3/5 固定绑定 B，运行中不切换 FE。
多 FE 用于跨机、单个 NPU EID，设备名须来自服务公布的列表；
自动选择共用主仓的 `KVAF_DEFAULT_PEER_FE_COUNT`，默认 2 个 FE。同机使用配对拓扑选路。

## 地址流水

前两批地址各自发送，后续按配置合并发送；配置超过剩余块数时，一次发完剩余地址。
例如单个 worker 读 1,366 项、每批 192 项时：

| 操作 | 分块 |
| --- | --- |
| 地址发送，默认值 3 | `192 + 192 + 576 + 406` |
| CPU gather / 数据 READ | 七批 192 项，末批 22 项 |

AICPU 发出异步 ready 查询，在查询期间构建 WQE 和后续地址；数据就绪后提交 READ。
地址和通知走控制 Jetty，数据走数据 Jetty；数据链只在每波结束时收取各链尾批 CQE。
CPU 发布最终 ready 前已写入 ACK，AICPU 不再单独查询 ACK。
WQE 优化自动生效，目标地址仍逐项读取本轮 `output_indices`。

大请求沿用主仓的内部分窗处理，`miss_count` 为 int32；可用 `gather_ddr_bytes` 设置工作区预算。
READ 每批最多 32 条 WR，每条最多 6 个 SGE，每个 SGE 对应一个完整 token。
不再限制 `6 × token_bytes <= 65536`，单条 READ 可以超过 64 KiB。

## 压测与计时

沿用统一压测入口，省略 worker 参数即使用默认 6 个。将 CPU 地址和设备号替换为实际值：

```bash
KVAF_CPU_SERVICE_ADDR=127.0.0.1:21111 DEVICE_ID=2 \
bash tests/run_remote_cpu_batch_get_perf.sh build-npu \
  --backend gather_read --execution both \
  --request-length 32768 --table-capacity 4096 --miss-count 4096 \
  --token-bytes 656 --tokens-per-block 128 \
  --seed 20260903 --no-sort-input-indices \
  --source-access-pattern random --output-access-pattern contiguous \
  --warmup 10 --iterations 100 --kernel-profile
```

`scope=kernel` 是最早 worker 进入到最晚 worker 退出，包含 CPU 和网络等待。
`scope=end_to_end` 在 eager 下测 Host 调用到完成，graph 下测同一 stream 的 NPU Event 间隔。
Gather/Scatter 图模式默认使用 ACL 原生单 Get 图计时；输入更新、校验和 profile 回读不计入测量。

分段看 `BATCH_GET_BREAKDOWN`：每轮取最后完成的 worker，再对配对阶段取平均，可以相加：

```text
kernel = start_offset + request + publish + read + ack + outer_other
read   = read_setup + wr_build + ready_wait + post + cq_wait + read_other
```

`request` 含查地址及缓存维护，`publish` 含地址 WRITE 提交及实际完成等待。
`ready_wait` 是 ready 查询的提交和收取时间，不等于 CPU 的纯拷贝时间；
期间构建 WQE、查地址和发布地址各记入自己的阶段，不重复计时。
`cq_wait` 是数据 READ 完成等待，当前流水的 `ack` 为零。
`BATCH_GET_PROFILE` 的阶段分别取 worker 最大值，不能直接相加；原始配对数据见 `kernel_breakdown.csv`。

开启 A 端 `--kernel-profile` 后，`BATCH_GET_DATA_READ` 汇总有效数据量和观察到的数据 READ 带宽。
每个 Get 的计时从各 worker 最早的数据 READ 提交到最晚取到数据 CQE；期间仍可能有控制查询或
批次间空档。`data_max_post_gap_us` 是同一请求窗口内相邻数据 READ 提交之间的最大间隔，期间前一批仍可能在途。
`ready_query_us` 是从发出控制查询到处理返回的累计时间，其中可能与其他 AICPU 工作重叠。

支持能力协商的 K 端会自动记录近期请求，无需另外打开 `KVAF_GATHER_PROFILE`。查看 K 端的
`CPU_GATHER_PROFILE` 行，按 `session`、`staging_address` 和 `sequence` 匹配 A 端
`worker_timeline.csv` 中的 `cpu_session`、`staging_address` 和 `first_wire_sequence`。
在单窗口 Get 中这组标识对应一条请求；多窗口 Get 的 A 端带宽包含所有窗口，标识指向第一窗口。
K 端的 `last_thread_addr_wait_ns` 和 `last_thread_memcpy_ns` 来自该 lane 最晚完成的 CPU 线程，后者
覆盖拷贝循环及其中的地址遍历与预取。`coordinator_group_sync_ns` 记录协调线程等同组参与者的耗时。
不同线程的时间可能重叠。`CPU_GATHER_PROFILE_SUMMARY` 给出各 lane 保留样本的均值。
A 端需要使用配套的 Host 库、Python 绑定和 AICPU 设备包。

## 预填 DDR 的 AICPU READ 基线

用同一套 AICPU 数据 Jetty、FE 路由、每批 WR 大小和尾部 CQE 策略，测预填 DDR 到 NPU HBM 的持续吞吐。
K 端在建链时填充 staging 的实际页，A 端在计时外校验输出。测量阶段只有数据 READ，不发送地址清单、
不启动 CPU Gather 线程、不查询 `ready_bytes`。两端都需要更新，A 端同时安装配套 AICPU 设备包。

```bash
bash tests/run_remote_cpu_aicpu_read_perf.sh build-npu \
  --peer "$K_IP:21110" --devices 6 7 \
  --peer-ub-device udmac0d1e2,udmac0d1e3 \
  --requests 8192 --token-bytes 656 --aicpu-workers 6 --jettys-per-worker 1 \
  --graph-calls 256 --seconds 3
```

`--devices 6` 只运行单卡，终端输出 `AICPU_READ_ONLY_RESULT bandwidth_GBps`。
两卡时逐卡独跑再并发，并发合计看 `concurrent_wall_GBps`。结果是该测试配置下软件可达的
DDR 到 HBM 有效带宽，包含 AICPU 构建和提交 WR、完成等待、图回放及同步。有需要再加 `--kernel-profile`。
每轮回放重复读取相同的 staging 区域。测试更大的 DDR 工作集时，可提高请求数；超过工作区窗口时，
还需提高 `--gather-ddr-bytes`。显式指定相同的 `--gather-read-wave-wrs` 可以固定在途 WR 上限。

上述对照沿用 Gather 的 6 个 SGE，每条 WR 最多搬运 `6 × 656 = 3936 B`。测连续大块 READ 时，
用 `--gather-sgl-size 1` 让每条 WR 对应一个连续 SGE，并用 `--token-bytes` 指定单条 WR 字节数。
以下是双卡双 FE 的 64 KiB/WR 配置，单次 Get 每卡 48 MiB，每 worker 128 条 WR。

```bash
bash tests/run_remote_cpu_aicpu_read_perf.sh build-npu \
  --peer "$K_IP:21110" --devices 6 7 \
  --peer-ub-device udmac0d1e2,udmac0d1e3 \
  --requests 768 --token-bytes 65536 --tokens-per-block 1 --gather-sgl-size 1 \
  --aicpu-workers 6 --jettys-per-worker 1 --gather-read-wave-wrs 128 \
  --gather-ddr-bytes 1073741824 --graph-calls 32 --seconds 5
```

测 128 KiB/WR 时可改用 `--token-bytes 131072 --requests 384`，测 512 KiB/WR 可用
`--token-bytes 524288 --requests 96 --gather-ddr-bytes 3221225472`。两组都保留每卡每次 Get 48 MiB。
工作区以至少 4096 行分配，也会受 K 端注册页大小影响。512 KiB/WR 的最小工作区略大于每卡 2 GiB。
从设备日志 `AICPU_READ_ONLY_CONFIG` 确认 `max_wr_bytes`，从 `GET_FE_SELECTION` 和 `GATHER_ROUTE` 确认 FE 路由。
大块模式复用已有预填协议和设备内核 WR 布局。在 K 端已运行支持预填的服务、A 端已安装配套设备包时，
更新脚本并重新编译 A 端的 Host 库和 Python 绑定即可。

## 预构建 SGL 的持续 READ

`tests/run_remote_cpu_aicpu_sgl_perf.sh` 使用独立的 `KvafAicpuSglReadExecutionV1` 设备入口。
默认连续读取 K 端 DDR，每条满载 READ 的源为一个连续 3936 B SGE，目标为六个 656 B SGE，
目标行连续。K 端在建链阶段预填数据。每个 worker 在一次算子开始时构建整个窗口的 WR/SGL，
随后复用 256 次，每批最多提交 32 条 WR。提交、Jetty 轮转和完成策略与 Gather 对齐，
只在 wave 内各 Jetty 的最后一批设置强序和 CQE，其他批次使用 relaxed placement。
收取该 wave 全部尾部 CQE 后，再提交下一个 wave。算子返回前收取全部 CQE，
每个目标批次都在上一次完成之后复用。WR 构建和算子启动耗时分摊到重复读取的总数据量中。

在 A 端更新 Host 库、Python 绑定和设备包后执行，已有支持预填协议的 K 端服务可继续使用。
在已配置 CANN 的 NPU 环境中，构建命令为 `bash build.sh aicpu-urma --build-dir build-npu`。

```bash
bash tests/run_remote_cpu_aicpu_sgl_perf.sh build-npu \
  --peer "$K_IP:21110" --devices 6 7 \
  --peer-ub-device udmac0d1e2,udmac0d1e3
```

默认每卡 6 个 worker，每 worker 1 个数据 Jetty，8192 个 token，16384 个表项。
wave 上限使用 Gather 的自动策略，miss-count 不超过 8192 时为每 worker 512 条 WR，
更大请求为 64 条。实际在途数受该 worker 的剩余 WR 数约束。
单次算子重复读取 `8192 × 656 × 256 = 1375731712 B`。
`payload_bytes` 和带宽都按完成的重复次数计数。
测试固定工作集的重复 READ，反映该工作集、内存缓存状态、路由与 SGL 布局下的持续有效吞吐。
单卡可用 `--devices 6`。输出 `AICPU_SGL_READ_RESULT bandwidth_GBps`，双卡并发看
`aggregate.json` 的 `concurrent_wall_GBps`。加 `--kernel-profile` 后，设备 CSV 的数据 READ
字节数同样包含重复次数，`data_span_ns` 覆盖首次数据提交至最后观察到的 CQE。

`--gather-read-wave-wrs` 可显式覆盖每 worker 的 wave 上限，例如 32、64、128、256、512。
`--aicpu-workers 1 2 4 6` 扫描 worker 数。`--jettys-per-worker` 设置每 worker 的数据队列数。
`--aicpu-read-repeats` 设置设备内复用次数，范围 2..65536。设为 1 时使用原纯 READ 路径。
`--gather-sgl-size` 和 `--token-bytes` 控制每条 READ 的目标 SGE 数与每段字节数。
`--output-access-pattern random` 可对照打散目标。增大请求数可增加实际访问的工作集。
大工作集需要匹配的 `--gather-ddr-bytes` 和 CPU 大页容量。

完整 Tensor 接口、Graph、输出绑定和生命周期见 [实现与使用](cache_transport_execution_implementation.md)；
更多压测参数见 [统一 Get 性能测试](batch_get_performance.md)。
