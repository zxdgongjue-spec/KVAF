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
| CPU Gather 线程总预算 | **6** | 服务参数 `--gather-threads N` |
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

## 跨机 A+K / 多 FE 性能定界

本节命令使用单卡 `run_remote_cpu_batch_get_perf.sh`。多卡控制器也支持
`--kernel-profile`，可在稳定测量区间按请求标识关联 CPU/NPU 样本，见
[CPU/NPU 联动采集](batch_get_multicard_performance.md#cpunpu-联动采集gather)。

先固定请求数、随机种子、源/输出分布、worker 和线程预算，分别测单 FE A、单 FE B、
双 FE A+B。双 FE 不一定缩短整个请求：完成时间由最后完成的 worker 决定，CPU 内存、
CPU 线程和 FE 的能力也可能不同。用初始化日志 `GET_FE_SELECTION` 确认生效的 FE，
用 `GATHER_ROUTE worker=... cpu_eid=...` 核对多 FE 的 worker 路由。
CPU 日志中的 `lane` 对应 AICPU worker；`CPU_GATHER_THREAD_PROFILE` 的 `worker`
则是该 lane 内的 CPU 拷贝线程编号，不是 FE 编号。

### 采集两侧数据

CPU 服务复用已有开关 `KVAF_GATHER_PROFILE=1`。下面的 NUMA 节点 0、CPU 地址、
NPU 卡号和 FE 名称均须替换为实际部署值，NUMA 节点应与 CPU UB 设备匹配。

```bash
KVAF_GATHER_PROFILE=1 numactl --cpunodebind=0 --membind=0 \
  ./build-cpu/runtime/kvaf_cpu_service --listen 0.0.0.0 --port 21111 \
  --gather-threads 6 --gather-mode active > cpu-gather-two-fe.log 2>&1
```

在 NPU 主机运行小批量诊断，先用 eager 定界，再用同样配置验证 graph：

```bash
KVAF_CPU_SERVICE_ADDR=192.0.2.10:21111 DEVICE_ID=0 \
bash tests/run_remote_cpu_batch_get_perf.sh build-npu \
  --backend gather_read --execution eager \
  --aicpu-workers 6 --jettys-per-worker 1 --peer-ub-device devA,devB \
  --request-length 8192 --table-capacity 4096 --miss-count 8192 \
  --token-bytes 656 --tokens-per-block 128 --gather-read-wave-wrs 64 \
  --seed 20260903 --no-sort-input-indices \
  --source-access-pattern random --output-access-pattern contiguous \
  --warmup 10 --iterations 50 --kernel-profile \
  --output-dir reports/gather-two-fe > npu-gather-two-fe.log 2>&1
```

单 FE 对照只替换 `--peer-ub-device devA` / `devB` 及输出文件名，其余参数保持一致。
这里显式固定每波 WR 上限，避免自动策略在 `miss_count=8192/8193` 边界切换造成混淆。
正式带宽再单独测去掉 `--kernel-profile`、CPU 不设置 `KVAF_GATHER_PROFILE` 的结果，
评估打点开销；诊断耗时包含计时本身的开销。

CPU 侧不在请求热路径打印日志。CPU 与 NPU 使用相同策略：每 16 个 wire 请求选一个候选，
通过确定性哈希优先级在每个 lane 的 512 个槽位中保留分布在运行期的样本。在会话释放或服务
正常关闭时输出 `CPU_GATHER_PROFILE` 和 `CPU_GATHER_THREAD_PROFILE`。
压测退出并正常释放 Runtime 后再收集日志；强制杀进程可能丢失尚未输出的样本。
检查 `CPU_GATHER_PROFILE_BUFFER` 的 `samples`、`stride` 和 `dropped`；`dropped` 是未保留的
采样候选数。一次 Get 有多个内存窗时，
每个窗都会产生 CPU 请求，CPU `sequence` 不能直接当作压测的 sample 编号。

### 如何判读

| 打点 | 范围与定位方向 |
| --- | --- |
| NPU `request` / `publish` | 源地址查表、清单构建及地址 WRITE 的提交/等待；高时先排查地址发布链路。 |
| NPU `wr_build` / `post` | READ WQE 构建及提交；高时排查 AICPU 指令、缓存访问和提交开销。 |
| NPU `ready_wait` | Ready 查询提交和 CQ 收取的暴露时间，包含控制链路开销；需结合 CPU 数据，不能直接归因于 CPU memcpy。 |
| NPU `cq_wait` | 已提交数据 READ 的 CQ 等待；CPU 供数快但这里高时，对照单/双 FE、Jetty 和在途窗口，继续检查数据路径。 |
| CPU `prepare` / `dispatch_to_copy` / `join_wait` | 描述符准备、派发到开始拷贝、协调线程结束工作后等待 helper；用于排查线程启动、调度及负载不均。 |
| CPU thread `source_copy_ns` | 已发布地址的遍历、预取、合并与 memcpy，不包含等待后续地址和 group 协调；高时对照源随机性、NUMA 和线程 CPU 时间。 |
| CPU thread `address_wait_ns` / `address_waits` | 后续源地址尚未发布时的等待及次数；高说明 CPU 在等 AICPU 地址流水，需结合 NPU `request` / `publish`。 |
| CPU thread `group_wait_ns` | pull-group 协调线程等待其他线程完成当前 group；只有 coordinator 记录，用于区分自身拷贝慢和等待 helper。 |
| CPU thread `copy_ranges` / `memcpy_calls` | 非空拷贝范围数与实际 memcpy 调用数；结合 `bytes` 判断源地址是否碎片化、是否发生连续源合并。 |

原 CPU thread `copy_ns` 是整个 `ProcessSource` 的墙钟耗时，包含地址等待、group 协调及
其他推进开销。新增三项是其中互不嵌套的部分，同一线程内可以相加，但不一定覆盖整个
`copy_ns`。它们也是墙钟时间，仍可能包含线程被调度出去的时间；`thread_cpu_ns`
包含自旋工作，不能当作纯 memcpy 时间。

CPU 请求汇总增加 `source_copy_max_ns`、`address_wait_max_ns`、`group_wait_max_ns`
三个线程最大值和 `memcpy_calls`、`address_waits` 的线程总和。三个最大值可能来自不同
线程，不能相加当作一次请求耗时。已有分析脚本会自动统计新增耗时字段，例如：

```bash
python tests/python/analyze_gather_cpu_profile.py cpu-gather-two-fe.log --sgl 6 \
  --fields prepare copy join_wait source_copy_max address_wait_max group_wait_max \
  -o reports/gather-two-fe/cpu-summary.csv
```

CPU 按 `(epoch, region, session, control_address, lane, sequence)` 查原始线程日志；NPU 先看 `kernel_breakdown.csv`
的 `last_worker` 和 `worker_timeline.csv` 的起止偏移，再对照
`BATCH_GET_PROFILE_WORKER`。该日志和 `profile.csv` 还按 worker 输出
`ready_queries_mean`、`ready_no_advance_mean`（grouped 有效样本）、`read_wqes_mean`、
`post_calls_mean` 和 `read_wrs_per_post`，可判断某 FE 的查询是否频繁但无新数据、提交是否碎片化。
若同一 FE 对应的多个 worker 持续偏慢，优先做该 FE 的单路
对照；若所有 worker 的 CPU `source_copy` 都高，则优先检查共享内存/NUMA 路径。
这些现象用于缩小范围，不能单靠一项计时判定硬件故障。CPU 与 NPU 的时钟不共享，
禁止直接相减两侧的绝对时间戳。

完整 Tensor 接口、Graph、输出绑定和生命周期见 [实现与使用](cache_transport_execution_implementation.md)；
更多压测参数见 [统一 Get 性能测试](batch_get_performance.md)。
