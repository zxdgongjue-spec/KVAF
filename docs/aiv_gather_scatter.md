# AIV Gather 与 Scatter 实现与配置

本文覆盖 URMA AIV Gather Read、SGL Push Scatter 和 Gather-Push-Scatter。
通用资源、绑定和图接口见[执行框架实现与使用](cache_transport_execution_implementation.md)，
构建、正确性与压测入口见 [AIV Gather 与 Scatter 性能验证](aiv_gather_scatter_performance.md)。

## 数据通路

| 链路 | 执行配置 | 搬运流程 |
| --- | --- | --- |
| Gather Read | `GetExecutionConfig("urma", "aiv", "gather")` | AIV 发送分段源地址清单。CPU 聚合到连续 DDR staging 并发布连续 Ready 前缀。AIV 可提前构造 READ WQE，数据就绪后从 staging 直接 READ 到目标 HBM。 |
| SGL Push Scatter | `GetExecutionConfig("urma", "aiv", "scatter")`，`KVAF_SCATTER_CPU_GATHER=0`（默认） | AIV 将源地址清单 WRITE 到 K 端 mailbox。CPU 使用离散源 SGL WRITE 到连续 HBM staging，AIV 通过 UB 搬到输出行。 |
| Gather-Push-Scatter | 同一 Scatter 配置，`KVAF_SCATTER_CPU_GATHER=1` | CPU 复制离散源到连续 DDR staging，再 WRITE 到连续 HBM staging。启用流水后，CPU Gather、WRITE 和 AIV Scatter 可同时处理不同分片。 |

两种算法均支持单 EID、1–8 核和空请求。设备上的 int32 `miss_count` 决定处理的有效前缀。
源地址可重复，输出行可离散但必须唯一，token offset 受源 block 范围约束。
用 `get_resources` 设置 Get 的核数与算法参数，Put 通过自己的配置选择。
`ExecutionResources(trusted_get_inputs=True)` 由调用方保证 Tensor 布局、索引、容量和 stream 生命周期。

## Gather Read

每核使用一条控制 Jetty 和一条数据 Jetty。受信输入超过每 lane 1024 行时先通知首段，
CPU 等后缀清单发布后继续复制。CPU 只发布已拷贝、无空洞的连续字节前缀。
AIV 可以在等待 Ready 时准备双 UB bank；只为完整就绪的 WR 敲 doorbell，
保留跨 chunk 在途 READ，在物理队列容量边界和末尾回收 CQ。最终 ACK 和数据 CQ 均完成后才能复用 staging。
K 端与 AICPU 共用 Gather Worker、Executor 和复制逻辑，AIV 使用连续前缀与协作块调度，
AICPU 按地址组推进。

| 配置 | 含义 |
| --- | --- |
| `ExecutionResources(gather_sgl_size=N)` | 一条 READ 的 SGL 范围 1–6，默认 6。 |
| `KVAF_AIV_GATHER_CHUNK_BYTES` | 默认 131072 B。0 表示等待整批 ACK 后再 READ，非零值须为 uint32 范围内的 64 B 倍数。 |
| `KVAF_AIV_GATHER_PREPARE_AHEAD` | 控制等待期间是否提前构造 WQE。普通模式默认 0，协作模式默认 1。 |
| `KVAF_AIV_GATHER_COOPERATIVE_CHUNKS` | 0 关闭协作模式。等分接受 2、4、8、16、32，启用小首块后表示尾块数，范围 1–32。协作模式要求非零 CHUNK_BYTES 及 PREPARE_AHEAD=1。 |
| `KVAF_AIV_GATHER_FIRST_CHUNK_DIVISOR` | 默认 0。设置 D≥2 后，首块为每 lane 有效字节的 1/D，其余按配置尾块数等分。块边界按 64 B 对齐并截断到实际字节数。 |
| `KVAF_AIV_GATHER_COALESCE_SGES=1` | 每组的输出索引须连续，且 `token_bytes × SGL ≤ 65536`。组内连续目标合成一个 SGE，READ 数和有效载荷维持原值。 |
| `KVAF_AIV_GATHER_CHECK_STATUS=1` | 普通异步调用恢复逐批状态检查。用于诊断，性能脚本要求关闭。 |
| `KVAF_AIV_GATHER_PROBE` | `ack`、`wqe`、`sq`、`first_read` 分别验证整批 ACK、首批编码、写 SQ 和首批 READ 完成。使用同步功能入口。 |

如果启动时报已移除的 `KVAF_AIV_GATHER_SHARD_PIPELINE`、`KVAF_AIV_GATHER_PACKED_POSTS`
或 `KVAF_AIV_GATHER_PROGRESS_MODE`，清除这些环境变量。配置在资源初始化时读取，
对照时重新创建 Runtime。

`token_bytes × SGL > 65536` 时，Gather 等整批 ACK，并拆分 READ 使每条不超过 64 KiB。
此配置要求关闭提前准备和协作分块。

## Scatter

默认 4 条共享 payload Jetty。设置 `ExecutionResources(jettys=N)`、
`KVAF_SCATTER_JETTYS_PER_CORE` 或压测的 `--jettys-per-core N` 后，总数为核数 × N，上限 32。
大于 1024 行的受信请求可先发布首段清单和 notify，再准备后缀。

| 配置 | 含义 |
| --- | --- |
| N 端 `KVAF_SCATTER_PIPELINE` 或 `--pipeline` | 默认 1。CPU 在同一 Jetty 的 payload 后发布 Ready，AIV 提前 Scatter。设为 0 后 AIV 等整批 Done 再 Scatter。 |
| N 端 `KVAF_SCATTER_JETTY_CURSORS` 或 `--jetty-cursors` | 默认 0。在 pipeline=1 时设为 1，各 Jetty 的 Ready 消费独立推进。 |
| N 端 `KVAF_SCATTER_OVERLAP_HEAD_CQ` 或 `--overlap-head-cq` | 默认 0。设为 1 后，后缀清单构造与首段控制 CQ 等待重叠。 |
| K 端 `KVAF_CPU_GATHER_INTERLEAVE` | 默认 0。Gather-Push-Scatter 下设为 1，启用交错复制和按 Jetty 独立供数。线程不足或边界不匹配时回退。 |

同一分片先完成 Gather 再提交 WRITE。CPU 回收所有 payload CQE 后发 Done，AIV 在确认 Done
成功并完成输出 DMA 后释放本窗。`--gather-threads` 和 `--gather-mode`
用于 AIV Gather Read 和 Gather-Push；CPU 线程继承进程亲和性，由系统调度。
纯 SGL Push 不执行这些 Gather 调度。

## 分窗、图和部署

- 一次 kernel launch 可以处理超过 65,536 行。Scatter 在所有 AIV 核确认本窗 Done 和输出写回后，
  复用固定 65,536 行的 HBM staging。Gather 按每 lane 的 DDR staging 容量独立推进。
  全局输出仍使用原始 `output_indices`。阶段 profile 记录末窗，完成状态累计整次请求。
- 同一执行实例的多张图、同图多个节点和 eager 调用在同一 stream 串行，共用传输和大块工作区。
  每个图节点持有自己的绑定和完成状态。Gather 图禁用 kernel profiling 和探针；
  Scatter 可以按租约读取最近完成的节点报告。图捕获、释放及异常恢复流程见[图接口](cache_transport_execution_implementation.md#get-graph-example)。
- CPU 服务、NPU Host/Python 和设备 kernel 用同一版本构建。AIV Gather/Scatter 分别加载
  `kvaf_gather_batch_get_kernels.o` 和 `kvaf_scatter_batch_get_kernels.o`，入口为
  `KvafGatherBatchGetAivKernelV13`（256 B）和 `KvafScatterBatchGetAivKernelV2`（176 B）。
  旧 `kvaf_sequential_batch_get_kernels.o` 路径仍按所选算法映射到对应产物。
  Scatter 是 64 KiB 动态 UB 的 SIMD/SIMT kernel，可用 `tests/python/aiv_kernel_metadata.py` 检查 AIV 类型元数据。
- AICPU Scatter mailbox 的 Host、设备包和 K 端服务也需配套升级，见 [AICPU CPU Push Scatter](aicpu_cpu_push_scatter.md)。
