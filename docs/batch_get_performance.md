# 六种 Get 共用一个性能入口

AIV Gather Read 和两种 AIV Scatter 除统一入口外，也可使用各自的[独立性能入口](aiv_gather_scatter_performance.md)。

构建并安装 NPU 产物、启动匹配的 CPU service 后，在仓库根目录运行：

```bash
KVAF_CPU_SERVICE_ADDR=127.0.0.1:21111 DEVICE_ID=2 \
bash tests/run_remote_cpu_batch_get_perf.sh build-npu \
  --backend aiv --execution both \
  --request-length 32768 --table-capacity 4096 --miss-count 4096 \
  --token-bytes 656 --tokens-per-block 128 \
  --seed 20260903 --no-sort-input-indices \
  --source-access-pattern random --output-access-pattern contiguous \
  --warmup 10 --iterations 100 --kernel-profile
```

选择 backend 及其并行度参数，其他负载参数保持一致：

| `--backend` | 执行路径 | 常用并行度参数 |
|---|---|---:|
| `aiv` | URMA AIV Direct | 本机 `--aiv-cores 3 --jettys-per-core 1`，远端 A+K `--aiv-cores 4 --jettys-per-core 1` |
| `ubmem` | UBMEM AIV Direct | `--aiv-cores 16` |
| `gather_read` | URMA AICPU Gather | `--aicpu-workers 6` |
| `cpu_push_scatter` | URMA AICPU Scatter | `--aicpu-workers 6` |
| `aiv_gather` | URMA AIV Gather | `--aiv-cores 4 --gather-sgl-size 6` |
| `aiv_scatter` | URMA AIV Scatter | `--aiv-cores 4 --jettys-per-core 2` |

六种后端共用请求生成、建表、预检、预热、输出校验、eager/graph 测量和结果格式。
未显式设置并行度时，URMA AIV Direct 根据已连接的 CPU service 选默认值。本机每卡 3 核，在途 READ 上限为 1280。远端 A+K 每卡 4 核，在途 READ 上限为 2432。两者均为每核 1 个 Jetty。UBMEM 使用 16 核，Gather/Scatter 使用
6 个 AICPU worker，与 Runtime 的算法默认值一致。命令行参数或环境变量可覆盖。
`--aiv-cores` 表示 AIV 核数，`--aicpu-workers` 表示 AICPU worker 数。
AICPU Gather 支持 1..8 个 worker，AICPU Scatter 的上限取设备报告的 AICPU 核数。
旧 `--workers` 写法仍接受以兼容已有命令。
UBMEM 不使用 Jetty 参数。`--table-capacity` 是源块数量，
`--miss-count` 是本轮有效请求数，二者独立。

### AIV Gather 和 AIV Scatter

两者接受 1..8 个 AIV 核，省略 `--aiv-cores` 或设为 0 时由 Runtime 选择本机 2 核或远端 4 核。
每卡最多指定一个 NPU EID，每 token 最多 65535 字节。两者仅支持 ACL Graph。
`--trusted-get-inputs` 可启用可信输入路径，`--no-trusted-get-inputs` 可覆盖环境变量
`KVAF_GATHER_TRUSTED_INPUTS`。默认关闭。

- AIV Gather 每核固定一个控制 Jetty 和一个数据 Jetty。`--gather-sgl-size` 支持 1..6，
  默认 6，可用 `KVAF_AIV_GATHER_SGL_SIZE` 覆盖。
- AIV Scatter 默认共享 4 个 payload Jetty。可用 `--jettys-per-core` 或
  `KVAF_SCATTER_JETTYS_PER_CORE` 指定每核数量，核数乘以每核数量最多 32。

下面的命令分别采集 AIV Gather 的同步调用及阶段明细，并测量 AIV Scatter 的 ACL Graph。

```bash
bash tests/run_remote_cpu_batch_get_perf.sh build-npu \
  --peer 127.0.0.1:21111 --device-id 2 --backend aiv_gather \
  --request-length 4096 --table-capacity 4096 \
  --execution eager --get-timing sync-call --kernel-profile

bash tests/run_remote_cpu_batch_get_perf.sh build-npu \
  --peer 127.0.0.1:21111 --device-id 2 --backend aiv_scatter \
  --request-length 4096 --table-capacity 4096 \
  --execution graph --graph-api acl --multi-graph-check --kernel-profile
```

## 计时范围

默认 `--get-timing async-drain` 测异步提交到 `drain_get()` 返回，
包括设备完成等待和请求租约清理。
AIV、UBMEM 的 eager 完成路径只等待并释放资源，不清零、回读或检查 Get 状态报告；
同步 `--get-timing sync-call` 使用相同完成规则。ACL 提交和同步错误仍会返回失败。
Get 输出正确性由计时后的 Tensor 校验验证；显式 profile 快照仍读取并验证设备报告。
UBMEM Put 事务确认和 graph 释放时的状态检查有各自用途。

Graph 的 E2E 使用同一 stream 上 replay 前后两个 NPU Event 的间隔，
资源准备、输入更新及同步、输出校验和 profile 读取均在计时外。
所有后端的图模式默认使用 ACL native。一次 C++ 调用完成 Event 记录、图提交、
完成等待和 Event 耗时读取，复用两个 Event，等待期间释放 GIL。
每张计时图捕获一个 Get，`--graph-replays` 控制计时前的正确性回放次数。
AICPU Scatter、AIV Gather 和 AIV Scatter 固定使用 ACL Graph。其余后端可显式选择 `--graph-api torch`。
可在 `--execution graph` 或 `both` 下加 `--multi-graph-check`，在单节点图计时前
验证两张图交替回放、多个 Get 的数据正确性，以及释放其中一张后另一张继续回放。
AICPU Gather/Scatter 额外检查未回放节点不能误报完成，配合 `--kernel-profile` 还验证
未回放节点没有可读 profile、各节点 profile 独立，以及其他图回放不改写其报告。
AIV Gather/Scatter 在同一 stream 上检查图节点状态和 eager/graph 交错执行，
通过后输出 `AIV_GET_MULTI_GRAPH_CORRECTNESS_PASS`。
回归命令见[执行框架验证说明](cache_transport_execution_validation.md)。

`BATCH_GET_RESULT scope=end_to_end` 在 eager 下报告 Host 延迟和带宽，
在 graph 下报告 Event 间隔和对应带宽。
`scope=kernel` 使用最早 worker 进入到最晚 worker 退出的时间计算有效带宽。
`--kernel-profile` 增加阶段和 worker 明细，UBMEM 同时开启对应细分打点。
AIV Scatter 在 eager 和 graph 模式均提供算子指标。AIV Gather 仅在同步 eager 测量中提供算子指标，
因此异步 eager 和 graph 只输出 `end_to_end`。AIV Gather 的 `--kernel-profile` 要求
`--execution eager --get-timing sync-call`。`--execution both --get-timing sync-call`
仍会输出同步 eager 的基本算子指标，并在采集 graph 指标前关闭 profiling。

时间单位为微秒，带宽使用有效载荷一次除以对应耗时；`p50_GBps` 对应 P50 延迟。
AIV Gather/Scatter 的多窗口 kernel 指标按 profile 记录的最后一窗时间和字节数计算，
端到端指标仍覆盖整次调用。启用打点时测得时间包含其开销。profile 快照读取和结果打印在计时外。
阶段可嵌套或重叠，各段 P50 不能相加得到总 P50。

稳态绑定直接读取 Tensor 属性，只保存维数和首维长度，不复制完整 shape。
Tensor 元数据使用缓存的方法名调用；stream getter 每次只读取一次，保留 Torch 队列刷新。
Gather/Scatter 在 Prepare 中构建并校验一次本轮输入，Launch 复用该结果；两阶段间请求元数据须保持不变。
AICPU 函数句柄首次解析时加锁，后续通过原子读复用；已加载设备包在进程内不卸载。
普通 Get 完成并验证状态后，重复 Check 复用本轮结果，下一次 launch 清除该标记；
graph 的每次 Check 仍重新读取报告。首次完成等待、状态回读和错误检查保留在 eager E2E 中。
保护并发提交、表引用、执行资源及 session 生命周期的锁仍保留。

例如测试 Gather 的 ACL native 单 Get 图模式：

```bash
bash tests/run_remote_cpu_batch_get_perf.sh build-npu \
  --peer 127.0.0.1:28990 --device-id 1 \
  --backend gather_read --aicpu-workers 6 --execution graph \
  --request-length 32768 --table-capacity 16384 --miss-count 8192 \
  --token-bytes 656 --tokens-per-block 128 \
  --graph-replays 8 --warmup 100 --iterations 1000 --kernel-profile \
  --output-dir results/gather-native
```

收敛后不再提供 `--graph-submit`、`--graph-get-count`、`--get-binding` 实验参数。
基础 kernel/阶段 profile 保留。AIV Gather 明细包含原生 Host 阶段，AIV Scatter 明细包含 CPU 侧阶段。
重新构建 NPU 产物并安装匹配的 AICPU 包后再运行，避免混用旧绑定和旧 kernel。

## 导出 CSV

每次单卡测试成功后，脚本自动将 `summary.csv` 写到当前目录下的
`reports/batch-get/<时间戳>-<backend>-d<设备号>/`。开启 `--kernel-profile` 时，
同一目录还会生成 `profile.csv`。要指定目录，只需传 `--output-dir`：

```bash
DEVICE_ID=2 bash tests/run_remote_cpu_batch_get_perf.sh build-npu \
  --peer 127.0.0.1:21111 --backend ubmem --aiv-cores 16 --execution both \
  --request-length 32768 --table-capacity 4096 --miss-count 4096 \
  --warmup 10 --iterations 100 --kernel-profile \
  --output-dir reports/get-ubmem-4096
```

总结表每个执行模式一行，列名固定，可以合并不同后端的结果。`e2e_p50_GBps`
是端到端有效带宽，`kernel_p50_GBps` 是算子有效带宽。未采集算子指标时 `kernel_*` 列留空。
`aiv_cores`、`aicpu_workers` 和 Jetty 等参数只填适用项。AIV Scatter 使用共享池时
`jettys_per_core` 留空。

`profile.csv` 每个指标一行，
用 `kind`、`name`、`metric` 区分阶段、Host、AIV core 或 AICPU worker 的统计值。
时间、周期和带宽单位在指标名中标明。扫描多个后端或规模时，省略 `--output-dir`
即可为每次运行分别保存结果。手动指定目录时请按用例分开：同名文件会被覆盖，
关闭 profiling 不会删除目录中已有的明细文件。

## 扫描负载

扫描使用同一入口的普通循环，例如将单点命令中的 `--miss-count` 替换成
`"$misses"`，外层使用 `for misses in 2048 4096 8192; do ...; done`。
调整 token 字节数或 worker 数时采用相同方式，不再维护独立后端 benchmark、
Host 扫描器、周期扫描器及其专用结果解析格式。

Get 性能使用本文入口，数据预检和输出校验保留在计时之外。
多卡并发复用相同负载和图执行组件，测试独立和并发的持续吞吐。
下面的命令在两张卡上测量 AIV Gather。

```bash
bash tests/run_remote_cpu_batch_get_multicard_perf.sh build-npu \
  --peer 127.0.0.1:21111 --backend aiv_gather --devices 1 2 \
  --request-length 4096 --table-capacity 4096 --graph-calls 16
```

多卡入口也接受 `--backend aiv_scatter`。执行流程和指标定义见[多卡带宽测试](batch_get_multicard_performance.md)。

## Python 入口与公共模块

`tests/python/` 只保留性能入口和 trace 汇总工具：

- `test_npu_batch_get_perf.py`：六种 Get 的统一性能测试。
- `test_npu_batch_put.py`：三种 Put 的同步性能测试。
- `test_npu_runtime_perf.py`：Runtime 各 API 的性能扫描。
- `batch_get_multicard_perf.py`：多卡并发性能组织。
- `summarize_get_dispatch_trace.py`、`summarize_put_dispatch_trace.py`：调度分段汇总。

公共模块统一放入 `utils/`，通过 `from utils.xxx import ...` 使用：
backend 发现、DSA key、NPU EID、请求数据模式、共享参数和校验、执行资源与绑定、
图输入更新、捕获与释放、统计和多卡 worker。
独立功能、配置和单元测试以及配套启动脚本已移除。
