# AICPU GatherRead：构建、调用与验证

已有的 `NpuRuntime.batch_get` 可以选择 UMDK 后端。一次 launch 启动 N 个 AICPU 实例，
各自从本轮 NPU Tensor 的输入区间生成源清单，请求 CPU gather 到自己的 DDR staging 区间，
查询自己的就绪前缀、提交 READ，并等待自己的完成通知和 CPU ACK。
indices、offsets、miss_count、output_indices 和数据可以每轮变化，不缓存上一轮内容。
本页描述 `transport="urma"`、`aicpu_batch_get_mode="gather_read"` 的用法；
mode 默认空，表示使用 AIV。`transport="ubmem"` 不能与非空 mode 组合。
Host direct HCCP 建链的 `cpu_push_scatter` 路径见 [CPU 回推说明](aicpu_cpu_push_scatter.md)。
与顶层 BatchGet 一致，`int32[1] miss_count` 指定输入数组的有效前缀长度；
只处理前 `miss_count` 项，取值范围为 0 到输入数组容量。
AICPU 读取这个计数，将有效前缀均分给各 worker；READ 直接使用调用方的 `output_indices` 组 SGL。
源地址直接取 `addresses[indices[i]] + offsets[i]`，调用方保证有效条目的索引、
块内偏移、地址有效性及输出行号正确，输入元数据在本轮完成前保持不变。

## 变长 tensor 读取

`transport="urma", aicpu_batch_get_mode="gather_read"` 支持 eager
`batch_get_ranges`。默认的 `allocation_mode="append_only"` 让不同 tensor
使用独立 Key 并共用 slot。Put 继续使用 `batch_put(keys, source, input_offsets, lengths)`。
读取整个 tensor 时，`indices` 填 AccessTable 行号，`source_offsets` 填 0，
`lengths` 填每个 tensor 的实际字节数。`output_offsets` 是一维 uint8 输出里的字节位置，
各条输出区间须互不重叠。可参考 [append_only 调用示例](../tests/README_append_only.md)。

staging 在 `initialize(ddr_bytes, slot_size)` 时按 worker 固定预留，位于用户 KV 区之后。
原定长预留是 `align64(token_bytes × ceil(65536 / workers))`。使用
`allocation_mode="append_only"` 时，每个 worker 的预留至少为一个 slot，按 64 B 对齐，
计算时 slot 大小最多取 `UINT32_MAX`。显式选择 `fixed` 时沿用原定长预留；
两种模式都支持 range Get。实际可用字节数还受每个 worker 描述头的 `uint32` 上限约束。
远端额外分配包含所有 worker 的 staging、描述符和控制区，并按 slot_size 向上取整。

请求数组最多 65536 项。本轮有效前缀按条数均分给 worker，每个 worker 将分到的实际
读取长度相加。例如每 worker 有 64 MiB，两个 worker 读取 `[48, 48, 1, 1] MiB`
时，第一个 worker 需要 96 MiB，会返回 `ValueError`。请按字节拆批后再次调用。
报错包含触发超限的 worker、请求序号、最低所需字节数和容量。发生参数或容量错误时，
其他 worker 可能已经写入输出，整次输出应丢弃。同一 Runtime 可继续执行合法请求。

`synchronize=True` 时调用会等待并检查结果。异步时用
`check_batch_get_ranges_status(stream)` 在相同 stream 上获取错误，
并在下一次 Get 之前检查本次结果。保留表和请求 Tensor 到执行完成，保留经注册的
Put 源和 Get 输出 Tensor 到 Runtime 关闭。Range Get 使用 eager，工作区与定长 Get 共用，
使用该 Runtime 捕获过定长图后应换用新 Runtime 执行 range。Range API 的 `profile=True`
不可用。

变长 Get 默认 `read_chunk_bytes=0`，每个完整输出区间使用一个 SGE，最多将 6 个 SGE
合入一条 READ WR。单独读取 32 MiB 会构建一条 READ WR。指定正数时，按给定字节数
限制单条 WR，例如 `65536` 恢复 64 KiB 分段。单条 WR 仍须满足实际设备及链路能力，
staging 容量仍按整个 worker 的请求总量检查。

### AICPU 直读模式

设置 `transport="urma", aicpu_batch_get_mode="direct"` 后，`batch_get_ranges`
由 AICPU 直接从各 Key 的 DDR 地址提交 URMA READ，并写到对应的 HBM 输出偏移。
该模式跳过 CPU gather 和相关的远端 staging 预留，继续使用 AICPU BatchPut、
完成事件与 AccessTable 生命周期。定长 `batch_get` 使用 `gather_read` 模式。
`read_chunk_bytes` 仍控制单条 READ 的软件分段。长度须符合 READ ABI 和目标设备限制。

MindSpeed-MM 使用 `features.swap_plan.kvaf_aicpu_batch_get_mode: direct` 切换。
在启动日志确认 `aicpu_mode=direct`。在训练所用的 CANN 环境执行 `./build.sh npu`
更新绑定和设备包，重启训练进程。下面的验收脚本加 `--mode direct` 可校验
超过 GatherRead staging 上限的数据读回、分段 READ、状态检查和分段 PUT。

在已启动 URMA CPU 服务、加载 CANN 环境的目标机上，从仓库根目录执行：

```bash
./build.sh npu
./build.sh npu --check-kernel
KVAF_CPU_SERVICE_ADDR=127.0.0.1:28999 \
  bash tests/run_remote_cpu_aicpu_gather_ranges.sh "$PWD/build-npu" \
  --device 7 --workers 2
```

脚本验证共享 slot、1 MiB 和 32 MiB 读取、每 worker
恰好用满及超限 1 B、邻居 Key 边界、错误后恢复和定长 Get 回归。通过时打印
`AICPU_GATHER_RANGES_HARDWARE_PASS`。脚本使用两个 64 MiB 的 KV slot，
另按上述公式预留额外 DDR。CPU 服务的 `--gather-threads` 须不小于 `--workers`。
需要配套更新 Host 库和 AICPU 设备包并重启客户端，CPU 服务继续使用版本 6 协议。

定长回归在同一 Runtime 中另建一张只含 656 B 对象的表。定长 `batch_get` 的所有
有效表项须等于 `batch_get_token_bytes × batch_get_tokens_per_block`；混合长度表
使用 `batch_get_ranges`。

### 变长性能测试

性能脚本把每个 tensor 写成一个独立 Key，复用原有 AICPU 设备包。可在同次运行里
扫描 worker 数和 READ 分段大小：

```bash
KVAF_CPU_SERVICE_ADDR=127.0.0.1:34555 DEVICE_ID=7 \
  tests/run_remote_cpu_aicpu_gather_ranges_perf.sh "$PWD/build-npu" \
  --workers 2 4 6 --tensor-bytes 1048576 33554432 --repeat 6 \
  --slot-size 134217728 --read-chunk-bytes 0 65536 1048576 \
  --warmup 5 --iterations 30 --output-csv /tmp/aicpu_ranges_perf.csv
```

`--slot-size 0` 根据本次扫描中最重 worker 的字节量自动选 slot 大小。
显式指定 slot 时，脚本在启动 NPU 前检查各 worker 的容量。使用 Python 入口的
`--dry-run` 可离线查看各 worker 负载、KV DDR 和额外 workspace：

```bash
python3 tests/python/aicpu_gather_ranges_perf.py --dry-run --workers 2 4 6 --repeat 6
```

结果包括同步 Put 完成时间、range Get 提交时间和从调用到 stream 完成的时间。
Get 的状态回传随请求入队，Put 的 Key 回收、Host 状态校验及逐字节核对均在计时之外。每个采样均检查 Get 状态，
每个配置在计时前后核对输出。带宽以有效 payload 字节计算，提交时间只报告延迟。
终端输出 `AICPU_GATHER_RANGES_PERF_RESULT`，可通过 `--output-csv` 保存汇总。
每个 worker 仍按请求数量切分，`worker_payload_bytes` 可用于判断负载倾斜或空闲。

### Direct GET 单卡和 8 卡带宽

加载 CANN 环境、构建 NPU 包并启动本机 URMA CPU 服务后，从 KVAF 根目录运行：

```bash
python3 tests/python/aicpu_direct_multicard_perf.py ./build-npu
python3 tests/python/aicpu_direct_multicard_perf.py ./build-npu --profile
```

默认测试卡 0 独跑和卡 0–7 并发，使用 `manage_services.sh` 的端口
`34555–34562`，每个 device ID 对应 `34555 + device ID`。用
`--devices 0 1 2 3 4 5 6 7 --single-device 0 --peers HOST:PORT ...` 可覆盖卡和
服务地址。`--peers` 接受一个共享地址或按 `--devices` 顺序给出每卡地址。
默认分别测 646144、124059648、248119296、682328064 字节。可用
`--tensor-bytes 124059648 --seconds 10` 只测一个大小，`--dry-run` 可预览配置。

每次 GET 读一个 tensor，按默认 4 MiB 划分 DDR key，每个完整 range 提交一条 READ，
尾段使用真实长度。单卡和并发使用同一 payload、worker 数和每卡服务映射。
压测在预热和读回校验后让各卡同步起跑。窗口内重复读取预先写入的同一个 tensor，
复用访问表和 HBM 输出。每笔等待相应 GET 事件并校验状态；Put、表构建、输出比对、
MindSpeed landing copy 和训练计算都在这个算子带宽测试的计时范围之外。

`comparison.csv` 给出参考卡独跑和并发带宽、并发总吞吐及窗口重叠率。
`devices.csv` 给出每卡 Host 提交／GET 完成延迟和有效带宽，原始日志保留在各阶段目录。
用默认运行作为带宽基线，另跑 `--profile` 看设备 kernel 带宽及分段 p50/p99。
分段计时取每次 GET 中 `read_ns` 最长的 worker，分别列出读准备、WR 构造、post、
CQ 等待时间。READ WQE 和 post 次数则在本次 GET 的所有 worker 上求和。
Host 完成时间与设备计时有重叠；WR 构造、post 与 CQ 等待之和也只解释最慢 worker
的读阶段，不代表所有 worker 的总耗时。

### 训练激活卸载带宽基线

AICPU GatherRead 支持把 Put 拆成三个调用。`prepare_put(keys, input_offsets, lengths)`
预留 DDR 并返回句柄，`submit_put(handle, source, stream=...)` 提交 WRITE，
`finish_put(handle)` 等待该 WRITE 的完成事件、验证结果并提交 key。每个 Runtime
允许一笔 WRITE 在途和一笔下一批预留。提交后保留源内容，直到 `finish_put` 成功或
Runtime 完成关闭。用于 URMA 注册的 storage 地址和大小须保持稳定直至会话关闭。
`abort_put` 可取消未提交的预留；返回 `False`
表示 Runtime 仍须保留可能被设备访问的资源。异步 Direct Range GET 可以在同一 stream 上排到
已提交的 WRITE 后面，条件是 GET 的 Key 已提交、输出 HBM 已注册，且输出与 WRITE 源区间
不重叠。该 WRITE 的状态仍由 `finish_put` 校验，其他 GET 路径需要先收尾在途 PUT。
`batch_put` 仍可作同步调用。

在 `prepare_put(..., profile=True)` 时，`finish_put` 返回微秒级阶段耗时。
`device_write_us` 量 AICPU 的 WRITE 处理，`stream_wait_us` 量 Host 等待 WRITE 完成
事件的时间，两个区间可以重叠。`descriptor_upload_us` 量页锁定 Host 内存中的描述符
在 WRITE stream 上入队的 Host 时间。实际传输与 WRITE 一起排在完成事件之前。
MindSpeed 的 `dynamic_io_debug1` 会把这些数据写入
`kvaf.batch_put_profile`，HBM staging copy 单独记为 `kvaf.put_staging_copy`。

变长 GET 在执行 stream 上回传状态并记录完成事件。等待 GET 或释放其 AccessTable 时，
Runtime 只等待相应事件并校验状态。MindSpeed 在读完并完成 landing copy 后回收表和 key，
DDR 容量不足时才在分配路径等待未就绪的回收事件。

[aicpu_activation_offload_perf.py](../tests/python/aicpu_activation_offload_perf.py)
用一次 Runtime 初始化模拟多个训练 step。每层按序 Put 各序列的激活，等前向全部
写完后按层和序列的逆序用 `batch_get_ranges` 读回，并逐层释放 Key。每个序列的
payload 是 `seq_len × bytes_per_token`。传多组 `--seq-lengths` 可以让 step 在不同
形状间轮换。脚本在计时前后逐字节校验源和读回结果。

加载 CANN 环境并启动提供 URMA 的 `kvaf_cpu_service` 后，在 A5 仓库根目录运行：

```bash
export PYTHONPATH="$PWD/build-npu/python${PYTHONPATH:+:$PYTHONPATH}"
python3 tests/python/aicpu_activation_offload_perf.py \
  --peer 127.0.0.1:34555 --device 7 --workers 2 --layers 8 \
  --seq-lengths 128 384 768 1024 --seq-lengths 1024 192 640 256 \
  --bytes-per-token 4096 --slot-bytes 4194304 --allocation-mode fixed \
  --warmup 1 --steps 5 --output-csv /tmp/kvaf_activation_offload.csv
```

将 `--bytes-per-token` 设为每层、每 rank 实际交给 KVAF 的每 token 激活字节数。
示例每个 tensor 为 0.5 至 4 MiB，每个 step 每个方向的有效 payload 为 72 或 66 MiB。
`--token-bytes` 默认 656，用于计算 staging，实际读取长度来自各序列的 `lengths`。
`--dry-run` 可在无 NPU 时检查每个 worker 的负载及 staging、DDR、HBM 预算。

| 字段 | 计时边界 |
| --- | --- |
| `initialize_us` | `link_to` 与初始化，包括启动探测 |
| `cold` / `steady` | 首个业务 step / 读回校验和预热后的 step，各形状单独统计 |
| `put` | 每 step 所有同步 Put 的总和，含注册缓存 miss、提交、等待和 Key 提交 |
| `get_prepare_table` / `get_device_table` | 每 step 的 Host 建表与 NPU 建表开销 |
| `get_submit` / `get_wait` | 每 step 的 Get 调用提交与其后的 stream 等待 |
| `get_status_check` | stream 完成后额外检查 GatherRead 的状态，含状态 D2H 和同步 |
| `get_completion` / `get_checked_completion` | 提交到 stream 完成 / 再加状态检查 |
| `forward_wall` / `backward_wall` | 模拟前向及反向的卸载阶段墙钟时间，反向包含建表、状态检查和释放 |

CSV 包含每一阶段的 p50、p90、p99 微秒和适用的有效 payload 带宽。
`ACTIVATION_OFFLOAD_PASS` 表示所有形状的读回校验通过。脚本执行 eager 卸载和取回，
用空闲 NPU stream 建立基线。训练计算、反向预取重叠和其他 rank 的资源竞争需在真实训练中对照。

排查注册时，把命令改为 `--buffers per-layer` 与默认 `--buffers reuse` 比较。
默认整个 step 复用同一个源和目标 HBM 范围。`per-layer` 给每层传不同的源地址范围，
并用独立的目标 Tensor。两种模式都持有 HBM 到 Runtime 关闭，后续 step 可命中缓存。
首轮差时同时含注册控制 kernel、等待与其他首次准备。

排查小批次开销时，可以增加 `--get-group-size 1`，比较每条序列单独读回和默认每层
一次 Get 的 `get_completion` 与 `backward_wall`。排查卡住时加 `--trace --steps 1`，
看最后一条 `ACTIVATION_OFFLOAD_PHASE`。`get_wait` 包括 CPU gather、AICPU READ 和
stream 上的依赖。训练里若 `d2hprocess` 阶段很长，要对照其入口和退出、它等待的
stream/event 以及最后提交的 KVAF 操作，才能区分等待和实际 D2H 拷贝。

## 构建和启动

当前控制协议使用版本 6，CPU 服务和 NPU 客户端使用配套版本构建并重启。
AICPU 使用独立的输入 ABI；重新安装设备包后再启动客户端。

以下命令均在仓库根目录执行。CPU 端构建服务：

```bash
./build.sh cpu
```

NPU 端先加载训练使用的 CANN `set_env.sh` 并激活训练的 Python 环境。更新 KVAF 代码后，
直接在现有的 `build-npu` 增量重编，使用与训练进程相同的 Python 解释器。构建会检查
该解释器能导入带有 Put 流水接口的绑定。

```bash
PYTHON="$(command -v python3)" ./build.sh npu
./build.sh npu --check-kernel
export PYTHONPATH="$PWD/build-npu/python${PYTHONPATH:+:$PYTHONPATH}"
python3 -c 'import kvaf; print(kvaf._native.__file__); assert hasattr(kvaf.NpuRuntime, "supports_async_batch_put")'
```

默认包含 AIV URMA、UBmem、AICPU Put/Gather/Scatter，生成一份 Python 包，
构建成功后自动安装 AICPU 设备包，无需 `--install-kernel`。
安装需要对所选 CANN 的包目录和加载配置有写权限。

用训练实际使用的 Python 执行检查，确认打印的绑定路径来自当前仓库的
`build-npu/python`，再在同一环境启动训练。开启 `dynamic_io_debug1` 后，
`kvaf.batch_put_profile` 有记录表明训练调用了 Put 流水接口。

CPU 服务使用新二进制重启：

```bash
./build-cpu/runtime/kvaf_cpu_service \
  --listen 0.0.0.0 --port 28990 \
  --gather-threads 8 --gather-mode active
```

同一服务也可供 AIV、UBmem 和 Scatter 使用。`--gather-threads` 是每个 Gather
session 的 CPU 线程总预算，默认 10，须不小于客户端 AICPU worker 数；等待模式默认
`active`，使用主动等待。上例显式将线程预算覆盖为 8。
这两个参数不改变其他后端的执行。Gather 线程继承外部 CPU 亲和性；需要限定 NUMA 节点时，
使用 `numactl --cpunodebind=N --membind=N` 启动服务，或使用 `taskset -c CPU_LIST` 指定 CPU。
示例使用设备 7 和本机服务 `127.0.0.1:28990`，跨主机部署时替换为实际设备号和 CPU 地址。

NPU 进程先加载 CANN 环境，再使用现有 Tensor 接口：

```python
import torch
import torch_npu
import kvaf

torch.npu.set_device(7)
runtime = kvaf.NpuRuntime(
    batch_get_kernel_object_path="",
    batch_get_token_bytes=656,
    batch_get_tokens_per_block=1,
    device_id=7,
    npu_core_count=1,
    transport="urma",
    aicpu_batch_get_mode="gather_read",
)
runtime.link_to("127.0.0.1:28990")
runtime.initialize(ddr_bytes=656 * 8192, slot_size=656)

keys = list(range(4096))
source = torch.randint(0, 256, (4096, 656), dtype=torch.uint8, device="npu:7")
runtime.batch_put(keys, source, [i * 656 for i in keys], [656] * 4096)
table = runtime.prepare_access_table(keys)
device_table = runtime.access_table_view(table, device="npu")
indices = torch.arange(4096, dtype=torch.int32, device="npu:7")
offsets = torch.zeros_like(indices)  # 表项内的字节偏移。
miss_count = torch.tensor([4096], dtype=torch.int32, device="npu:7")
output_indices = indices.clone()
output = torch.empty_like(source)
runtime.batch_get(device_table, indices, offsets, miss_count, output_indices, output,
                  synchronize=True)
assert torch.equal(output, source)
runtime.release_access_table(table)
runtime.shutdown()
```

UMDK device/index 由 Host EID 匹配，不再作为 `NpuRuntime` 参数提供。
`batch_get_kernel_object_path` 仍是必传参数，但 AICPU 填 `""` 即可；
`batch_put_kernel_object_path` 可省略。两者均不用于加载 AICPU 内核。
原来的 `addresses/valid` Tensor 重载也可直接使用。
`NpuRuntime` 通过 `transport` 和 `aicpu_batch_get_mode` 选择后端：
`transport="urma"` 且 mode 为空时使用 AIV；mode 为 `gather_read` 或
`cpu_push_scatter` 时，Get 和 Put 都使用 AICPU。`transport="ubmem"` 要求 mode 为空。
AICPU kernel JSON 由 Runtime 从选定 CANN 根目录的
`opp/vendors/cust/op_impl/aicpu/config/kvaf_aicpu_urma.json` 加载，无需传路径。
环境变量 `ASCEND_HOME_PATH` 和 `ASCEND_CANN_PACKAGE_PATH` 若同时设置，必须指向同一真实目录。
只有一个非空时使用它；都未设置时，依次检查 `/usr/local/Ascend/ascend-toolkit/latest`
和 `/usr/local/Ascend/cann/aarch64-linux/asc`。显式无效目录直接报错；根目录一旦确定，
缺包也不会转到另一套 CANN 安装中搜索。
Runtime 还检查设备 tar 包及 `conf/ascend_package_load.ini` 注册配置，并在远端 DDR 分配前
加载内核、检查所需入口。缺包、缺入口或未构建后端时直接报错，不回退到 AIV。
AICPU-only 构建也必须显式填写 mode；公开 JSON 路径参数已删除。

如果调用方已经持有 NPU 地址表，直接调用现有 Tensor 重载，不必再创建 Host AccessTable 或重新上传地址表：

```python
runtime.batch_get(addresses, valid, indices, offsets, miss_count, output_indices, output,
                  stream=stream, synchronize=True)
```

调用方管理这些地址对应的远端数据生命周期。使用 `prepare_access_table` 的调用仍保留公共元数据接口，
Host 地址表通过整段 H2D 上传；每次 BatchGet 本身不遍历或复制 Host 地址表。

## 与 AIV 共用 Host EID 发现

GatherRead 和 CPU Push Scatter 都由 `NpuRuntime` 的现有
EID 发现流程选路：逻辑设备号映射到物理设备号，读取 CLOS 与 pair_info 候选，
再沿用原有候选验证流程选择可用连接。AICPU 不再自行选择第一个可见 UMDK EID。

Host 将选定 EID 传入 UMDK Prepare，设备端只匹配该 EID 对应的 UB device/index 并创建 context；
没有匹配项时报告失败，交回 Runtime 尝试下一个候选，不改用其他 EID。
UMDK device/index 完全由选定 EID 自动匹配，不再提供单独的设备/索引过滤参数。
测试脚本复用原有 `parse_npu_eids()`，通过 `--npu-eids` 或 `KVAF_NPU_EIDS` 指定 EID；
不指定时自动发现。Python 的 `npu_eids` 在 GatherRead 下按顺序作为候选尝试，
CPU Push Scatter 同样将列表作为按顺序尝试的候选；每次只使用一个 EID。AIV 原有的多 EID 条带语义不变。
候选失败后完成资源清理再尝试下一项，清理失败则停止并保留资源供重试。
`KVAF_NPU_EIDS` 由测试脚本解析后传给 Runtime，Runtime 本身不读取该环境变量。

同一个 Runtime 的 GatherRead/BatchPut 共用选定 EID；CPU Push Scatter 的 HCCP 回推通道
与其 UMDK BatchPut 也绑定同一个 Host EID，各自管理自己的通信资源。
Host/设备控制参数已增加 EID 字段，仍使用单一 `KvafAicpuUmdkControl` 入口。
升级时必须一起重建 Host 库并重新安装设备算子包，然后重启 NPU 进程：

```bash
./build.sh npu
./build.sh npu --check-kernel
export PYTHONPATH="$PWD/build-npu/python${PYTHONPATH:+:$PYTHONPATH}"
```

AICPU 初始化输出 `UMDK_EID_SELECTED source=host device=... eid_index=... eid=...`，
应与 Runtime 选定的 Host 候选一致。该改动不包含 TP 实验、请求邮箱协议变更或诊断清零开关。

## 公开输入模式

公开 Runtime 只提供查表输入，`gather_read_direct` 不再是合法 mode，
测试及 sweep 不再提供 `--source-mode direct`。裸 `addresses/valid` Tensor 重载
仍表示地址表，源地址为 `addresses[indices[i]] + offsets[i]`，不能传入逐请求最终地址替代。

## 用 Python 检查正确性和比较 worker 数

CPU 服务启动后，在仓库根目录运行：

```bash
export PYTHONPATH="$PWD/build-npu/python${PYTHONPATH:+:$PYTHONPATH}"
python3 access_operator/demo/aicpu_batch_get/python/test_batch_get.py \
  --device-id 7 --peer 127.0.0.1:28990 \
  --modes gather_read --workers 1 2 4 5 \
  --blocks 4096 --token-bytes 656 --tokens-per-block 2 \
  --output-row-step 2 --warmup 3 --iterations 20
```

为与 Scatter 对照配置保持一致，本例使用 1、2、4、5 个 worker。
实测 CPU Push Scatter 在 8 个 AICPU worker 时存在问题，暂不推荐 Scatter 使用该配置。

Runtime 统一定位已安装的 AICPU 包；脚本不再接受 `--kernel-json`。
每轮重新生成源数据、输入索引、偏移和输出行号；先完成 BatchPut，再执行 BatchGet，
逐字节检查整个输出，包括未写入的行和间隔；还在 NPU 上执行转换和加法，检查后续算子读取结果。
预检覆盖两种 Python 重载、完整/部分/空前缀，以及异步 BatchGet 后同 stream 的 NPU 消费者。
源和输出 Tensor 的注册地址持续有效到 Runtime 关闭；每轮释放 AccessTable 和 key 后重新写入，
不依赖上一轮数据或远端地址保持不变。设置 `--active-percent 75` 可测试前 75% 的请求。

上例应输出 4 条 `AICPU_BATCH_GET_PASS mode=gather_read`。
改用 `--output-row-step 1` 检查相邻输出行；增加测量轮次可做性能复测。
多候选验证可追加 `--npu-eids "实际EID1,实际EID2"`。若要检查失败回退，第一项应是
格式合法但对当前连接不可用的候选，后面放已确认可用的候选，并检查最终选中 EID 的日志。

每个 worker 配置的通过日志包含 mean、p50、p95、p99（µs，小数点后 1 位），以及 mean、p50、p99
耗时对应的有效载荷 GB/s（小数点后 3 位）。`GBps` 保留为 `mean_GBps` 的兼容字段。
计时覆盖 Python `batch_get(..., synchronize=True)` 调用至完成，包含 Host/AICPU/CPU 和同步开销；
输入准备、BatchPut、AccessTable 创建与上传、输出下载和正确性检查均在计时之外。
正常带宽统计不启用 profile。需要定位阶段耗时时，在同一命令末尾加 `--profile-rounds 100`：
脚本会在正常测量后另跑 100 轮采样，打印平均阶段耗时，不逐轮刷日志。

Python 也可直接获取单次采样：

```python
profile = runtime.batch_get(device_table, indices, offsets, miss_count, output_indices, output,
                            synchronize=True, profile=True)
print(profile["host"])
print(profile["workers"])
```

`profile` 默认关闭，保持原来的返回值 `None`；开启时仅支持同步 AICPU 调用，返回字典。
关闭时不读取新增的阶段时钟，也不分配或回传 profile 缓冲区。开启时额外采集时间和回传结果，
所以用正常测量轮次报告带宽，用独立的 profile 轮次定位耗时。

| 输出 | 含义 |
| --- | --- |
| Python `binding_prepare_us` / `native_call_us` | 绑定层准备（Tensor 信息、参数检查、stream 解析和 profile 对象分配）/ 原生 Runtime 调用；合计为 `binding_total_us` |
| Python `python_other_us` | 外部 Python 计时减去 `binding_total_us`，含绑定分派与 profile 字典转换 |
| Host | 准备、launch、状态及 profile D2H 入队、等待 stream、收尾；各项之和为 Host total |
| Device | 最早 worker 进入至最后 worker 主体退出，使用同一设备时钟；不含最后的 profile 导出 |
| Worker | 相对进入/退出、总时长、清单构建、源清单 WRITE、通知 CPU、流水 READ、最终 ACK |
| Within request | 清单交给 URMA DMA 前的缓存维护；已包含在请求准备中 |
| Within READ | 工作区准备、WR/SGL 构建、等待就绪前缀、provider 提交、最后 CQE 等待；已包含在 READ 中 |

各 worker 互相重叠，不能把它们的阶段最大值相加为端到端时间。
`ready_wait` 包含与 CPU gather 重叠的等待，并非 CPU gather 本身的计时。
provider 提交包含编码、写 SQ 和 doorbell，不能单独当作写 SQ 耗时。
Host wait 包含排队的设备执行和 D2H；Host 与设备的绝对时间戳不相减。

## 全量性能扫描

按前文完成构建和安装并保持 CPU 服务运行，在 NPU 终端加载 CANN 环境后执行：

```bash
./tests/run_aicpu_gather_read_sweep.sh "$PWD/build-npu" \
  --device-id 7 --peer 127.0.0.1:28990
```

Shell 脚本循环调用
[benchmark_gather_read.py](../access_operator/demo/aicpu_batch_get/python/benchmark_gather_read.py)，
通过 `NpuRuntime.batch_get` 测量。
默认扫描 252 组：

| 参数 | 扫描值 |
| --- | --- |
| token_bytes | 128、256、512、656、1024、2048、4096 B |
| miss_count | 32、64、128、256、512、1024、2048、4096、8192 |
| workers | 1、2、4、5 |

每组预热 10 轮、测量 100 轮，均开启 profile。主指标使用算子内部的 wall time：
从最早进入的 AICPU worker 到最晚退出的 worker，
即 `max(exit_ns) - min(enter_ns)`，包含算子内的 profile 打点开销。
Python 绑定、Host launch、Host 同步返回和 profile D2H 回传不计入；
数据和请求准备、BatchPut、建表、输出校验、预检及预热轮次也不进入主指标。
终端和 CSV 同时记录 mean、p50、p99 算子耗时及对应带宽，
`metric=kernel_wall`：
`GBps = token_bytes × miss_count / 对应耗时(µs) / 1000`。
`mean_GBps` 使用平均耗时计算；`p99_GBps` 对应 P99 耗时，是尾延迟对应的较低带宽，
不是逐轮带宽的第 99 百分位。分位耗时沿用按排序位置线性插值的计算方式。
辅助阶段耗时继续使用算子内部 profile，每轮取 worker 最大耗时，再对测量轮次求均值。

默认通信 DDR 预算为 100 GiB，包含源数据池和 GatherRead 的 staging、描述符、控制区。
按当前 token 大小和每块 token 数计算源块数量，先扣除按 1..8 worker 最大需求预留的工作区，
再按完整块向下取整。同一 token 大小下，不同 worker 使用相同的源地址池。
每块默认 128 个 token，数据和地址表初始化一次。
每轮有放回随机选择源块和块内 token，输出随机选择互不重复的 HBM 行，没有固定隔行保护区。
输入数组和输出行数为 `max(32768, miss_count)`，每轮校验整个输出和未写入行。
准备数据、BatchPut、生成请求和结果校验在计时之外。

缩小扫描范围和源池时，设置三个列表并传入 `--table-capacity`：

```bash
KVAF_AICPU_TOKEN_BYTES="656" \
KVAF_AICPU_MISS_COUNTS="32 4096" \
KVAF_AICPU_WORKERS="1 2 4" \
./tests/run_aicpu_gather_read_sweep.sh "$PWD/build-npu" \
  --device-id 7 --peer 127.0.0.1:28990 \
  --table-capacity 4096 --warmup 3 --iterations 20
```

`--table-capacity` 可显式指定 `1..INT32_MAX` 个源块，允许超过默认预算，实际分配取决于对端可用 DDR。
`--tokens-per-block` 控制每块 token 数。
`miss_count` 只决定本轮从源池读取多少个 token，不决定源池分配大小。
每组日志打印源池 GiB、工作区预算 MiB 和默认 DDR 预算 GiB。
CPU 线程预算和外部 CPU/NUMA 限制在同一次扫描中保持一致；SGL 6、每批 32 条 WR、128 KiB 流水前缀保持当前实现配置。

结果只有每组 `.log` 和一个 `summary.csv`，默认保存在 `reports/aicpu-gather-read/<时间戳>`；
可用 `KVAF_AICPU_SWEEP_LOG_DIR` 指定一个新目录。任一组失败后停止，已完成结果保留。
终端按现有 profile 的执行顺序显示每组配置的一份汇总，省略 worker 明细、缓存细项、计数和 Host/Python 杂项：

- 准备 CPU 读取请求（地址查表、填写清单并交给 DMA）、发送地址清单、通知 CPU。
- 流水 READ 总时间，以及其中的 WR/SGL 构建、等待 CPU 就绪前缀、提交 READ、等待 READ CQE。

上述阶段直接使用现有打点，每轮取各 worker 的最大耗时，再对测量轮次求均值。
请求准备包含地址查表、填写地址/长度清单及发送前的清单缓存维护；READ 下的子项包含在 READ 总时间内。
阶段最大值可能来自不同 worker，且存在嵌套和重叠，不能相加为算子时间。

CSV 每组配置一行，使用英文表头，时间单位为微秒，阶段列为均值，算子耗时包含 mean、p50、p99：

| 表头 | 含义 |
| --- | --- |
| source_mode | `table` 为查表输入，`direct` 为本轮完整源地址输入 |
| token_bytes / miss_count / workers | 测试配置 |
| metric | `kernel_wall`，最早 worker 进入至最晚 worker 退出 |
| mean_us / mean_GBps | 平均算子耗时及对应的有效载荷带宽 |
| p50_us / p50_GBps | 算子耗时中位数及对应的有效载荷带宽 |
| p99_us / p99_GBps | 算子 P99 耗时及对应的有效载荷带宽 |
| lookup_table_us | 按索引和偏移计算 CPU 源地址，填写清单，并在交给 URMA DMA 前清理清单缓存 |
| prepare_request_us | 裸地址模式下替代 `lookup_table_us`：顺序读取源地址、填写清单并清理清单缓存 |
| address_send_us | AICPU 将地址/长度清单 WRITE 到 CPU DDR 并等完成 |
| notify_cpu_us | WRITE 清单指针和请求编号，通知 CPU 开始 gather |
| read_total_us | 从 staging READ 到输出 HBM 的整个流水阶段 |
| build_wqe_us | 构建 URMA READ 请求及目标分散地址 |
| cpu_gather_wait_us | 等待 CPU 完成当前需要的 staging 前缀 |
| post_us | provider 编码、SQ 写入及 doorbell |
| cq_wait_us | 等待已提交 READ 完成 |

`build_wqe_us`、`cpu_gather_wait_us`、`post_us` 和 `cq_wait_us` 已经包含在 `read_total_us` 中。
这些是内部阶段均值，不与算子总耗时统计相加。
耗时保留 1 位小数，带宽为十进制 GB/s，保留 3 位小数。上述 8 个阶段字段表示均值（微秒）；
`mean_us`、`p50_us`、`p99_us` 分别表示算子内平均、P50、P99 耗时。
`lookup_table_us` 沿用请求准备阶段打点，包含查表、填清单和清单缓存维护；
`cpu_gather_wait_us` 是 AICPU 等待就绪前缀的时间，不是 CPU gather 的独立执行耗时。

当前 BatchGet 输入是地址表、索引和块内偏移，AICPU 计算 `addresses[indices[i]] + offsets[i]` 后，
把该地址及 token 长度写入 CPU 可读的清单。CPU 依次按清单 gather 到 staging。
这一步只准备请求元数据，不搬运实际 payload。地址表、索引、偏移、输出行号和 miss_count
遵循 CANN 输入 Tensor 的交接方式，AICPU 直接读取，不再额外刷新地址表或逐项刷新输入。
输入内容可以每轮更新，不依赖上一轮内容不变。

原 `python/test_batch_get.py` 继续用于逐轮改变源数据、保护行和异步调用的正确性测试。

## 执行和资源约定

1..8 个 AICPU worker 共用一对 TP，每个 worker 有独立数据 Jetty/CQ 和控制 Jetty/CQ。
CPU 侧每条通道也各有独立 Jetty/RQ/CQ。CPU 与 AICPU 共用端点枚举、队列创建和 TP/Jetty 扩展代码；
AICPU 进程内的 liburma 动态加载与会话由 AICPU 自己维护。

每个 worker 负责有效前缀中的一个连续区间，直接按顺序构建源清单和 READ。
CPU 直接引用收到的源清单，使用到本轮拷贝结束、发布 ACK 为止，不再逐条复制清单或检查源地址范围。
BatchGet 在描述头中提供固定片段长度 `span_bytes`（例如 656 B）；CPU 用
`staging_offset / span_bytes` 和 `staging_offset % span_bytes` 定位源片段及片段内偏移，
不再扫描清单生成累计偏移表。相邻源地址在当前拷贝分块内合并成一次 memcpy；零散地址仍按片段拷贝。
旧的变长清单使用 `span_bytes=0`，仍按长度构建偏移表。清单头保持 48 B，进度字段位置保持不变。
启用固定长度描述头的版本需要同时更新 CPU 服务与 AICPU 包，并重启 CPU 服务。
单 worker 直接使用编号 0；多 worker 从 AICPU 进程内的循环编号器各领一个编号。
每次 launch 的 N 个实例恰好覆盖全部 N 个编号；上一轮结束后才允许复用资源。
Host 每轮直接提交算子，不再分配 HBM 编号缓冲或提交清零任务。
描述头、源清单、command、notify、ACK、ready_bytes 和 CPU gather 处理对象均按 worker 独立。
CPU 服务的 `--gather-threads` 是全部 worker 的总预算，须不小于 AICPU worker 数；
预算在 worker 之间均分，余数从 worker 0 开始分配。每个 worker 每完成 128 KiB 连续前缀即可开始 READ。

每次最多 65536 项；token 大小由构造参数指定，最大总载荷须能用 uint32 表示。
Runtime 在用户指定 DDR 数据容量之外按 worker 数预留 staging、源描述符和控制区，
每个 staging 区间可容纳 `ceil(65536 / worker_count)` 个 token，并单独对齐到 64 字节。
这些空间不进入 KV slot 分配。HBM 仅保留发给 CPU 的源描述符和控制 scratch，输出 Tensor 无需额外尾部空间。
READ 使用 SGL 6、每次提交 32 条 WR；每波最多 4096 条 WR，只请求最后一条的有序 CQE。
WR/SGL 工作区按本轮请求的上界增长，完成后复用容量；每轮仍重新填写全部有效请求。
会话用独立数组保存数据队列和控制队列，worker 0 与其他 worker 使用相同的存储和访问方式。
AICPU 只将输出地址交给 URMA，不直接读写输出 payload，因此 READ 前后不再逐段清理输出的 AICPU 缓存。
GatherRead 只在以下 kernel 内部 URMA DMA 交接处保留缓存维护：

| 位置 | 写入方 → 读取方 | 保留理由 |
| --- | --- | --- |
| 非空源清单发送前 | AICPU → URMA WRITE DMA | 清单刚由 AICPU 填写，DMA 随即在同一 kernel 内读取其 HBM 内容 |
| 通知发送前 | AICPU → URMA WRITE DMA | 发布刚写入的请求编号和描述符指针 |
| 进度 READ 完成后 | URMA READ DMA → AICPU | DMA 覆盖复用的 scratch，AICPU 在同一 kernel 内读取新进度 |
| ACK READ 完成后 | URMA READ DMA → AICPU | DMA 覆盖 ACK 槽，AICPU 在同一 kernel 内判断完成状态 |

这些交接不经过 kernel 完成边界，CQ 表示传输完成；它本身不构成 CANN 对本地 AICPU 缓存的交接。
已删除输入 Tensor、miss_count、status 和 profile 回传前的手工刷新。
输入在 kernel 启动前就绪，status/profile 由同一 stream 上排在 kernel 之后的 D2H 回传，
与现有 UMDK 控制 kernel 和 CPU-push kernel 的处理一致。空请求不发送清单，也不执行清单刷新。
`input_cache_ns` 的 ABI 槽位保留为零；不再执行该阶段或在测试输出中展示它。
每个 worker 的 scratch 独占一条 64 B 缓存行：通知发送前清理一次，此后 AICPU 只读取查询结果，
不再在每次 ready/ACK READ 前重复清理；收到 CQE 后仍清理再取值，避免读到旧缓存。
不清零 scratch 中的 ACK 槽，查询完成后直接使用远端覆盖的值。
单个不超过 64 KiB 的控制传输直接填写一个 WR/两端 SGE，保留在队列对象中至完成或队列销毁，
省去通用分段构建及 vector 操作；清单大于 64 KiB 和多段通知仍走通用路径。
连续性、设备、元素宽度、长度以及队列完成/错误检查仍在相应入口执行。

BatchPut 同步完成；BatchGet 默认只 enqueue，`synchronize=True` 等待完成并读取错误状态。
内部 workspace 在下一次操作或 Shutdown 前排空；跨 stream 依赖由调用方负责。
UMDK 控制/Put 的启动或完成处理失败后，会话拒绝后续 Get/Put；应关闭并重新初始化 Runtime。
Shutdown 会先等待尚未确认完成的控制/Put 操作，再销毁通信资源。若仍无法确认完成，保留缓冲区并返回错误，
调用方需继续保留已注册的源/输出 Tensor 和对应 stream。
调用方须保留元数据 Tensor 至执行结束，已注册的源/输出 Tensor 至 Shutdown 前保持有效。
同一 AICPU 进程只支持一个活动 UMDK 会话。定长 BatchGet 可使用 Graph capture/replay，
变长 Get 使用 eager。

本地验证使用 ACL/provider 替身；本分支的 NPU 兼容性与性能需要服务器验证。

## 实现位置

| 目录/文件 | 职责 |
| --- | --- |
| `access_operator/src/aicpu_access_operator.cc` | Runtime 适配、Get/Put 共享会话和跨操作同步 |
| `access_operator/demo/aicpu_batch_get/host/` | BatchGet workspace、参数和 kernel 提交 |
| `access_operator/demo/aicpu_batch_get/kernel/gather_read.cc` | 当前流水算法、READ WR/SGL 组装和调度 |
| `access_operator/demo/aicpu_batch_put/` | 原有同步 BatchPut 的 Host/设备实现 |
| `access_operator/include/aicpu_urma/` | Host 会话、算子加载、Host/设备控制 ABI、设备通信接口和缓存工具 |
| `access_operator/src/aicpu_urma/host/` | Host 侧会话组织和 kernel 加载 |
| `access_operator/src/aicpu_urma/kernel/session.cc` | AICPU 加载 liburma、创建/连接队列、注册内存和资源释放 |
| `access_operator/src/aicpu_urma/kernel/transfer.cc` | READ/WRITE WR 构建、提交和 CQ 完成处理 |
| `access_operator/src/aicpu_urma/kernel/control_kernel.cc` | Host 控制命令的设备入口和分发 |
| `access_operator/src/aicpu_urma/package/` | 算子 JSON、UMDK 库打包和安装脚本 |

BatchGet 还提供 `cpu_push_scatter` 入口，通过 `aicpu_batch_get_mode` 在 Runtime 构造时选择；
两条路径使用相同的输入前缀和输出地址语义。
两个 demo 均按 `include/host/kernel` 分层，共用一个设备包。Gather 与 Put 共用 UMDK
会话；Scatter Get 使用独立的 Host HCCP 通道，配套 Put 仍使用 UMDK，会话生命周期分别管理。
