# Python Bindings

本目录是 KVAF C++ 核心与 Python 之间的可选绑定层，使用 Pybind11 构建 `_kvaf` 原生扩展。

`./build.sh npu` 默认将 AIV URMA、UBmem 和 AICPU Gather/Scatter 构建进同一个
`build-npu/python/kvaf` 包，并自动安装 AICPU 设备包。运行时按 `transport` 和
`aicpu_batch_get_mode` 选择后端。`./build.sh npu --with-roce` 在同一份包中加入 Host RoCE。
仅需 AIV/UBmem 时使用 `--without-aicpu`。

`include/` 存放 Binding 内部共享头，`src/` 存放扩展实现；Python 包与构建后导入校验脚本保留在本目录。

当前 Binding 用于验证以下链路：

```text
C++ 编译 → Python 原生扩展 → Python 导入
```

CPU 构建提供进程内 Mock Runtime。启用 `KVAF_ENABLE_AIV_BATCH_GET=ON` 时，额外提供
`NpuRuntime` 与 `AclGraph`：后者是 Python-owned 的 ACL Runtime Graph 薄封装，直接
暴露 capture / replay / synchronize / destroy 生命周期，用于 Python 集成测试或上层
Adaptor 的图编排；它不保存 KVAF 请求、Tensor 或 Operator 状态。

`AclGraph.copy_host_to_device_async(destination, destination_bytes, source, stream)` 是图
回放前的原生 ACL H2D 输入更新：调用方在已 capture 的同一 stream 上，把 host staging
buffer 写入地址稳定的 NPU tensor，再调用 `replay`。`source` 的所有权仍属于 Python，必须
至少保持到同一 stream 的 `synchronize` 返回。该方法不记录 Tensor、不会分配 buffer，也不
属于 Runtime / AccessOperator 生命周期。

`NpuRuntime.access_table_view(handle, device="npu")` 返回直接可用的
`DeviceAccessTable`，其中保存 NPU `addresses` / `valid` Tensor；
`NpuRuntime.prepare_access_table` 同时接受 Python key 序列或一维、连续的 CPU
`torch.int64` Tensor；大表应使用后者，避免 Python 逐元素转换。
`NpuRuntime.batch_get(device_access_table, indices, offsets, miss_count,
output_indices, output, stream=None, synchronize=False)` 直接接收 NPU Tensor，也支持
`batch_get(addresses, valid, indices, offsets, miss_count, output_indices, output, ...)`
重载，以使用调用方持有的设备表 Tensor。它不暴露 data pointer、字节数、
output 行字节数或 AIV 的内部 status/queue buffer；output 行字节数由 output Tensor
第 0 维之后的连续元素推导，并必须与配置的 `batch_get_token_bytes`
一致。`miss_count` 必须是单元素 `torch.int32` NPU Tensor，仅请求数组的
`[0, miss_count)` 前缀参与搬运。

`NpuRuntime(batch_get_kernel_object_path="", batch_get_token_bytes,
batch_get_tokens_per_block, device_id=0, npu_core_count=2,
batch_put_kernel_object_path="", jettys_per_core=2, npu_eids=[],
adaptive_ub_device=False, adaptive_ub_miss_count=2048, peer_ub_device="",
adaptive_peer_ub_devices=[], batch_get_max_inflight_total=2048,
transport="urma", *, aicpu_batch_get_mode="", allocation_mode="append_only",
rdma_device="", rdma_port=1, gid_index=-1, roce_cache_hbm=False)`
要求显式传入单 token KV
字节数和每个 KV block 中的 token 数，两个参数均无默认值；
每个 AccessTable entry 大小为两者乘积。

`transport="urma"`、`aicpu_batch_get_mode=""` 使用 AIV Get/Put；
显式指定 `gather_read`、`direct` 或 `cpu_push_scatter` 使用 AICPU Get 及配套 AICPU Put。
`direct` 通过 `batch_get_ranges` 从源 DDR 直接读取，省去 CPU gather 和远端 staging。
`transport="ubmem"` 要求 mode 为空；`gather_read_direct` 不对外开放。
AICPU 包由 Runtime 从 CANN 安装目录自动定位，删除了公开 JSON 路径参数。
AICPU 模式支持 `npu_eids` 候选列表，按顺序尝试并选用一个 EID，
不指定时自动发现；AIV 的多 EID 条带语义不变。
保留原有参数直到 `transport` 的位置参数调用方式；新增的 `aicpu_batch_get_mode`
仅接受关键字传参。新代码建议使用关键字明确各项配置。

`transport` 默认使用 URMA；传入 `transport="ubmem"` 使用 UBmem。UBmem 的 CPU
内存分配依赖 Ascend HAL 与驱动；CPU 服务根据分配请求选择后端，无需指定协议。

`jettys_per_core` 配置 BatchGet 每个 AIV core 使用的 Jetty 数量，可选 1 到 64 个独立
Jetty。BatchPut 保持原有实现：该值为 1 或 2 时使用相同数量，BatchGet 配置为 3 到
64 时 BatchPut 仍使用 2 个。
`batch_get_max_inflight_total` 是单次 BatchGet 所有 AIV 核的总请求预算，默认
2048；0 使用整批提交基线，非零值须至少为 `2 * npu_core_count`。大请求采用
双组交叠提交，预算变化需新建 Runtime/graph，详见
[在途控制](../docs/batch_get_inflight_control.md)。
远程 CPU DDR 只增加 `runtime.link_to("CPU_IP:port")`，必须在 `initialize` 前调用。
`npu_eids=[]` 时 EID、UMDK device 与候选 RMA 验证由 C++ Runtime 自动完成；
显式传入多个 32 位十六进制 EID 时，Runtime 为每个 EID 创建独立
BatchGet 路径，并把 core/Jetty worker 轮转分配到这些路径。BatchPut
保持原有单 EID 实现，使用列表第一项。该列表是严格配置，不会静默回退。
`batch_put(keys, packed_input, input_offsets, lengths, stream=None)` 接收 caller-owned
NPU packed input 和每条 block 的 CPU 整数 metadata；同步写入完成后才返回。未传
BatchPut kernel 时，该方法保留 ACL D2H mock，便于只验证 BatchGet 的构建。

RoCE 可选使用显式 HBM 注册句柄，避免每次 `batch_put/get` 调用都创建 MR：

```python
source_region = runtime.register_hbm(source_tensor)
output_region = runtime.register_hbm(output_tensor)

runtime.batch_put(keys, source_tensor, input_offsets, lengths,
                  hbm_region=source_region)
runtime.batch_get(device_table, indices, offsets, miss_count, output_indices,
                  output_tensor, hbm_region=output_region)

runtime.unregister_hbm(source_region)
runtime.unregister_hbm(output_region)
```

`register_hbm()` 必须在 Runtime 初始化后调用，注册 Tensor 的完整 NPU `untyped_storage()`；该 storage 及其底层地址在注销前必须保持有效、稳定。每次传输仍只读写由 offsets/lengths 或 BatchGet 请求决定的范围。句柄只适用于创建它的 Runtime、NPU device 和 RoCE session。`unregister_hbm()` 会阻止新请求，并等待正在进行的 RoCE 访问完成后注销 MR。Runtime shutdown 会关闭剩余句柄。此 API 当前只支持 `transport="roce"`；不传 `hbm_region` 时保留原有自动注册/缓存路径。

`AclGraph` 与 `NpuRuntime.batch_get` 可接收调用方持有的 `torch.npu.Stream`；后者省略
stream 时使用 `torch.npu.current_stream()`。KVAF 不创建、不保存或销毁调用方的 stream；
图 capture、replay 和生命周期仍由上层框架负责。同一 stream 上的后续 Torch/ACL 操作
自然按序；跨 stream 依赖由调用方建立。

Binding 不负责 vLLM 适配。后续只在 Runtime、Meta Manager 和 KV Access Operator 的 C++ 接口稳定后，将需要暴露的类和方法注册到 Python。

CacheOS-vLLM Adaptor 属于 vLLM 侧实现，不放在本目录。

`adaptive_ub_device=True` 在启动时进行 BatchGet 标定，token 大小沿用
`batch_get_token_bytes`，请求数由 `adaptive_ub_miss_count` 指定，并为当前 Runtime
固定最佳组合。K 端未指定设备时，性能脚本从 `KVAF_ADAPTIVE_UB_DEVICES` 中筛选；
K 端指定单个 `--ub-device` 时走原生路径。`peer_ub_device="NAME"` 用于跨进程复用
选择结果且不重新标定。默认关闭；用法与协议升级要求见
[Runtime 启动选优说明](../runtime/README.md#可选启动-ub-device-选优)。
