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

### 预先汇聚数据对照（Gather）

`--backend gather_read --gather-data-mode prepared` 在计时前的正确性预检中真正汇聚一次，
随后复用每个 lane 的 staging 快照。计时阶段仍执行地址/通知、ready 查询、数据 READ 和 ACK
协议，CPU 不再读源数据或改写 staging；校验仍使用真实 token 内容和输出行映射。
CPU 服务不需要额外启动参数，但须重编 CPU 服务、NPU Host/Python 和 AICPU 设备包，
重新安装设备包并重启进程。旧 CPU 服务拒绝新描述符；旧设备包缺少模式标记时检查报错。

准备模式自动启用 `--fixed-request-plan`：预检、全部图节点和后续回放共用同一请求计划。
普通模式默认仍为逐节点生成计划。做对照时，普通模式也加 `--fixed-request-plan`，
保持源/输出地址、随机种子、worker、Jetty、页模式及 profiling 开关相同：

```bash
for mode in live prepared; do
  ./tests/run_remote_cpu_batch_get_multicard_perf.sh "$PWD/build-npu" \
    --backend gather_read --devices 6 7 --peer 141.62.38.71:21110 \
    --requests 8192 --token-bytes 656 --table-capacity 8192 \
    --tokens-per-block 128 --aicpu-workers 6 --jettys-per-worker 1 \
    --graph-calls 256 --warmup 3 --seconds 5 \
    --fixed-request-plan --gather-data-mode "$mode" \
    --output "reports/gather-$mode"
done
```

`config.json`、设备结果、CSV 和报告记录数据模式及固定计划设置。无需打开 profile 即可对比带宽；
若要定界，两组都添加 `--kernel-profile`，CPU 服务两组均开启 `KVAF_GATHER_PROFILE=1`。
准备模式的稳态 CPU 样本应为 `prepared_data=1 prepared_reuse=1`，
`source_copy_max_ns=0 memcpy_calls=0`。默认保留条数不变，没有新增逐请求打印。

此模式仅用于诊断，要求源数据、请求计划和请求数保持不变；目前脚本限 `miss-count <= 65536`、
`gather-ddr-bytes=0`，不支持会改变请求形状的 `--multi-graph-check`。
内核拒绝跨窗口复用，CPU 拒绝改变 staging 地址、行数或 token 大小。
快照不会跟随后续源数据更新，也不扫描后续完整源地址清单。相同形状下修改输入地址不属于此模式的契约。

结果表示固定、可复用 staging 数据下，去掉逐请求 CPU 汇聚后的性能，仍包含控制、提交和完成开销，
不能当作网络裸带宽。ready 提前到达还会改变查询次数及地址流水，因此两组时延差不是纯 memcpy 时间；
固定工作集也可能改变缓存行为，应与原来的逐节点计划结果分别比较。

### 目标 SGE 合并对照（AICPU Gather）

`--gather-dst-sge-mode token|coalesced` 控制一条 READ 内的目标描述符：

| 模式 | 连续输出、656 B/token 时的一条完整 READ |
| --- | --- |
| `token`（默认） | 6 个目标 SGE，各 656 B |
| `coalesced` | 1 个目标 SGE，3936 B |

两组每条 READ 仍处理最多 6 个 token，CPU staging 源范围、READ 字节数、WR 数、批量提交大小和
wave 策略保持一致；尾部按实际 token 数处理。合并仅发生在一条 READ 内，不跨 WR。
目标地址不连续时保留对应分段；混合布局只合并其中相邻且顺序一致的段，不改变输出映射。
此选项与仅用于 AIV Gather 的 `--gather-sgl-size` 不同，后者会改变每 READ 的 token 数。

建议先用 prepared 排除逐请求 CPU 汇聚，并固定 worker 数（例如两组均为 2）、
`--output-access-pattern contiguous --no-sort-input-indices`，确保目标确实相邻：

```bash
for mode in token coalesced; do
  ./tests/run_remote_cpu_batch_get_multicard_perf.sh "$PWD/build-npu" \
    --backend gather_read --devices 6 7 --peer 141.62.38.71:21110 \
    --requests 8192 --token-bytes 656 --table-capacity 8192 --tokens-per-block 128 \
    --aicpu-workers 2 --jettys-per-worker 1 --graph-calls 256 --seconds 5 \
    --gather-data-mode prepared --fixed-request-plan \
    --output-access-pattern contiguous --no-sort-input-indices \
    --gather-dst-sge-mode "$mode" --kernel-profile \
    --output "reports/gather-sges-$mode"
done
```

重编 NPU Host/Python 和 AICPU 设备包，重新安装设备包并重启客户端。CPU 服务无新增参数，
使用 prepared 时仍需具备上一节的快照支持。设备状态/控制仍为 128 B，worker profile 仍为 192 B；
Host 检查合并模式标记，旧设备包不能静默忽略此选项。

配置、设备结果、CSV 和报告记录 `gather_dst_sge_mode`。开启 profile 后，末节点 `snapshot` 的
`stages.read_sges` 是该次 Get 每个 lane 实际构建的目标 SGE 总数，
`read_wqes` 是数据 READ 数；对应快照 CSV 包含 `read_sges_mean` 和 `sges_per_read`。
连续输出时，`read_sges/read_wqes` 在 token 模式接近 6（尾部可能不足 6），合并模式为 1。
单卡详细输出另有 `sges_per_read`。此计数不写入历史 `gather_trace/linked_samples`，
不要将末节点的计数当成全部采样请求的统计。默认日志条数不变。

先比较同配置的带宽和 Get 时延，再检查 `wr_build_us`、`post_us`、`cq_wait_us`。
合并路径保留原来的 token 描述符构建，再做相邻段压缩；因此比较包含软件合并检查、
驱动处理和设备目标写入的综合影响，不能仅凭带宽提升就断言瓶颈在硬件 scatter。
准备模式与 live 模式均支持此选项；两组的 profiling 开关应保持一致。

### CPU/NPU 联动采集（Gather）

`--backend gather_read --kernel-profile` 还会在 `device_N.profile.json` 中生成
`linked_samples` 和 `linked_sampling`。此数据来自共享的、有界 AICPU trace 缓冲，覆盖
多次 Get 和内部分窗；末节点 `snapshot` 仍作为辅助诊断保留。

两端使用完全相同的关联键：

```text
(CPU epoch, CPU region, CPU session, CPU control_address, lane, wire sequence)
```

epoch/region 区分 CPU 服务生命周期和缓存池，避免不同卡或不同阶段复用 session ID、
地址时误配。CPU 和 AICPU 每 16 个 wire 请求选一个候选，以相同的确定性哈希优先级保留每 lane 最多
64 条记录，避免仅保留运行初期或末尾。默认 6 个 lane、每 lane 1 个 CPU 线程时，每个
Runtime 的 CPU profile 日志最多约 774 行（含请求、线程和缓冲汇总）。NPU 从预热完成时的 launch/请求序号建立水位，
通过图节点数恢复每条样本所属的 replay 和节点；只导出整轮回放都位于公共测量窗口
中间 80% 区间的样本。回放循环仅增加本机时间边界记录，不执行设备 profile 回读。
没有稳定区间样本时明确报错，可增加 `--seconds` 或减少 `--graph-calls`。

需要用同一版本重编 **CPU 服务、NPU Host/Python 和 AICPU 设备包**，并重启进程。
状态和执行控制结构的 stride 保持不变，但新字段需配套更新；旧包缺少关联信息时会报错。
CPU 服务启动时独立启用：

```bash
KVAF_GATHER_PROFILE=1 ./build-cpu/runtime/kvaf_cpu_service \
  --listen 0.0.0.0 --port 21110 --gather-threads 6 --gather-mode active \
  > cpu-gather.log 2>&1
```

CPU 数据在会话释放时输出 `CPU_GATHER_PROFILE` 和 `CPU_GATHER_THREAD_PROFILE`，
需等待 NPU Runtime 正常 shutdown 后收集。`CPU_GATHER_PROFILE_BUFFER` 中的 `dropped`
是有界采样未保留的候选数；NPU 的 `unretained_timed_samples` 单独统计测量区间内的候选损失。
这些计数用于判断样本覆盖，未保留的请求仍然正常执行。

将同次运行的 CPU 日志放到 NPU 结果主机，按键合并：

```bash
python tests/python/join_gather_profiles.py \
  --cpu cpu-gather.log --npu reports/gather-profile-6-7 \
  --output reports/gather-linked-6-7
```

- `joined.csv`：一行是同一个 wire 窗口，包含 CPU 拷贝/地址等待/线程协调及 NPU 查询/提交/CQ 等待。
- `joined.json`：完整配对数据、CPU helper 线程信息和 coverage；保留设备、阶段、replay 和图节点标识。

工具校验请求 ID、数据量、CPU 完成状态和线程记录完整性。缺失或不一致的样本计入 coverage，
返回非零状态；重复关联键明确报错，不拼接或推测匹配。全部保留样本匹配成功不代表记录了
全部 Get，请同时查看采样数量和候选损失。两端绝对时间戳不对齐，合并只比较各自的持续时间。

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
