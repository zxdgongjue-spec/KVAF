# BatchGet 多卡带宽测试

多卡入口支持 `aiv`、`ubmem`、`gather_read`、`cpu_push_scatter`、`aiv_gather` 和 `aiv_scatter`。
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

## 双卡 3 核 × 2 Jetty，按核绑定 CPU FE

在远端 URMA AIV Direct Get 场景，`--peer-ub-device` 指定 CPU FE 的顺序，
`--device-core-fe-map DEVICE=FE,FE,FE` 给指定卡的核 0、1、2 分别选择 FE 下标。
下标从 0 开始，同一核的两个 Jetty 使用同一个 FE。将下面的 `CPU_HOST:21111`
换成远端 CPU service 地址，`E2,E3,E4` 换成服务端公布的三个 UB 设备名，顺序与图一致。

```bash
bash tests/run_remote_cpu_batch_get_multicard_perf.sh build-npu \
  --backend aiv --peer CPU_HOST:21111 --devices 0 1 \
  --aiv-cores 3 --jettys-per-core 2 --peer-ub-device E2,E3,E4 \
  --device-core-fe-map 0=0,0,1 --device-core-fe-map 1=2,2,1 \
  --output reports/two-card-core-fe
```

| 设备 | 核 0（Jetty 0、1） | 核 1（Jetty 0、1） | 核 2（Jetty 0、1） |
|---|---|---|---|
| 0 | E2 | E2 | E3 |
| 1 | E4 | E4 | E3 |

卡号与 `--devices` 中的设备 ID 对应，独跑和并发共用映射。未指定映射的卡沿用轮询。
测轮询基线时，删去两个 `--device-core-fe-map` 参数，保留相同 FE 列表和负载，并更换输出目录。
在 `concurrent/device_0.log` 和 `concurrent/device_1.log` 中用 `GET_FE_SELECTION` 确认
`algorithm=direct` 和 `active=3`。再将 `DIRECT_AIV_ENTITY_TEMPLATE_READY` 按 `entity_index` 排序，两张卡的 `eid_path`
应分别为 `0,0,0,0,1,1` 和 `2,2,2,2,1,1`，轮询基线均为 `0,1,2,0,1,2`。

## 每张卡使用不同的核数、Jetty 数或 CPU FE

下面的配置让卡 6 用 3 核、每核 2 个 Jetty，按核走 E2、E2、E3；
卡 7 用 4 核、每核 1 个 Jetty，按核走 E4、E4、E4、E3。
把 `CPU_HOST` 和示例 UB 设备名换成服务端实际值。

```bash
bash tests/run_remote_cpu_batch_get_multicard_perf.sh build-npu \
  --backend aiv --devices 6 7 \
  --device-peer 6=CPU_HOST:21116 --device-peer 7=CPU_HOST:21117 \
  --device-aiv-cores 6=3 --device-aiv-cores 7=4 \
  --device-jettys-per-core 6=2 --device-jettys-per-core 7=1 \
  --device-peer-ub-device 6=E2,E3 --device-peer-ub-device 7=E3,E4 \
  --device-core-fe-map 6=0,0,1 --device-core-fe-map 7=1,1,1,0 \
  --output reports/per-device-resources
```

三个覆盖项均按设备 ID 生效，并在独跑和并发阶段共用。某张卡省略某项时，会沿用该项的全局参数或原有默认值。
例如 `--aiv-cores 2 4 --device-aiv-cores 6=3` 会运行两轮，卡 6 固定 3 核，其余卡依次用 2 核、4 核。
每卡的 `--device-core-fe-map` 按该卡的核数和 FE 列表顺序解释。显式指定列表时，列表长度决定该卡选用的 FE 数量。
使用按卡覆盖时，可在 `summary.csv` 和每轮 `report.md` 中核对各卡的资源配置。

`--device-aiv-cores` 适用于四个 AIV 后端，`--device-jettys-per-core` 适用于 `aiv` 和 `aiv_scatter`。
`--device-peer-ub-device` 沿用 URMA 后端原有的 UB 设备选择规则。

## 为每张卡指定 NPU EID

在 `--devices 6 7` 的 URMA 压测命令中加入这两项，将 `NPU_EID_6` 和 `NPU_EID_7` 分别设为对应卡的 32 位十六进制 EID（非零、无冒号）。

```bash
--device-npu-eids "6=${NPU_EID_6}" --device-npu-eids "7=${NPU_EID_7}"
```

独跑和并发阶段都按设备号选取 EID。`gather_read` 使用每卡列表的首项。
`aiv_gather` 和 `aiv_scatter` 每卡最多指定一个 NPU EID。未覆盖的卡沿用 `--npu-eids` 或 `KVAF_NPU_EIDS`。
均未指定时，本机 CPU service 优先使用该物理卡活动通道的 `pair_info.remote_eid`，缺失时取首个有效 CLOS EID。跨机使用首个有效 CLOS EID。
可在 `concurrent/device_6.log` 和 `concurrent/device_7.log` 中查看 `PEER_LINK_NPU_EID_DISCOVERED` 的 `source` 和 `eid`。

## 每张卡连接独立的 CPU service

使用可重复的 `--device-peer DEVICE=HOST:PORT` 按设备号指定服务，映射与 `--devices`
中的顺序无关。可以连接同一主机不同端口的服务，也可以连接不同 CPU 主机。
例如先在 CPU 主机分别启动两个服务进程：

```bash
./build-cpu/runtime/kvaf_cpu_service \
  --listen 0.0.0.0 --port 21111 \
  --gather-threads 8 --gather-mode active >cpu-service-21111.log 2>&1 &
./build-cpu/runtime/kvaf_cpu_service \
  --listen 0.0.0.0 --port 21112 \
  --gather-threads 8 --gather-mode active >cpu-service-21112.log 2>&1 &
```

在 NPU 端指定 device 1、2 各自的服务（将 `cpu-host` 替换为 CPU 主机地址）：

```bash
bash tests/run_remote_cpu_batch_get_multicard_perf.sh build-npu \
  --backend gather_read --devices 1 2 --aicpu-workers 5 \
  --device-peer 1=cpu-host:21111 --device-peer 2=cpu-host:21112 \
  --request-length 32768 --miss-count 4096 --table-capacity 4096 \
  --token-bytes 656 --tokens-per-block 128 \
  --warmup 10 --seconds 10 --output reports/multicard-per-service
```

未设置 `--device-peer` 的卡使用 `--peer`；省略 `--peer` 时沿用
`KVAF_CPU_SERVICE_ADDR`，再回退到 `127.0.0.1:28888`。例如
`--devices 1 2 3 --peer cpu-host:21111 --device-peer 3=cpu-host:21112`
让 1、2 卡共享服务，3 卡使用另一个服务。同一设备重复配置、配置未参与测试的设备，
以及无效的 `DEVICE=HOST:PORT` 都会在启动 worker 前报错。

六个后端在独跑、并发和并行度扫描时都使用同一份逐卡服务映射。
每个服务可独立配置线程数、内存页模式与外部 CPU/NUMA 亲和性，
设置方式见 [CPU service 说明](../runtime/README.md#cpu-runtime-服务与-npu-link)。
独立服务进程仍可能共享主机的 CPU、内存或链路资源；需要区分这些资源的竞争时，
应在启动服务时选择对应亲和性或主机。

## 持续 Graph 测量

每卡捕获一张 ACL 图，默认图内串行执行 256 个 Get。各 Get 使用独立的请求方案，
共用输出缓冲区。只有需要改变图大小时才传 `--graph-calls N`。
预热和测量都每轮回放一次、同步一次。测量前后按最后一个 Get 的请求检查对应输出行。
有效字节数为 `已完成的回放次数 × graph_calls × miss_count × token_bytes`，
带宽按实际测量时间计算。

在原多卡命令中加 `--kernel-profile` 并指定新的 `--output` 目录，可同时查看独跑和并发阶段每张卡的 kernel 结果。
`aiv_gather` 在多卡 Graph 中提供端到端吞吐，其 kernel profiling 需要使用单卡入口的 `--execution eager --get-timing sync-call`。
设备在录图前启用 profiling。每次正式回放同步完成后，worker 读取图中最后一个 Get 的 profile。
默认图中有 256 个 Get，每轮产生 1 个 kernel 样本。校验和预热回放不计入样本。
每个 Get 的耗时取最早 worker 开始至最晚 worker 结束。AIV 按 `--kernel-profile-clock-mhz` 将周期换算为时间，
默认 1000 MHz，可按设备实际频率设置。AICPU 直接使用设备纳秒时间戳。

`summary.csv` 中的 `concurrent_kernel_mean_GBps` 用采样 Get 的有效字节总和除以这些 Get 的设备耗时之和，
`concurrent_kernel_p50_GBps` 用一次 Get 的有效字节除以设备耗时 P50。`isolated_kernel_*` 给出对应独跑结果。
对于分窗执行的 `aiv_scatter`，kernel 带宽取最后一个窗口的有效字节和设备耗时，主机吞吐仍统计全部窗口。
带宽单位为十进制 GB/s。`aiv` 另有 `concurrent_kernel_max_core_p50_GBps`，每个样本先取各核自身耗时的最大值，
再取跨样本 P50 换算带宽，可与 peer-eid 的 `p50_GBps` 按相同定义对照。各卡的阶段耗时和 worker 明细见 `concurrent/device_<id>.log`；
AIV 的各核记录含 Jetty 轮询与等待数据。启用采样时，原 `concurrent_GBps` 的主机时间也包含每轮回读开销。

## 六种后端使用相同负载

| backend | 并行度参数 | 通信参数 |
|---|---|---|
| `aiv` | 本机 2 核，远端 A+K 4 核 | 本机每核 2 个 Jetty，远端每核 1 个，`--max-inflight-total 2048` |
| `ubmem` | `--aiv-cores 16` | 不使用 Jetty / READ 在途预算 |
| `gather_read` | `--aicpu-workers 5` | 使用算法自身的通信布局 |
| `cpu_push_scatter` | `--aicpu-workers 5` | 使用算法自身的通信布局 |
| `aiv_gather` | `--aiv-cores 1..8` 或自动 | 每核一条控制 Jetty 和一条数据 Jetty，可调 `--gather-sgl-size 1..6` |
| `aiv_scatter` | `--aiv-cores 1..8` 或自动 | 默认共享 Jetty 池，可按核设置 Jetty，总数最多 32 |

依次测试全部后端：

```bash
bash <<'BASH'
set -euo pipefail
report_root="reports/multicard-$(date +%Y%m%d-%H%M%S)"
for backend in aiv ubmem gather_read cpu_push_scatter aiv_gather aiv_scatter; do
  case "$backend" in
    aiv) resources=(--max-inflight-total 2048) ;;
    ubmem) resources=(--aiv-cores 16) ;;
    aiv_gather|aiv_scatter) resources=(--aiv-cores 4) ;;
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
| `run_remote_cpu_batch_get_multicard_perf.sh` | 持续回放一张 ACL 图，每次回放同步一次，按时间窗口计算独立/并发吞吐 | 默认关闭，`--kernel-profile` 采集每轮最后一个 Get 的阶段及 worker 明细 |

多卡控制器调用单卡入口的持续回放 worker；两者复用负载准备、建表和数据校验。
公共参数/校验在 `tests/python/utils/get_options.py`，图输入更新、捕获与租约释放在
`tests/python/utils/get_graph.py`。多卡协调 worker 位于 `utils/multicard.py`，
控制器只负责设备进程、起跑屏障、测量窗口、扫描和报告。

单卡入口支持动态输入校验；多卡入口固定各节点的请求，校验在测量窗口外。
单卡和多卡均默认使用 ACL Graph。`aiv_gather`、`aiv_scatter` 和 `cpu_push_scatter` 的 Graph 测试使用 ACL Graph。
其余后端的单卡测试可通过 `--graph-api torch` 切换图接口。
持续吞吐包含回放、等待及循环控制成本，与单卡 `scope=kernel` 的带宽口径不同。

## 查看帮助和结果

```bash
bash tests/run_remote_cpu_batch_get_multicard_perf.sh build-npu --backend gather_read --help
bash tests/run_remote_cpu_batch_get_perf.sh build-npu --backend gather_read --help
```

选定 backend 后，帮助只显示适用的资源参数；查看帮助不要求构建产物或 NPU。

结果目录包含 `config.json`、各阶段/各设备日志与原始 JSON，以及：

- `summary.csv`：各卡 CPU service（`peer`）、图数、独立/并发带宽、保留比例和下降比例。
- `aggregate.csv`、`aggregate.json`：总吞吐、窗口重叠率与起跑偏差；CSV 额外记录 `device_peers` 映射。
- `report.md`：配置、每卡服务地址和结果表；AICPU 单独标记 worker 数。

`config.json` 的 `device_peers` 保存所有参与设备的实际服务地址，原始 worker JSON
也记录 `peer`。重新汇总时使用保存的映射，不受当前环境变量影响；旧的单服务结果目录仍可汇总。

并发总吞吐使用所有卡的有效字节之和除以最早开始至最晚结束的实际窗口。
窗口重叠率低于 95% 时保留报告并返回失败，需检查日志后再判断竞争。
扫描时各并行度存入 `cores_N/` 或 `workers_N/`，顶层汇总全部配置。

重新生成已有目录的汇总，无需设备：

```bash
bash tests/run_remote_cpu_batch_get_multicard_perf.sh build-npu --summarize reports/某次测试
```
