# URMA AIV Direct Get

This directory is the smallest standalone implementation of the NPU-side
`ExecuteBatchGet` path: an AIV kernel looks up fixed-shape device tensors and
submits UDMA READ WQEs that move selected Host DDR blocks into a scattered HBM
output buffer. It does not include historical throughput experiments, SHMEM,
or the optional Python/Torch adapter.

## Operator contract

All lookup tensors are device-resident.  The transport owns the Host-DDR
registration; each HBM output is registered separately as a local UDMA range.

| Tensor | Type / shape | Meaning |
| --- | --- | --- |
| `address_table` | `uint64[table_capacity]` | Absolute Host DDR UBAs, produced by the meta layer. |
| `valid_table` | `uint8[table_capacity]` | A zero entry makes its lookup invalid. |
| `indices` | `int32[request_capacity]` | Logical entries requested by this batch. |
| `offsets` | `int32[request_capacity]` | Byte offset inside the selected KV block. |
| `miss_count` | `int32[1]` | Number of valid descriptors in the compact request prefix. |
| `output_indices` | `int32[request_capacity]` | Destination row in `output`. |
| `output` | `uint8[output_rows * token_bytes]` | Contiguous Device HBM output. |

For an active request `i`, the kernel reads exactly `token_bytes` from
`address_table[indices[i]] + offsets[i]` and stores it at
`output + output_indices[i] * token_bytes`. Each address-table entry spans
`tokens_per_block * token_bytes`, so the requested token must stay within that
block. This is the
fixed-block, single-output-scatter scope; duplicate output rows are not
rejected and have last-completion-wins semantics.

The local-memory lifetime is intentionally separate from the shared
transport:

```cpp
KvafBatchGetTransport *transport = nullptr;
KvafBatchGetLocalBuffer *output_binding = nullptr;
uint64_t entity = 0;
uint32_t jettys_per_core = 2;
KvafBatchGetTransportCreateWithPeerLink(host_ddr, host_ddr_bytes, aiv_cores,
                                        jettys_per_core, peer_link, npu_local_eid,
                                        &transport);
KvafBatchGetLocalBufferAcquire(transport, output_hbm, output_bytes,
                               &output_binding, &entity);
args.output = reinterpret_cast<uint64_t>(output_hbm);
args.channel_entity = entity;
args.jettys_per_core = jettys_per_core;
args.batch_get_max_inflight_total = 2048; // 0 uses SQ/CQ capacity
// args.queue_state points to a zero-initialized
// KvafBatchGetQueueState[aiv_cores * jettys_per_core] array.
// launch and synchronize the stream
KvafBatchGetLocalBufferRelease(output_binding);
KvafBatchGetTransportDestroy(transport);
```

For simultaneous local-EID paths, call
`KvafBatchGetTransportCreateWithPeerLinkMultiEid` with a packed array of
16-byte EIDs. It creates one RaCtx and one local/remote MR registration per
EID, then assigns the existing core/Jetty workers to paths in jetty-major
round-robin order. The single-EID function above is retained as an ABI wrapper.

An exact repeat of `Acquire(transport, output_hbm, output_bytes, ...)`
returns the cached binding/entity and increments its use reference. New HBM
addresses receive one local MR per EID context and a new entity table but reuse
the transport.

## What is included

- `kernel/execute_batch_get_aiv.asc`: consumes the compact request prefix,
  generates up to 128 UDMA READ WQEs in parallel, and overlaps vector fill,
  MTE3 UB-to-SQ copies, and scalar doorbells with two UB banks. Larger batches
  use two completion-tracked groups per core under a shared total budget.
  It never uses MTE to dereference Host DDR.
- `host/batch_get_host.cpp`: CPU/device EID discovery, Direct-HCCP transport,
  Host-DDR registration, per-output HBM-MR cache, and up to sixty-four private
  USER_CTL SQ/CQ/Jettys per AIV.
- `host/execute_batch_get_loader.cpp`: ACL binary load and AIV launch.
- Runtime/Python integration coverage lives in
  `tests/python/test_npu_batch_get_perf.py` and
  `tests/python/test_npu_runtime_perf.py`.

The checked Direct-HCCP declarations in `include/direct_hccp_abi.h` are the
minimum private driver ABI needed to create the queue resources. They must be
rebuilt against the target CANN/driver combination.

## Pipelined kernel boundary

The data path keeps the public KVAF ABI and the verified Direct-HCCP WQE token
fields. It does not copy the AIV_URMA benchmark's server/client handshake,
control-region writes, fixed 64K request shape, or per-launch CQ reset.

Each AIV consumes its assigned slice of the compact `[0, miss_count)` prefix.
The scheduler assigns posts of up to 128 WQEs to one to sixty-four Jettys in
round-robin order. Each Jetty has independent persistent SQ/CQ indices.

Runtime defaults to 3 AIV cores on local links and 4 on remote links, with one
Jetty per core. The total READ budget across all cores is 1280 locally or 2432
remotely. Small batches retain the whole-slice path. Larger batches split that
budget across cores and keep at most two groups pending per core. Every
group signals its last READ on each participating Jetty; all those CQEs must
succeed before reusing the group's credit. Jetty rotation continues across
groups. Zero selects automatic SQ/CQ capacity windows: slices that fit are posted
whole, larger slices use two bounded groups and drain before reusing queue slots.
Ordinary AIV Direct Get has no configured total request limit; caller buffers,
the int32 active count and the device ABI still bound each invocation.
See [design, configuration and validation](../../../../../docs/batch_get_inflight_control.md).

Capacity checks use the currently pending groups. Failed submissions poison
the affected queues until transport rebuild, preventing stale completions from
being consumed by a later replay. Descriptor validation checks table validity,
request offsets, and source/output bounds before posting reads.

The ACL launcher reserves 160 KiB of AIV local memory for the two WQE banks and
SIMT validation scratch. Rebuild Host, Python binding and Kernel together: the
launcher now requires the `KvafExecuteBatchGetAivKernelV3` symbol.
Version 3 translates stable cache addresses to each session's URMA registration
base; the entity layout uses a formerly reserved word for `registered_base`.

## Build and validate on A5

```bash
./build.sh npu

KVAF_CPU_SERVICE_ADDR=127.0.0.1:21111 DEVICE_ID=2 \
bash tests/run_remote_cpu_batch_get_perf.sh build-npu \
  --backend aiv --aiv-cores 2 --execution both \
  --request-length 32768 --table-capacity 4096 --miss-count 4096 \
  --token-bytes 656 --tokens-per-block 128 \
  --warmup 10 --iterations 100 --kernel-profile
```

The kernel uses the Ascend C SIMT API. The build automatically checks the
toolkit's top-level `include/simt_api` directory and the older tikcpp layouts.
If asc-devkit is installed separately, point the build at the directory that
contains `simt_api/device_atomic_functions.h` before invoking the root build:

```bash
ASCEND_SIMT_API_DIR=/path/to/asc-devkit/include ./build.sh npu
```

If that header is absent from both the CANN toolkit and asc-devkit, install the
asc-devkit package matching the target CANN version before building; mixing
headers from a different CANN release is not supported. The example above uses
656 bytes per token, 128 tokens per block, and 4096 active requests.

## Graph boundary

`KvafBatchGetTransportCreateWithPeerLink(host_ddr, ..., peer_link, npu_local_eid, ...)`
creates only the reusable peer-link, DDR import and queue resources. Before capture, the caller acquires the fixed
graph output through `KvafBatchGetLocalBufferAcquire(transport, output, ...)`.
That call returns an opaque local-buffer handle and a device entity table whose
local HBM address/token match `args.output`; capture contains only the AIV
kernel launch. One graph therefore serves replay-time changes to addresses,
validity, request indices, offsets, miss count and output rows. A different output allocation
uses its own acquire result and graph instance; eager launches may select any
cached acquire result at runtime. A capacity, block-size, AIV-count or
Jetty-count or inflight-budget change also needs a new session/captured graph. After all stream
work completes,
release local buffers before destroying the transport.

## Status

The Direct-HCCP A5 data path and the fixed-shape eager/ACL graph tests were
validated on the target environment before this minimal extraction. This
branch is intentionally a source reduction of that known route; it still
needs one remote build and smoke run after extraction before it can be called
independently revalidated.
