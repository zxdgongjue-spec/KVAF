#pragma once

#include "batch_get_abi.h"
#include "get_window.h"

// Shared Gather/Scatter status contract. Each algorithm owns its launch argument ABI.
constexpr uint32_t KVAF_AIV_BATCH_GET_MAX_WORKERS = 8;
static const uint64_t KVAF_AIV_GATHER_SCATTER_STATUS_MAGIC = 0x4b56414653455131ULL;
enum KvafAivBatchGetResult : uint64_t {
  KVAF_AIV_BATCH_GET_OK = 0, KVAF_AIV_BATCH_GET_INVALID = 1, KVAF_AIV_BATCH_GET_TIMEOUT = 2,
  KVAF_AIV_BATCH_GET_REMOTE_ERROR = 3, KVAF_AIV_BATCH_GET_CQ_ERROR = 4, KVAF_AIV_BATCH_GET_QUEUE_ERROR = 5,
  // Gather diagnostics are completed prefixes, never a successful BatchGet.
  KVAF_AIV_BATCH_GET_PROBE_COMPLETE = 6,
};
enum KvafAivBatchGetPhase : uint64_t {
  KVAF_AIV_BATCH_GET_VALIDATE = 1, KVAF_AIV_BATCH_GET_BUILD = 2, KVAF_AIV_BATCH_GET_NOTIFY = 3,
  KVAF_AIV_BATCH_GET_WAIT_REMOTE = 4, KVAF_AIV_BATCH_GET_PAYLOAD = 5, KVAF_AIV_BATCH_GET_COMPLETE = 6,
};
struct alignas(64) KvafAivBatchGetStatus {
  uint64_t magic, sequence, result, phase, requests, data_wrs, sq_pi, cq_ci;
};
static_assert(sizeof(KvafAivBatchGetStatus) == 64);
