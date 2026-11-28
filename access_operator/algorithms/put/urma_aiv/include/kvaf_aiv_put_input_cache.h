#pragma once

#include <memory>

#include "kvaf_aiv_batch_put.h"

// Internal owner-aware cache. The owner must keep the input allocation alive
// without changing its address until its last shared reference is released.
// Python bindings use a plain lifetime token; Python objects remain under GIL.
// A null owner preserves the transient C API registration lifetime.
int32_t KvafBatchPutLocalBufferAcquireOwned(
    KvafBatchPutTransport*, void* input, uint64_t bytes,
    const std::shared_ptr<const void>& owner, KvafBatchPutLocalBuffer**);

// Complete one known-finished acquisition. Healthy owner-backed registrations
// remain cached; transient or partially created registrations are retired.
int32_t KvafBatchPutLocalBufferComplete(KvafBatchPutLocalBuffer*);

// Drop idle automatic registrations before entering an explicit input lease.
// An in-use or partially retired entry is retained on error. Call only after
// resolving every preceding invocation on this Put resource domain.
int32_t KvafBatchPutClearCachedInputs(KvafBatchPutTransport*);
