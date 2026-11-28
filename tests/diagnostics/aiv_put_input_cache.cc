// Exercise the production registration/cache implementation with fake driver
// handles. Compile with function sections/dead stripping: transport bootstrap
// and device submission are deliberately outside this lifecycle-only test.
#include "../../access_operator/algorithms/put/urma_aiv/host/batch_put_host.cpp"
#include "aiv_execution_resources.h"

#include <iostream>
#include <stdexcept>

namespace {
int registrations{}, unregisters{}, allocations{}, tokens{};
int fail_unregister{}, fail_token_free{}, fail_copy{};
int fail_sync{}, report_reads{};
bool require_closed_queues{}, queues_closed{};

void Check(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

KvafBatchPutTransport* Transport() {
  auto* transport = new KvafBatchPutTransport;
  transport->device_context = new int;
  transport->worker_count = transport->aiv_core_count = 1;
  transport->jettys_per_core = 1;
  transport->api.token_alloc = [](void*, hccp::TokenId* token, void** output) {
    *output = new int;
    ++tokens;
    token->token_id = 0x5500;
    return 0;
  };
  transport->api.token_free = [](void*, void* token) {
    if (fail_token_free) { --fail_token_free; return -1; }
    --tokens;
    delete static_cast<int*>(token);
    return 0;
  };
  transport->api.lmem_register = [](void*, hccp::MrRegInfo* info, void** output) {
    *output = new int;
    ++registrations;
    info->out.key.size = 48;
    return 0;
  };
  transport->api.lmem_unregister = [](void*, void* handle) {
    if (require_closed_queues) Check(queues_closed, "close queues before retiring cached MR");
    if (fail_unregister) { --fail_unregister; return -1; }
    ++unregisters;
    delete static_cast<int*>(handle);
    return 0;
  };
  transport->api.ctx_deinit = [](void* context) { delete static_cast<int*>(context); return 0; };
  transport->api.qp_destroy = [](void* queue) {
    delete static_cast<int*>(queue);
    queues_closed = true;
    return 0;
  };
  return transport;
}

KvafBatchPutLocalBuffer* Acquire(KvafBatchPutTransport* transport, void* input,
                               size_t bytes, const std::shared_ptr<const void>& owner) {
  KvafBatchPutLocalBuffer* buffer = nullptr;
  Check(KvafBatchPutLocalBufferAcquireOwned(transport, input, bytes, owner, &buffer) == 0,
        "acquire input");
  Check(buffer && buffer->ready, "only complete registration is executable");
  return buffer;
}

void ExactCacheAndOwnership() {
  auto* transport = Transport();
  auto allocation = std::make_shared<std::vector<uint8_t>>(4096);
  std::weak_ptr<const void> weak = allocation;
  auto* source = allocation->data();
  auto* first = Acquire(transport, source, 4096, allocation);
  const auto entity = first->device_channel_entity;
  const int before = registrations;
  Check(KvafBatchPutLocalBufferComplete(first) == 0, "release successful invocation");
  Check(first->reference_count == 0 && first->ready, "idle cached entry retains registration");
  for (unsigned call = 0; call < 8; ++call) {
    auto* again = Acquire(transport, source, 4096, allocation);
    Check(again == first && again->device_channel_entity == entity, "exact hit reuses MR and entity");
    Check(KvafBatchPutLocalBufferComplete(again) == 0, "release cache hit");
  }
  Check(registrations == before, "warm calls never register");
  auto* shorter = Acquire(transport, source, 2048, allocation);
  Check(shorter != first, "length is an exact-match cache key");
  Check(KvafBatchPutLocalBufferComplete(shorter) == 0, "shorter input complete");
  auto* shifted = Acquire(transport, source + 32, 2048, allocation);
  Check(shifted != shorter, "address is an exact-match cache key");
  Check(KvafBatchPutLocalBufferComplete(shifted) == 0, "shifted input complete");
  auto other_owner = std::make_shared<int>(1);
  auto* different_owner = Acquire(transport, source, 4096, other_owner);
  Check(different_owner != first, "owner identity prevents cross-allocation reuse");
  Check(KvafBatchPutLocalBufferComplete(different_owner) == 0, "other owner complete");
  KvafBatchPutLocalBuffer* transient = nullptr;
  Check(KvafBatchPutLocalBufferAcquire(transport, source, 4096, &transient) == 0,
        "ownerless acquisition works");
  Check(transient != first, "ownerless input cannot borrow an automatic registration");
  const int retired_before = unregisters;
  Check(KvafBatchPutLocalBufferComplete(transient) == 0 && unregisters == retired_before + 1,
        "ownerless completion retires registration");
  allocation.reset();
  other_owner.reset();
  Check(!weak.expired(), "MR owns allocation across ordinary successful calls");
  Check(KvafBatchPutClearCachedInputs(transport) == 0, "clear all idle entries for explicit binding");
  Check(weak.expired() && transport->local_buffers.empty(), "owner released only after unregister");
  Check(KvafBatchPutTransportClose(transport) == 0, "close exact-match fixture");
}

void PartialCleanupAndUnknownUse() {
  auto* transport = Transport();
  auto allocation = std::make_shared<std::vector<uint8_t>>(4096);
  std::weak_ptr<const void> weak = allocation;
  auto* source = allocation->data();
  auto* active = Acquire(transport, source, 4096, allocation);
  allocation.reset();
  Check(KvafBatchPutClearCachedInputs(transport) != 0 && !weak.expired(),
        "unresolved invocation blocks cache clearing and preserves owner");
  Check(KvafBatchPutLocalBufferComplete(active) == 0, "completion releases in-flight reference");
  fail_token_free = 1;
  Check(KvafBatchPutClearCachedInputs(transport) != 0, "partial cleanup reported");
  Check(!active->ready && !active->memory.handle && active->token_handle && !weak.expired(),
        "partially retired entry quarantines handles and owner");
  auto* replacement = Acquire(transport, source, 4096, weak.lock());
  Check(replacement != active, "partial registration can never be a cache hit");
  Check(KvafBatchPutLocalBufferComplete(replacement) == 0, "replacement complete");
  Check(KvafBatchPutClearCachedInputs(transport) == 0 && weak.expired(), "retry clears partial entries");
  Check(KvafBatchPutTransportClose(transport) == 0, "close cleanup fixture");
}

void RegistrationRollbackAndShutdown() {
  auto* transport = Transport();
  auto allocation = std::make_shared<std::vector<uint8_t>>(4096);
  std::weak_ptr<const void> weak = allocation;
  KvafBatchPutLocalBuffer* partial = nullptr;
  fail_copy = fail_unregister = 1;
  Check(KvafBatchPutLocalBufferAcquireOwned(transport, allocation->data(), allocation->size(),
                                           allocation, &partial) != 0 && partial,
        "failed upload/rollback returns owned partial registration");
  allocation.reset();
  Check(!partial->ready && !weak.expired(), "failed setup retains owner");
  Check(KvafBatchPutLocalBufferComplete(partial) == 0 && weak.expired(),
        "unsubmitted partial registration retires rather than entering cache");
  allocation = std::make_shared<std::vector<uint8_t>>(4096);
  weak = allocation;
  auto* cached = Acquire(transport, allocation->data(), allocation->size(), allocation);
  Check(KvafBatchPutLocalBufferComplete(cached) == 0, "cache before shutdown");
  allocation.reset();
  transport->workers[0].device_user_ctl_jetty.handle = new int;
  require_closed_queues = true;
  queues_closed = false;
  fail_unregister = 1;
  Check(KvafBatchPutTransportClose(transport) != 0 && !weak.expired(),
        "failed shutdown retains cached allocation");
  KvafBatchPutLocalBuffer* rejected = nullptr;
  Check(KvafBatchPutLocalBufferAcquireOwned(transport, cached->device_entities, 1, weak.lock(),
                                           &rejected) != 0,
        "closing domain rejects acquisition");
  Check(KvafBatchPutTransportClose(transport) == 0 && weak.expired(), "shutdown retry releases owner");
  require_closed_queues = false;
}

// Exercise the actual provider Resolve with the native registration code above.
// Only the ACL boundary is faked; no recovery decisions are copied into the test.
struct Recovery {
  kvaf::ExecutionViewState state;
  kvaf::AivInvocation invocation{nullptr};
  kvaf::AivPutWorkspace workspace{};
  KvafBatchPutCoreStatus device{}, host{};
  Recovery(KvafBatchPutLocalBuffer* buffer, bool attempted) {
    kvaf::RemoteRegionDesc region;
    region.base = 4096; region.length = 4096; region.slot_size = 16;
    state.Initialize(region);
    state.Bind(&invocation);
    state.Prepare(kvaf::ExecutionDirection::Put);
    invocation.pending_put = reinterpret_cast<aclrtStream>(1);
    invocation.pending_put_buffer = buffer;
    invocation.put_rows = 3;
    invocation.put_issued = attempted;
    invocation.put_completion = {kvaf::PutOutcome::Unknown,
        kvaf::Status::CompletionUnknown("injected submission failure")};
    workspace.core_status = &device;
    workspace.host_core_status = &host;
    workspace.host_core_status_count = 1;
    device.magic = KVAF_AIV_BATCH_PUT_STATUS_MAGIC;
    device.processed_request_count = 3;
    device.failed_request_index = UINT64_MAX;
  }
  kvaf::Status Resolve(kvaf::PutCompletion* completion) {
    kvaf::UrmaAivPutView view{state.View(kvaf::ExecutionDirection::Put), {1, 1, 0},
        true, workspace, invocation.pending_put_buffer};
    return kvaf::UrmaAivPutOperator::Resolve(completion, view, invocation);
  }
};

void ProviderRecovery() {
  auto* transport = Transport();
  auto allocation = std::make_shared<std::vector<uint8_t>>(4096);
  auto* cached = Acquire(transport, allocation->data(), allocation->size(), allocation);
  {
    Recovery recovery(cached, false);
    kvaf::PutCompletion completion;
    const auto before = report_reads;
    fail_sync = 1;
    Check(!recovery.Resolve(&completion).ok() && cached->reference_count == 1,
          "unsubmitted metadata/reset must drain before input reference is returned");
    Check(recovery.Resolve(&completion).ok() && completion.outcome == kvaf::PutOutcome::Failed,
          "no launch resolves as failed despite a stale same-shape success report");
    Check(report_reads == before && cached->reference_count == 0,
          "unsubmitted recovery must not inspect stale report and releases exactly once");
    Check(recovery.Resolve(&completion).ok() && cached->reference_count == 0,
          "repeated resolve cannot underflow an idle cache reference");
  }
  cached = Acquire(transport, allocation->data(), allocation->size(), allocation);
  {
    Recovery recovery(cached, true);
    kvaf::PutCompletion completion;
    recovery.device.magic = 0;
    Check(!recovery.Resolve(&completion).ok() && cached->reference_count == 1,
          "attempted launch without a valid report remains unknown and pinned");
    recovery.device.magic = KVAF_AIV_BATCH_PUT_STATUS_MAGIC;
    recovery.device.result = KVAF_BATCH_PUT_CORE_CQ_ERROR;
    Check(!recovery.Resolve(&completion).ok() && cached->reference_count == 1,
          "stream completion does not prove failed remote WRs have stopped");
    recovery.device.result = KVAF_BATCH_PUT_CORE_SUCCESS;
    Check(recovery.Resolve(&completion).ok() && completion.outcome == kvaf::PutOutcome::Succeeded,
          "complete report resolves original write as successful");
    Check(cached->reference_count == 0 && cached->ready,
          "resolved automatic input returns to cache");
    const auto before = report_reads;
    Check(recovery.Resolve(&completion).ok() && report_reads == before && cached->reference_count == 0,
          "resolved completion retries without another copy or input release");
  }
  {
    auto* transient = Acquire(transport, allocation->data(), allocation->size(), {});
    Recovery recovery(transient, true);
    kvaf::PutCompletion completion;
    fail_token_free = 1;
    Check(!recovery.Resolve(&completion).ok() && !transient->ready && transient->reference_count == 1,
          "partial retirement preserves invocation and quarantined registration");
    Check(recovery.Resolve(&completion).ok() && completion.outcome == kvaf::PutOutcome::Succeeded &&
          !recovery.invocation.pending_put_buffer, "cleanup retry preserves known write completion");
  }
  Check(KvafBatchPutClearCachedInputs(transport) == 0, "clear resolved automatic input");
  Check(KvafBatchPutTransportClose(transport) == 0, "close recovery fixture");
}
}  // namespace

namespace kvaf::direct_hccp {
void VerboseLog(const char*, ...) {}
void ReleaseDirectHccpSession(DirectHccpSession*) {}
void CloseDirectHccp(DirectHccpApi*) {}
}  // namespace kvaf::direct_hccp

extern "C" aclError aclrtMalloc(void** output, size_t bytes, int) {
  *output = std::malloc(bytes);
  if (*output) ++allocations;
  return *output ? 0 : 1;
}
extern "C" aclError aclrtFree(void* pointer) {
  if (pointer) --allocations;
  std::free(pointer);
  return 0;
}
extern "C" aclError aclrtFreeHost(void* pointer) {
  std::free(pointer);
  return ACL_SUCCESS;
}
extern "C" aclError aclrtMemcpy(void* destination, size_t capacity, const void* source,
                                 size_t bytes, int direction) {
  if (direction == ACL_MEMCPY_DEVICE_TO_HOST) ++report_reads;
  if (fail_copy) { --fail_copy; return 1; }
  if (bytes > capacity) return 1;
  std::memcpy(destination, source, bytes);
  return 0;
}
extern "C" aclError aclrtSynchronizeStream(aclrtStream) {
  if (fail_sync) { --fail_sync; return 1; }
  return ACL_SUCCESS;
}

int main() {
  try {
    ExactCacheAndOwnership();
    PartialCleanupAndUnknownUse();
    RegistrationRollbackAndShutdown();
    ProviderRecovery();
    Check(registrations == unregisters && !allocations && !tokens, "all native resources released");
    std::cout << "AIV Put input cache and provider recovery checks passed\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
