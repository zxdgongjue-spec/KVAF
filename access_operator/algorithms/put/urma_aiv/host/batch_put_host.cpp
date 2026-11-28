#include "kvaf_aiv_batch_put.h"
#include "kvaf_aiv_put_input_cache.h"

#include <array>
#include <chrono>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "batch_put_internal.h"
#include "batch_put_submit.h"
#include "direct_hccp/direct_hccp_abi.h"
#include "direct_hccp/direct_hccp_remote_transport.h"
#include "direct_hccp/direct_hccp_session.h"

namespace hccp = kvaf::direct_hccp;

constexpr uint64_t kPageBytes = 4096U;
constexpr uint32_t kDirectEntityMagic = 0x4b564155U;  // "KVAU"
constexpr uint32_t kDirectEntityVersion = 2U;
constexpr uint32_t kDeviceUserCtlSqDepth = 8192U;
constexpr uint32_t kWqeBytes = 64U;
constexpr uint32_t kWqebbPerWqe = 4U;
constexpr uint32_t kDeviceUserCtlCqDepth = 16384U;
constexpr uint32_t kTokenIdShift = 8U;
constexpr uint32_t kPidHdcType = 18U;
constexpr uint32_t kMaxDirectAivWorkers =
    KVAF_AIV_BATCH_PUT_MAX_AIV_CORES * KVAF_AIV_BATCH_PUT_MAX_JETTYS_PER_CORE;

using DirectHccpApi = hccp::DirectHccpApi;
using DirectMemory = hccp::DirectMemory;
// A USER_CTL SQ/CQ is strictly single-producer/single-consumer from the AIV
// kernel's point of view. Each core/Jetty slot therefore owns one complete
// local AIV Jetty rather than sharing producer/consumer indices.
using DirectAivWorker = hccp::DeviceAivWorkerResources;

struct KvafBatchPutTransport;

struct KvafBatchPutLocalBuffer {
  KvafBatchPutTransport *transport = nullptr;
  void *token_handle = nullptr;
  DirectMemory memory{};
  uint64_t input_hbm_address = 0U;
  uint64_t input_hbm_bytes = 0U;
  void *device_entities = nullptr;
  uint64_t device_channel_entity = 0U;
  uint32_t reference_count = 0U;
  bool ready{false};
  std::shared_ptr<const void> input_owner;
};

struct KvafBatchPutTransport {
  DirectHccpApi api{};
  hccp::DirectHccpSession *session = nullptr;
  uint32_t physical_device_id = 0;
  uint32_t aiv_core_count = 0U;
  uint32_t jettys_per_core = 0U;
  uint32_t worker_count = 0U;
  void *device_context = nullptr;
  void *device_transport_token_handle = nullptr;
  uint32_t device_transport_token_value = 0U;
  std::array<uint8_t, hccp::kEidBytes> wqe_remote_eid{};
  uint64_t peer_memory_address = 0U;
  uint64_t peer_memory_bytes = 0U;
  kvaf::UrmaRemoteMemoryDesc peer_memory{};
  kvaf::UrmaBindingCache<hccp::HccpRemoteMemoryBinding> bindings{kvaf::MemoryDirection::Put};
  std::uint64_t context_generation{kvaf::NewBindingGeneration()};
  std::shared_ptr<hccp::HccpRemoteMemoryBinding> peer_binding;
  std::array<DirectAivWorker, kMaxDirectAivWorkers> workers{};
  std::array<KvafBatchPutDirectUrmaEntity, kMaxDirectAivWorkers> entity_templates{};
  void *device_queue_state = nullptr;
  std::vector<std::unique_ptr<KvafBatchPutLocalBuffer>> local_buffers{};
  std::mutex mutex{};
  std::mutex launch_mutex{};
  hccp::PeerLink *peer_link{nullptr};
  bool closing{false};
};

std::string EidToHex(const std::array<uint8_t, hccp::kEidBytes> &eid) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string result;
  result.reserve(hccp::kEidBytes * 2U);
  for (const uint8_t byte : eid) {
    result.push_back(kHex[byte >> 4U]);
    result.push_back(kHex[byte & 0x0fU]);
  }
  return result;
}

std::array<uint8_t, hccp::kEidBytes> ReverseEidForAivWqe(
    const std::array<uint8_t, hccp::kEidBytes> &ra_host_eid) {
  std::array<uint8_t, hccp::kEidBytes> wqe_remote_eid{};
  for (uint32_t index = 0U; index < hccp::kEidBytes; ++index) {
    wqe_remote_eid[index] = ra_host_eid[hccp::kEidBytes - 1U - index];
  }
  hccp::VerboseLog(
      "[KVAF_AIV] DIRECT_AIV_WQE_EID_ENCODING format=reverse ra_host_eid=%s wqe_remote_eid=%s\n",
      EidToHex(ra_host_eid).c_str(), EidToHex(wqe_remote_eid).c_str());
  return wqe_remote_eid;
}

bool InitContext(const DirectHccpApi &api, int32_t mode, uint32_t physical_device_id,
                 const std::array<uint8_t, hccp::kEidBytes> &eid,
                 const char *role, void **context) {
  hccp::CtxInitCfg cfg{};
  cfg.mode = mode;
  hccp::CtxInitAttr attr{};
  attr.phy_id = physical_device_id;
  attr.ub.eid_index = 0U;
  std::memcpy(attr.ub.eid.raw, eid.data(), eid.size());
  const int ret = api.ctx_init(&cfg, &attr, context);
  if (ret != 0 || *context == nullptr) {
    std::fprintf(stderr, "[KVAF_AIV] DIRECT_HCCP_CONTEXT_FAILED role=%s mode=%d physical=%u ret=%d context=%p\n",
                 role, mode, physical_device_id, ret, *context);
    return false;
  }
  hccp::VerboseLog(
      "[KVAF_AIV] DIRECT_HCCP_CONTEXT_READY role=%s mode=%d physical=%u context=%p\n",
      role, mode, physical_device_id, *context);
  return true;
}

bool AllocateToken(const DirectHccpApi &api, void *context, const char *role, void **token_handle,
                   uint32_t *token_id) {
  hccp::TokenId raw{};
  const int ret = api.token_alloc(context, &raw, token_handle);
  if (ret != 0 || *token_handle == nullptr) {
    std::fprintf(stderr, "[KVAF_AIV] DIRECT_TOKEN_ALLOC_FAILED role=%s ret=%d handle=%p\n", role, ret,
                 *token_handle);
    return false;
  }
  *token_id = raw.token_id >> kTokenIdShift;
  hccp::VerboseLog("[KVAF_AIV] DIRECT_TOKEN_READY role=%s token_id=0x%x\n", role,
                   *token_id);
  return true;
}

bool AlignRange(uint64_t address, uint64_t bytes, uint64_t *aligned_address, uint64_t *aligned_bytes) {
  if (bytes == 0U || aligned_address == nullptr || aligned_bytes == nullptr) {
    return false;
  }
  const uint64_t base = address & ~(kPageBytes - 1U);
  const uint64_t delta = address - base;
  if (bytes > std::numeric_limits<uint64_t>::max() - delta) {
    return false;
  }
  *aligned_address = base;
  *aligned_bytes = bytes + delta;
  return true;
}

bool RegisterMemory(const DirectHccpApi &api, void *context, void *token_handle, uint32_t token_id,
                    uint32_t token_value, void *address, uint64_t bytes, const char *role, DirectMemory *memory) {
  uint64_t aligned_address = 0U;
  uint64_t aligned_bytes = 0U;
  if (memory == nullptr || address == nullptr || !AlignRange(reinterpret_cast<uint64_t>(address), bytes,
                                                              &aligned_address, &aligned_bytes)) {
    return false;
  }
  hccp::MrRegInfo info{};
  info.in.mem.addr = aligned_address;
  info.in.mem.size = aligned_bytes;
  info.in.ub.flags = hccp::MemRegFlags(true);
  info.in.ub.token_value = token_value;
  info.in.ub.token_id_handle = token_handle;
  const int ret = api.lmem_register(context, &info, &memory->handle);
  if (ret != 0 || memory->handle == nullptr || info.out.key.size == 0U || info.out.key.size > hccp::kMemKeyBytes) {
    std::fprintf(stderr,
                 "[KVAF_AIV] DIRECT_MEMORY_REGISTER_FAILED role=%s ret=%d handle=%p key_bytes=%u addr=0x%llx "
                 "bytes=%llu\n",
                 role, ret, memory->handle, info.out.key.size, static_cast<unsigned long long>(aligned_address),
                 static_cast<unsigned long long>(aligned_bytes));
    return false;
  }
  memory->registered_address = aligned_address;
  memory->registered_bytes = aligned_bytes;
  memory->token_id = token_id;
  memory->token_value = token_value;
  memory->key_bytes = info.out.key.size;
  std::memcpy(memory->key, info.out.key.value, memory->key_bytes);
  hccp::VerboseLog(
      "[KVAF_AIV] DIRECT_MEMORY_REGISTERED role=%s token_id=0x%x host_or_hbm_va=0x%llx bytes=%llu\n",
      role, memory->token_id, static_cast<unsigned long long>(aligned_address),
      static_cast<unsigned long long>(aligned_bytes));
  return true;
}

bool CreateCq(const DirectHccpApi &api, void *context, uint32_t mode, uint32_t depth, const char *role,
              hccp::CqInfo *info, void **handle) {
  *info = {};
  info->in.channel_handle = nullptr;
  info->in.depth = depth;
  info->in.ub.user_ctx = 0U;
  info->in.ub.mode = mode;
  info->in.ub.ceqn = 0U;
  info->in.ub.flag = 0U;
  const int ret = api.cq_create(context, info, handle);
  if (ret != 0 || *handle == nullptr) {
    std::fprintf(stderr, "[KVAF_AIV] DIRECT_CQ_CREATE_FAILED role=%s mode=%u depth=%u ret=%d handle=%p\n", role,
                 mode, depth, ret, *handle);
    return false;
  }
  hccp::VerboseLog(
      "[KVAF_AIV] DIRECT_CQ_READY role=%s mode=%u jfc_id=%u cq_va=0x%llx cqe_size=%u db_va=0x%llx\n",
      role, mode, info->out.id, static_cast<unsigned long long>(info->out.buffer_addr),
      info->out.cqe_size, static_cast<unsigned long long>(info->out.swdb_addr));
  return true;
}

int32_t ReleaseLocalBufferResources(KvafBatchPutTransport* transport, KvafBatchPutLocalBuffer* local) {
  auto& api = transport->api;
  auto* context = transport->device_context;
  if (local->memory.handle) {
    if (!api.lmem_unregister || !context || api.lmem_unregister(context, local->memory.handle))
      return KVAF_BATCH_PUT_DIRECT_HCCP_ERROR;
    local->memory.handle = nullptr;
  }
  if (local->token_handle) {
    if (!api.token_free || !context || api.token_free(context, local->token_handle))
      return KVAF_BATCH_PUT_DIRECT_HCCP_ERROR;
    local->token_handle = nullptr;
  }
  if (local->device_entities) {
    if (aclrtFree(local->device_entities) != ACL_SUCCESS) return KVAF_BATCH_PUT_RUNTIME_ERROR;
    local->device_entities = nullptr;
    local->device_channel_entity = 0;
  }
  return KVAF_BATCH_PUT_SUCCESS;
}

int32_t ReleaseTransport(KvafBatchPutTransport *transport) {
  if (transport == nullptr) return KVAF_BATCH_PUT_SUCCESS;
  // After the first close attempt the partially retired transport cannot be
  // used again. Keep every remaining handle available for a later close retry.
  transport->closing = true;
  auto& api = transport->api;
  auto* context = transport->device_context;
  // A synchronized kernel can still have outstanding remote WRs after an error.
  // Retire all queue references before releasing entities, MRs or their tokens.
  for (uint32_t i = 0; i < transport->worker_count; ++i) {
    auto& worker = transport->workers[i];
    if (worker.device_peer_target_jetty) {
      if (!api.qp_unimport || !context || api.qp_unimport(context, worker.device_peer_target_jetty))
        return KVAF_BATCH_PUT_DIRECT_HCCP_ERROR;
      worker.device_peer_target_jetty = nullptr;
    }
  }
  for (uint32_t i = 0; i < transport->worker_count; ++i) {
    auto& worker = transport->workers[i];
    if (worker.device_user_ctl_jetty.handle) {
      if (!api.qp_destroy || api.qp_destroy(worker.device_user_ctl_jetty.handle))
        return KVAF_BATCH_PUT_DIRECT_HCCP_ERROR;
      worker.device_user_ctl_jetty.handle = nullptr;
    }
  }
  for (uint32_t i = 0; i < transport->worker_count; ++i) {
    auto& worker = transport->workers[i];
    if (worker.device_user_ctl_cq) {
      if (!api.cq_destroy || !context || api.cq_destroy(context, worker.device_user_ctl_cq))
        return KVAF_BATCH_PUT_DIRECT_HCCP_ERROR;
      worker.device_user_ctl_cq = nullptr;
    }
  }
  for (auto& local : transport->local_buffers) {
    const auto released = ReleaseLocalBufferResources(transport, local.get());
    if (released != KVAF_BATCH_PUT_SUCCESS) return released;
  }
  // Preserve opaque LocalBuffer objects until the whole close succeeds. The
  // owning invocation can still hold their addresses while teardown retries.
  if (transport->device_queue_state) {
    if (aclrtFree(transport->device_queue_state) != ACL_SUCCESS) return KVAF_BATCH_PUT_RUNTIME_ERROR;
    transport->device_queue_state = nullptr;
  }
  if (!transport->bindings.Release(&transport->peer_binding).ok())
    return KVAF_BATCH_PUT_DIRECT_HCCP_ERROR;
  if (transport->device_transport_token_handle) {
    if (!api.token_free || !context || api.token_free(context, transport->device_transport_token_handle))
      return KVAF_BATCH_PUT_DIRECT_HCCP_ERROR;
    transport->device_transport_token_handle = nullptr;
  }
  if (transport->device_context) {
    if (!api.ctx_deinit || api.ctx_deinit(transport->device_context))
      return KVAF_BATCH_PUT_DIRECT_HCCP_ERROR;
    transport->device_context = nullptr;
  }
  if (transport->session) {
    hccp::ReleaseDirectHccpSession(transport->session);
    transport->session = nullptr;
  }
  hccp::CloseDirectHccp(&api);
  delete transport;
  return KVAF_BATCH_PUT_SUCCESS;
}

int32_t CreateBatchPutTransport(void *host_ddr, uint64_t host_ddr_bytes,
                                uint32_t aiv_core_count, uint32_t jettys_per_core,
                                void *peer_link,
                                const uint8_t *peer_local_eid,
                                KvafBatchPutTransport **transport) {
  if (host_ddr == nullptr || host_ddr_bytes == 0U || peer_link == nullptr || peer_local_eid == nullptr ||
      aiv_core_count == 0U || aiv_core_count > KVAF_AIV_BATCH_PUT_MAX_AIV_CORES || jettys_per_core == 0U ||
      jettys_per_core > KVAF_AIV_BATCH_PUT_MAX_JETTYS_PER_CORE || transport == nullptr ||
      static_cast<uint64_t>(aiv_core_count) * jettys_per_core >
          static_cast<uint64_t>(KVAF_AIV_BATCH_PUT_MAX_AIV_CORES) * KVAF_AIV_BATCH_PUT_MAX_JETTYS_PER_CORE) {
    return KVAF_BATCH_PUT_INVALID_ARGUMENT;
  }
  *transport = nullptr;

  auto *state = new (std::nothrow) KvafBatchPutTransport();
  if (state == nullptr) {
    return KVAF_BATCH_PUT_RUNTIME_ERROR;
  }
  state->aiv_core_count = aiv_core_count;
  state->jettys_per_core = jettys_per_core;
  state->worker_count = aiv_core_count * jettys_per_core;
  state->peer_memory_address = reinterpret_cast<uint64_t>(host_ddr);
  state->peer_memory_bytes = host_ddr_bytes;
  state->peer_link = static_cast<hccp::PeerLink *>(peer_link);
  uint32_t physical_device_id = 0U;
  std::array<uint8_t, hccp::kEidBytes> device_eid{};
  std::array<uint8_t, hccp::kEidBytes> peer_eid{};
  int32_t result = KVAF_BATCH_PUT_DIRECT_HCCP_ERROR;
  uint32_t device_transport_token_id = 0U;
  const uint64_t queue_bytes =
      static_cast<uint64_t>(state->worker_count) * sizeof(KvafBatchPutQueueState);

  if (!hccp::GetCurrentNpuPhysicalDeviceId(&physical_device_id)) {
    std::fprintf(stderr, "[KVAF_AIV] unable to resolve physical device id from selected ACL device\n");
    result = KVAF_BATCH_PUT_EID_ERROR;
    goto failed;
  }
  state->physical_device_id = physical_device_id;
  std::memcpy(device_eid.data(), peer_local_eid, device_eid.size());
  hccp::VerboseLog(
      "[KVAF_AIV] PEER_LINK_LOCAL_EID_READY physical_device=%u eid=%s\n",
      physical_device_id, EidToHex(device_eid).c_str());
  if (!hccp::LoadPeerMemory(state->peer_link, state->peer_memory_address,
                            &state->peer_memory, &peer_eid)) {
    goto failed;
  }
  state->wqe_remote_eid = ReverseEidForAivWqe(peer_eid);
  if (!hccp::LoadDirectHccp(&state->api)) goto failed;
  if (!hccp::AcquireDirectHccpSession(physical_device_id, kPidHdcType, &state->session) ||
      !InitContext(state->api, hccp::kOfflineHdc, physical_device_id, device_eid, "device_aiv",
                   &state->device_context) ||
      !AllocateToken(state->api, state->device_context, "device_transport",
                     &state->device_transport_token_handle, &device_transport_token_id)) {
    goto failed;
  }
  state->device_transport_token_value = state->peer_memory.token_value;
  if (!state->bindings.Acquire(
          kvaf::UrmaBindingKey::Make(kvaf::MemoryDirection::Put, state->device_context,
              state->context_generation, state->peer_memory, hccp::MemImportFlags()),
          [&](hccp::HccpRemoteMemoryBinding& binding) {
            return binding.Import(state->device_context, state->api.rmem_import,
                                  state->api.rmem_unimport, state->peer_memory);
          }, &state->peer_binding).ok()) {
    goto failed;
  }
  for (uint32_t entity_index = 0U; entity_index < state->worker_count; ++entity_index) {
    const uint32_t core = entity_index / jettys_per_core;
    const uint32_t jetty_slot = entity_index % jettys_per_core;
    DirectAivWorker &worker = state->workers[entity_index];
    const std::string suffix =
        "core=" + std::to_string(core) + "_jetty=" + std::to_string(jetty_slot);
    const std::string device_cq_role = "device_user_ctl_" + suffix;
    const std::string device_jetty_role = "device_aiv_dev_used_" + suffix;
    if (!CreateCq(state->api, state->device_context, hccp::kJfcUserCtlNormal, kDeviceUserCtlCqDepth,
                  device_cq_role.c_str(), &worker.device_cq_info, &worker.device_user_ctl_cq) ||
        !hccp::CreateDeviceAivJetty(state->api, state->device_context, worker.device_user_ctl_cq,
                           state->device_transport_token_handle, state->device_transport_token_value,
                           kDeviceUserCtlSqDepth, device_jetty_role.c_str(),
                           &worker.device_user_ctl_jetty.info, &worker.device_user_ctl_jetty.handle)) {
      goto failed;
    }

    const std::string device_ctp_role = "device_aiv_peer_link_" + suffix;
    hccp::PeerChannel channel{};
    if (!hccp::CreatePeerChannel(
            {state->peer_link, &state->api, state->device_context,
             physical_device_id, state->peer_memory_address, &state->peer_memory,
             &device_eid, &peer_eid, &worker.device_user_ctl_jetty.info,
             device_ctp_role.c_str()},
            &channel)) {
      goto failed;
    }
    worker.device_peer_import_info = channel.local_import_info;
    worker.device_peer_target_jetty = channel.local_target_jetty;
  }
  for (uint32_t entity_index = 0U; entity_index < state->worker_count; ++entity_index) {
    const DirectAivWorker &worker = state->workers[entity_index];
    KvafBatchPutDirectUrmaEntity &entity = state->entity_templates[entity_index];
    entity.magic = kDirectEntityMagic;
    entity.version = kDirectEntityVersion;
    entity.remote_host_ddr_address = state->peer_memory_address;
    entity.remote_host_ddr_size = state->peer_memory_bytes;
    entity.registered_base = state->peer_memory.registered_address;
    entity.remote_token_id = state->peer_memory.wqe_token_id();
    entity.remote_token_value = state->peer_memory.token_value;
    entity.sq_va = worker.device_user_ctl_jetty.info.ub.sq_buffer_va;
    entity.sq_db_va = worker.device_user_ctl_jetty.info.ub.db_addr;
    entity.jetty_id = worker.device_user_ctl_jetty.info.ub.id;
    entity.sq_depth = kDeviceUserCtlSqDepth * kWqebbPerWqe;
    entity.tp_id = worker.device_peer_import_info.out.ub.tpn;
    entity.wqe_size = kWqeBytes;
    std::memcpy(entity.remote_eid, state->wqe_remote_eid.data(), sizeof(entity.remote_eid));
    entity.cq_va = worker.device_cq_info.out.buffer_addr;
    entity.cq_db_va = worker.device_cq_info.out.swdb_addr;
    entity.jfc_id = worker.device_cq_info.out.id;
    entity.cq_depth = kDeviceUserCtlCqDepth;
    entity.cqe_size = worker.device_cq_info.out.cqe_size;
    if (entity.sq_va == 0U || entity.sq_db_va == 0U || entity.cq_va == 0U ||
        entity.cq_db_va == 0U || entity.cqe_size < 32U || entity.tp_id == 0U) {
      goto failed;
    }
    for (uint32_t previous = 0U; previous < entity_index; ++previous) {
      const KvafBatchPutDirectUrmaEntity &other = state->entity_templates[previous];
      if (entity.sq_va == other.sq_va || entity.sq_db_va == other.sq_db_va ||
          entity.cq_va == other.cq_va || entity.cq_db_va == other.cq_db_va ||
          entity.jetty_id == other.jetty_id) {
        goto failed;
      }
    }
  }
  if (aclrtMalloc(&state->device_queue_state, queue_bytes, ACL_MEM_MALLOC_NORMAL_ONLY) != ACL_SUCCESS ||
      state->device_queue_state == nullptr ||
      aclrtMemset(state->device_queue_state, queue_bytes, 0, queue_bytes) != ACL_SUCCESS) {
    std::fprintf(stderr,
                 "[KVAF_AIV] DIRECT_QUEUE_STATE_ALLOC_FAILED cores=%u jettys_per_core=%u\n",
                 aiv_core_count, jettys_per_core);
    goto failed;
  }

  *transport = state;
  return KVAF_BATCH_PUT_SUCCESS;

failed:
  // A partial driver cleanup can fail too. Return the retained object so the
  // owner can retry Close before releasing the peer region or its libraries.
  if (ReleaseTransport(state) != KVAF_BATCH_PUT_SUCCESS) *transport = state;
  return result;
}

extern "C" int32_t KvafBatchPutTransportCreateWithPeerLink(
    void *host_ddr, uint64_t host_ddr_bytes, uint32_t aiv_core_count,
    uint32_t jettys_per_core, void *peer_link, const uint8_t *peer_local_eid,
    KvafBatchPutTransport **transport) {
  if (peer_link == nullptr || peer_local_eid == nullptr) return KVAF_BATCH_PUT_INVALID_ARGUMENT;
  return CreateBatchPutTransport(host_ddr, host_ddr_bytes, aiv_core_count,
                                 jettys_per_core, peer_link, peer_local_eid, transport);
}

extern "C" int32_t KvafBatchPutTransportClose(KvafBatchPutTransport *transport) {
  return ReleaseTransport(transport);
}
extern "C" void KvafBatchPutTransportDestroy(KvafBatchPutTransport *transport) {
  (void)KvafBatchPutTransportClose(transport);
}

int32_t KvafBatchPutLocalBufferAcquireOwned(KvafBatchPutTransport *transport,
    void *input_device, uint64_t input_device_bytes,
    const std::shared_ptr<const void>& input_owner,
    KvafBatchPutLocalBuffer **local_buffer) {
  if (transport == nullptr || transport->closing || input_device == nullptr || input_device_bytes == 0U || local_buffer == nullptr) {
    return KVAF_BATCH_PUT_INVALID_ARGUMENT;
  }
  *local_buffer = nullptr;
  std::lock_guard<std::mutex> lock(transport->mutex);
  const uint64_t input_address = reinterpret_cast<uint64_t>(input_device);
  for (const auto &existing : transport->local_buffers) {
    if (existing->ready && existing->input_hbm_address == input_address &&
        existing->input_hbm_bytes == input_device_bytes &&
        !existing->input_owner.owner_before(input_owner) &&
        !input_owner.owner_before(existing->input_owner)) {
      if (existing->reference_count == UINT32_MAX) return KVAF_BATCH_PUT_INVALID_ARGUMENT;
      ++existing->reference_count;
      *local_buffer = existing.get();
      hccp::VerboseLog(
          "[KVAF_AIV] DIRECT_LOCAL_BUFFER_CACHE_HIT input=%p bytes=%llu refs=%u\n",
          input_device, static_cast<unsigned long long>(input_device_bytes),
          existing->reference_count);
      return KVAF_BATCH_PUT_SUCCESS;
    }
  }

  // Publish ownership before any driver resource can be created. On rollback
  // failure the opaque output is returned only for Retire/Close, never launch.
  transport->local_buffers.push_back(std::make_unique<KvafBatchPutLocalBuffer>());
  auto* candidate = transport->local_buffers.back().get();
  const auto rollback = [&](int32_t result) {
    if (ReleaseLocalBufferResources(transport, candidate) == KVAF_BATCH_PUT_SUCCESS)
      transport->local_buffers.pop_back();
    else {
      candidate->reference_count = 1U;
      *local_buffer = candidate;
    }
    return result;
  };
  candidate->transport = transport;
  candidate->input_owner = input_owner;
  candidate->input_hbm_address = input_address;
  candidate->input_hbm_bytes = input_device_bytes;
  uint32_t token_id = 0U;
  if (!AllocateToken(transport->api, transport->device_context, "device_local_hbm",
                     &candidate->token_handle, &token_id) ||
      !RegisterMemory(transport->api, transport->device_context, candidate->token_handle,
                      token_id, transport->device_transport_token_value, input_device,
                      input_device_bytes, "device_hbm", &candidate->memory)) {
    return rollback(KVAF_BATCH_PUT_DIRECT_HCCP_ERROR);
  }

  auto entities = transport->entity_templates;
  for (uint32_t entity_index = 0U; entity_index < transport->worker_count; ++entity_index) {
    entities[entity_index].local_hbm_address = input_address;
    entities[entity_index].local_hbm_size = input_device_bytes;
    entities[entity_index].local_token_id = candidate->memory.token_id;
    entities[entity_index].local_token_value = candidate->memory.token_value;
  }
  const uint64_t entity_bytes =
      static_cast<uint64_t>(transport->worker_count) * sizeof(entities.front());
  if (aclrtMalloc(&candidate->device_entities, entity_bytes, ACL_MEM_MALLOC_NORMAL_ONLY) != ACL_SUCCESS ||
      candidate->device_entities == nullptr ||
      aclrtMemcpy(candidate->device_entities, entity_bytes, entities.data(), entity_bytes,
                  ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
    return rollback(KVAF_BATCH_PUT_RUNTIME_ERROR);
  }
  candidate->device_channel_entity = reinterpret_cast<uint64_t>(candidate->device_entities);
  candidate->reference_count = 1U;
  candidate->ready = true;
  *local_buffer = candidate;
  hccp::VerboseLog(
      "[KVAF_AIV] DIRECT_LOCAL_BUFFER_REGISTERED input=%p bytes=%llu cached_mrs=%zu\n",
      input_device, static_cast<unsigned long long>(input_device_bytes),
      transport->local_buffers.size());
  return KVAF_BATCH_PUT_SUCCESS;
}

extern "C" int32_t KvafBatchPutLocalBufferAcquire(KvafBatchPutTransport* transport,
    void* input, uint64_t bytes, KvafBatchPutLocalBuffer** out) {
  return KvafBatchPutLocalBufferAcquireOwned(transport, input, bytes, {}, out);
}

// transport->mutex must be held. Keep ownership and quarantine the handle even
// when only part of unregister/token-free/entity-free completes successfully.
static int32_t RetireLocalBufferLocked(KvafBatchPutLocalBuffer* local) {
  auto* transport = local->transport;
  local->ready = false;
  const auto released = ReleaseLocalBufferResources(transport, local);
  if (released != KVAF_BATCH_PUT_SUCCESS) return released;
  for (auto it = transport->local_buffers.begin(); it != transport->local_buffers.end(); ++it) {
    if (it->get() == local) { transport->local_buffers.erase(it); return KVAF_BATCH_PUT_SUCCESS; }
  }
  return KVAF_BATCH_PUT_INVALID_ARGUMENT;
}

extern "C" int32_t KvafBatchPutLocalBufferRetire(KvafBatchPutLocalBuffer* local) {
  if (!local || !local->transport) return KVAF_BATCH_PUT_INVALID_ARGUMENT;
  std::lock_guard<std::mutex> lock(local->transport->mutex);
  if (local->reference_count != 1U) return KVAF_BATCH_PUT_INVALID_ARGUMENT;
  return RetireLocalBufferLocked(local);
}

int32_t KvafBatchPutLocalBufferComplete(KvafBatchPutLocalBuffer* local) {
  if (!local || !local->transport) return KVAF_BATCH_PUT_INVALID_ARGUMENT;
  std::lock_guard<std::mutex> lock(local->transport->mutex);
  if (local->reference_count == 0U) return KVAF_BATCH_PUT_INVALID_ARGUMENT;
  if (local->input_owner && local->ready && !local->transport->closing) {
    --local->reference_count;
    return KVAF_BATCH_PUT_SUCCESS;
  }
  if (local->reference_count != 1U) return KVAF_BATCH_PUT_INVALID_ARGUMENT;
  return RetireLocalBufferLocked(local);
}

int32_t KvafBatchPutClearCachedInputs(KvafBatchPutTransport* transport) {
  if (!transport || transport->closing) return KVAF_BATCH_PUT_INVALID_ARGUMENT;
  std::lock_guard<std::mutex> lock(transport->mutex);
  // Do not partially clear a domain with an unresolved automatic invocation.
  for (const auto& local : transport->local_buffers)
    if (local->input_owner && local->reference_count != 0U)
      return KVAF_BATCH_PUT_INVALID_ARGUMENT;
  for (std::size_t index = 0; index < transport->local_buffers.size();) {
    auto* local = transport->local_buffers[index].get();
    if (!local->input_owner) { ++index; continue; }
    const auto result = RetireLocalBufferLocked(local);
    if (result != KVAF_BATCH_PUT_SUCCESS) return result;
    // Successful retirement erased this element. Retry the same index.
  }
  return KVAF_BATCH_PUT_SUCCESS;
}

extern "C" void KvafBatchPutLocalBufferRelease(KvafBatchPutLocalBuffer *local_buffer) {
  if (local_buffer == nullptr) {
    return;
  }
  KvafBatchPutTransport *transport = local_buffer->transport;
  if (transport == nullptr) return;
  std::lock_guard<std::mutex> lock(transport->mutex);
  if (local_buffer->reference_count == 0U) {
    std::fprintf(stderr, "[KVAF_AIV] DIRECT_LOCAL_BUFFER_RELEASE_WARNING reason=reference_underflow\n");
    return;
  }
  --local_buffer->reference_count;
}

extern "C" int32_t KvafExecuteBatchPutSync(KvafBatchPutLocalBuffer *local_buffer,
                                            const KvafExecuteBatchPutKernelArgs *arguments,
                                            aclrtStream stream,
                                            KvafBatchPutCoreStatus *core_status,
                                            uint32_t core_status_count) {
  return KvafExecuteBatchPutSyncTimed(local_buffer, arguments, stream, core_status,
                                     core_status_count, nullptr, nullptr);
}

namespace {
class PutSyncTimingScope {
 public:
  explicit PutSyncTimingScope(uint64_t* result) : result_(result) {
    if (result_) start_ = std::chrono::steady_clock::now();
  }
  ~PutSyncTimingScope() { Finish(); }
  void Finish() {
    if (!result_) return;
    *result_ += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - start_).count());
    result_ = nullptr;
  }
 private:
  uint64_t* result_;
  std::chrono::steady_clock::time_point start_;
};
}  // namespace

extern "C" int32_t KvafExecuteBatchPutSyncTimed(KvafBatchPutLocalBuffer *local_buffer,
                                            const KvafExecuteBatchPutKernelArgs *arguments,
                                            aclrtStream stream,
                                            KvafBatchPutCoreStatus *core_status,
                                            uint32_t core_status_count,
                                            uint64_t *submit_ns, uint64_t *completion_ns) {
  return KvafExecuteBatchPutSyncTracked(local_buffer, arguments, stream, core_status,
                                       core_status_count, nullptr, submit_ns, completion_ns);
}

extern "C" int32_t KvafExecuteBatchPutSyncTracked(KvafBatchPutLocalBuffer *local_buffer,
                                            const KvafExecuteBatchPutKernelArgs *arguments,
                                            aclrtStream stream,
                                            KvafBatchPutCoreStatus *core_status,
                                            uint32_t core_status_count,
                                            uint32_t *launch_attempted,
                                            uint64_t *submit_ns, uint64_t *completion_ns) {
  if (launch_attempted) *launch_attempted = 0U;
  PutSyncTimingScope submit(submit_ns);
  if (local_buffer == nullptr || !local_buffer->ready || local_buffer->reference_count == 0U ||
      local_buffer->transport == nullptr || local_buffer->transport->closing || arguments == nullptr || stream == nullptr || core_status == nullptr ||
      arguments->input == 0U || arguments->input_offsets == 0U || arguments->lengths == 0U ||
      arguments->destination_addresses == 0U || arguments->core_status == 0U ||
      arguments->input_bytes == 0U || arguments->row_count == 0U ||
      arguments->aiv_core_count == 0U || arguments->aiv_core_count != core_status_count ||
      arguments->aiv_core_count != local_buffer->transport->aiv_core_count ||
      arguments->input != local_buffer->input_hbm_address ||
      arguments->input_bytes > local_buffer->input_hbm_bytes) {
    return KVAF_BATCH_PUT_INVALID_ARGUMENT;
  }

  KvafBatchPutTransport *transport = local_buffer->transport;
  std::lock_guard<std::mutex> launch_lock(transport->launch_mutex);
  KvafExecuteBatchPutLaunchArgs launch_args{};
  launch_args.request = *arguments;
  launch_args.channel_entity = local_buffer->device_channel_entity;
  launch_args.queue_state = reinterpret_cast<uint64_t>(transport->device_queue_state);
  launch_args.jettys_per_core = transport->jettys_per_core;
  submit.Finish();
  return KvafExecuteBatchPutSubmitSync(launch_args, stream, core_status, core_status_count,
                                       launch_attempted, submit_ns, completion_ns);
}
