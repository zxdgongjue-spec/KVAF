#include "cpu_service/backends/cpu_backends.h"
#include "memory/cpu_ddr_allocation.h"
#include "memory/cpu_ddr_registration.h"
#include "memory/cpu_shared_registration.h"
#include "cpu_service/urma/cpu_urma_channel.h"
#include "batch_get_profile.h"
#include "urma_transport.h"
#include "peer_protocol.h"
#include "cpu_service/urma/cpu_urma_discovery.h"
#include "peer_link.h"
#include "cpu_gather.h"
#include "cpu_gather_executor.h"
#include "gather_workspace.h"
#include "cpu_service/push/cpu_push_get_worker.h"
#include "cpu_service/push/aiv_cpu_push_get_worker.h"
#include "cpu_pull_urma.h"

#include <dlfcn.h>
#include <sys/socket.h>
#include <unistd.h>
#if defined(__linux__)
#include <time.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdarg>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <urma_api.h>

namespace kvaf {
namespace {

using kvaf::peer::AllocateRegionRequest;
using kvaf::peer::AllocateRegionResponse;
using kvaf::peer::CandidateCountRequest;
using kvaf::peer::CandidateCountResponse;
using kvaf::peer::CandidateInfoRequest;
using kvaf::peer::CandidateInfoResponse;
using kvaf::peer::Command;
using kvaf::peer::CreateChannelRequest;
using kvaf::peer::CreateChannelResponse;
using kvaf::peer::EnableDirectGatherRequest;
using kvaf::peer::EnableGatherLanesRequest;
using kvaf::peer::GatherSpan;
using kvaf::peer::IsValidHeader;
using kvaf::peer::MakeHeader;
using kvaf::peer::MessageHeader;
using kvaf::peer::ReleaseRegionRequest;
using kvaf::peer::ResponseCommand;
using kvaf::peer::Result;
using kvaf::peer::StatusResponse;
using kvaf::peer::kDeviceNameBytes;
using kvaf::peer::kEidBytes;
using kvaf::peer::kQpKeyBytes;
using kvaf::peer::kSegKeyBytes;

// Match the Host STANDARD Jetty profile used by the legacy in-process HCCP
// transport. Keep the send and receive depths separate: the old QP used an
// 8192-entry SQ but only a 256-entry RQ.
constexpr uint32_t kHostJfsDepth = 8192U;
constexpr uint32_t kHostJfrDepth = 256U;
constexpr uint32_t kHostJfcDepth = 16384U;
constexpr uint8_t kHostJettyPriority = 15U;
constexpr uint8_t kHostJettyRnrRetry = 7U;
constexpr uint8_t kHostJettyErrTimeout = 16U;
constexpr uint32_t kJettyKeyBytes = sizeof(urma_jetty_id_t) + sizeof(urma_transport_mode_t);
// HCCP reports the NPU's USER_CTL Jetty key as a 32-byte record on the
// deployed CANN release.  Its first 28 bytes are the public UMDK Jetty id
// and transport mode; the trailing four bytes are retained on the wire.
constexpr uint32_t kNpuJettyKeyBytes = 32U;
constexpr uint32_t kSegBytes = sizeof(urma_seg_t);

static_assert(sizeof(urma_jetty_id_t) == 24U, "UMDK Jetty id ABI changed");
static_assert(kJettyKeyBytes == 28U, "HCCP UMDK Jetty key ABI changed");
static_assert(kSegBytes == 48U, "HCCP UMDK segment ABI changed");
static_assert(kJettyKeyBytes <= kQpKeyBytes, "QpKey protocol buffer is too small");
static_assert(kSegBytes <= kSegKeyBytes, "segment protocol buffer is too small");

void Log(const char* format, ...) {
  va_list arguments;
  va_start(arguments, format);
  std::vfprintf(stderr, format, arguments);
  va_end(arguments);
}

bool ReadAll(int fd, void* data, size_t bytes) {
  auto* cursor = static_cast<uint8_t*>(data);
  size_t completed = 0U;
  while (completed < bytes) {
    const ssize_t result = recv(fd, cursor + completed, bytes - completed, 0);
    if (result <= 0) {
      return false;
    }
    completed += static_cast<size_t>(result);
  }
  return true;
}

bool WriteAll(int fd, const void* data, size_t bytes) {
  const auto* cursor = static_cast<const uint8_t*>(data);
  size_t completed = 0U;
  while (completed < bytes) {
    const ssize_t result = send(fd, cursor + completed, bytes - completed, MSG_NOSIGNAL);
    if (result <= 0) {
      return false;
    }
    completed += static_cast<size_t>(result);
  }
  return true;
}

class UrmaResources {
 public:
  ~UrmaResources() { Shutdown(); }

  bool Initialize(const std::string& device_name, uint32_t eid_index) {
    selected_device_name_ = device_name;
    device_ = urma_get_device_by_name(const_cast<char*>(device_name.c_str()));
    if (device_ == nullptr || device_->type != URMA_TRANSPORT_UB) {
      Log("[KVAF_CPU] unusable UB device=%s\n", device_name.c_str());
      return false;
    }
    context_ = urma_create_context(device_, eid_index);
    if (context_ == nullptr) {
      Log("[KVAF_CPU] urma_create_context failed device=%s eid_index=%u errno=%d\n",
          selected_device_name_.c_str(), eid_index, errno);
      return false;
    }
    get_tp_list_ = reinterpret_cast<urma::GetTpList>(dlsym(RTLD_DEFAULT, "urma_get_tp_list"));
    import_jetty_ex_ = reinterpret_cast<urma::ImportJettyEx>(dlsym(RTLD_DEFAULT, "urma_import_jetty_ex"));
    if (get_tp_list_ == nullptr || import_jetty_ex_ == nullptr) {
      Log("[KVAF_CPU] liburma lacks required expanded CTP APIs get_tp_list=%p import_jetty_ex=%p\n",
          reinterpret_cast<void*>(get_tp_list_), reinterpret_cast<void*>(import_jetty_ex_));
      return false;
    }
    eid_index_ = eid_index;
    Log("[KVAF_CPU] CANDIDATE_READY ub_device=%s eid_index=%u eid=", selected_device_name_.c_str(), eid_index);
    for (uint8_t byte : context_->eid.raw) {
      std::fprintf(stderr, "%02x", byte);
    }
    std::fprintf(stderr, "\n");
    return true;
  }

  bool Shutdown() {
    if (context_) {
      if (urma_delete_context(context_) != URMA_SUCCESS) return false;
      context_ = nullptr;
    }
    return true;
  }

  urma_context_t* context() const { return context_; }
  std::uint64_t generation() const { return generation_; }
  const std::string& device_name() const { return selected_device_name_; }
  uint32_t eid_index() const { return eid_index_; }
  urma::GetTpList tp_query() const { return get_tp_list_; }
  urma::ImportJettyEx jetty_import() const { return import_jetty_ex_; }

  bool GetCtpForPeer(const uint8_t peer_eid[kEidBytes], uint64_t* tp_handle) const {
    if (peer_eid == nullptr || tp_handle == nullptr || get_tp_list_ == nullptr || context_ == nullptr) {
      return false;
    }
    return urma::QueryTp(get_tp_list_, context_, peer_eid, tp_handle);
  }

  urma_target_jetty_t* ImportJettyEx(const uint8_t key[kQpKeyBytes], uint32_t token_value,
                                     uint64_t local_tp, uint64_t peer_tp, uint32_t local_psn,
                                     uint32_t peer_psn) const {
    if (key == nullptr || token_value == 0U || local_tp == 0U || peer_tp == 0U || local_psn == 0U ||
        peer_psn == 0U || import_jetty_ex_ == nullptr || context_ == nullptr) {
      return nullptr;
    }
    auto* target = urma::ImportJetty(import_jetty_ex_, context_, key, token_value,
                                     local_tp, peer_tp, local_psn, peer_psn);
    if (!target) Log("[KVAF_CPU] urma_import_jetty_ex failed errno=%d\n", errno);
    return target;
  }

 private:
  const std::uint64_t generation_{NewBindingGeneration()};
  std::string selected_device_name_;
  uint32_t eid_index_ = 0U;
  urma_device_t* device_ = nullptr;
  urma_context_t* context_ = nullptr;
  urma::GetTpList get_tp_list_ = nullptr;
  urma::ImportJettyEx import_jetty_ex_ = nullptr;
};

struct UrmaCandidate : CpuUrmaCandidate {
  uint32_t id = 0U;
  uint32_t device_id = 0U;
  bool unavailable = false;
  std::unique_ptr<UrmaResources> resources;
};

class UrmaResourcePool {
 public:
  ~UrmaResourcePool() { Shutdown(); }

  bool Initialize(const std::shared_ptr<CpuUrmaDiscovery>& discovery) {
    const Status status = discovery->Initialize();
    if (!status.ok()) {
      Log("[KVAF_CPU] candidate discovery failed: %s\n", status.message().c_str());
      return false;
    }
    discovery_ = discovery;
    for (const auto& discovered : discovery_->candidates()) {
      UrmaCandidate candidate;
      static_cast<CpuUrmaCandidate&>(candidate) = discovered;
      candidates_.push_back(std::move(candidate));
    }
    uint32_t device_id = 0U;
    std::string previous_device;
    for (uint32_t index = 0U; index < candidates_.size(); ++index) {
      UrmaCandidate& candidate = candidates_[index];
      candidate.id = index;
      if (index != 0U && candidate.device_name != previous_device) ++device_id;
      candidate.device_id = device_id;
      previous_device = candidate.device_name;
      Log("[KVAF_CPU] CANDIDATE_DISCOVERED id=%u device_id=%u ub_device=%s "
          "eid_index=%u eid=", candidate.id, candidate.device_id,
          candidate.device_name.c_str(), candidate.eid_index);
      for (uint8_t byte : candidate.eid) {
        std::fprintf(stderr, "%02x", byte);
      }
      std::fprintf(stderr, "\n");
    }
    return true;
  }

  uint32_t DeviceCount() const {
    uint32_t count = 0U;
    std::string previous;
    for (const auto& candidate : candidates_) {
      if (candidate.device_name != previous) ++count;
      previous = candidate.device_name;
    }
    return count;
  }

  uint32_t CandidateCount() const {
    return static_cast<uint32_t>(candidates_.size());
  }

  const std::vector<UrmaCandidate>& candidates() const { return candidates_; }
  bool GetInfo(uint32_t candidate_id, UrmaCandidate* info) const {
    if (info == nullptr || candidate_id >= candidates_.size()) return false;
    *info = UrmaCandidate{};
    info->id = candidates_[candidate_id].id;
    info->device_id = candidates_[candidate_id].device_id;
    info->device_name = candidates_[candidate_id].device_name;
    info->eid_index = candidates_[candidate_id].eid_index;
    info->eid = candidates_[candidate_id].eid;
    return true;
  }

  UrmaResources* Get(uint32_t candidate_id) {
    if (candidate_id >= candidates_.size()) {
      Log("[KVAF_CPU] CANDIDATE_REJECTED id=%u reason=out_of_range count=%zu\n", candidate_id,
          candidates_.size());
      return nullptr;
    }
    UrmaCandidate& candidate = candidates_[candidate_id];
    if (candidate.resources != nullptr) {
      return candidate.unavailable ? nullptr : candidate.resources.get();
    }
    if (candidate.unavailable) {
      Log("[KVAF_CPU] CANDIDATE_REJECTED id=%u reason=initialization_failed\n", candidate_id);
      return nullptr;
    }
    auto resources = std::make_unique<UrmaResources>();
    if (!resources->Initialize(candidate.device_name, candidate.eid_index)) {
      candidate.unavailable = true;
      candidate.resources = std::move(resources);
      Log("[KVAF_CPU] CANDIDATE_UNAVAILABLE id=%u ub_device=%s eid_index=%u\n", candidate.id,
          candidate.device_name.c_str(), candidate.eid_index);
      return nullptr;
    }
    if (std::memcmp(resources->context()->eid.raw, candidate.eid.data(), candidate.eid.size()) != 0) {
      candidate.unavailable = true;
      candidate.resources = std::move(resources);
      Log("[KVAF_CPU] CANDIDATE_UNAVAILABLE id=%u reason=eid_changed ub_device=%s eid_index=%u\n",
          candidate.id, candidate.device_name.c_str(), candidate.eid_index);
      return nullptr;
    }
    candidate.resources = std::move(resources);
    return candidate.resources.get();
  }

 public:
  bool Shutdown() {
    for (auto& candidate : candidates_)
      if (candidate.resources && !candidate.resources->Shutdown()) return false;
    candidates_.clear();
    discovery_.reset();
    return true;
  }

 private:
  std::shared_ptr<CpuUrmaDiscovery> discovery_;
  std::vector<UrmaCandidate> candidates_;
};

// Kept within a single allocation. Session creation synchronizes discovery
// and context setup here; data-plane calls continue on independent sessions.
class SharedUrmaMemory {
 public:
  SharedUrmaMemory(CpuRuntimeOptions options, std::shared_ptr<CpuUrmaDiscovery> pull_discovery,
                   void* memory, std::uint64_t bytes, std::size_t mapped_bytes,
                   std::uint64_t epoch, std::uint64_t allocation)
      : options_(std::move(options)), memory_(memory), bytes_(bytes), mapped_bytes_(mapped_bytes),
        epoch_(epoch), allocation_(allocation), generation_(NewBindingGeneration()),
        pull_discovery_(std::move(pull_discovery)) {}
  std::size_t mapped_bytes() const { return mapped_bytes_; }
  std::uint64_t registration_bytes() const {
    return CpuDdrRegistrationBytes(bytes_, mapped_bytes_, options_.align_capacity);
  }
  Status Initialize(const CpuRuntimeOptions& options, const std::shared_ptr<CpuUrmaDiscovery>& discovery) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (closing_) return Status::InvalidState("CPU URMA memory pool is closing");
    if (options.ub_device != options_.ub_device || options.has_eid_index != options_.has_eid_index ||
        (options.has_eid_index && options.eid_index != options_.eid_index))
      return Status::InvalidArgument("CPU URMA memory pool endpoint configuration mismatch");
    if (!attempted_) {
      attempted_ = true;
      ready_ = resources.Initialize(discovery);
    }
    return ready_ ? Status::OK() : Status::Internal("shared CPU URMA discovery failed; close pool");
  }
  UrmaResources* RouteResources(std::uint32_t candidate) {
    std::lock_guard<std::mutex> lock(mutex_);
    return ready_ && !closing_ ? resources.Get(candidate) : nullptr;
  }
  Status Acquire(std::uint32_t candidate, void* memory, std::uint64_t bytes,
                 UrmaResources** context, std::shared_ptr<CpuDdrRegistration>* lease) {
    CpuDdrRegistrationPool::Key key;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (closing_ || !ready_) return Status::InvalidState("CPU URMA memory pool is unavailable");
      if (memory != memory_ || bytes != bytes_)
        return Status::InvalidArgument("CPU URMA allocation identity mismatch");
      *context = resources.Get(candidate);
      if (!*context) return Status::Internal("shared CPU URMA context initialization failed");
      key.epoch = epoch_; key.allocation = allocation_; key.allocation_generation = generation_;
      key.context = reinterpret_cast<std::uintptr_t>((*context)->context());
      key.context_generation = (*context)->generation();
      key.base = reinterpret_cast<std::uintptr_t>(memory_);
      // A short registration can prevent the IOMMU from mapping the final HugeTLB page in full.
      key.bytes = registration_bytes(); key.candidate = candidate;
      key.flags = CpuDdrRegistration::Flags().value;
      key.token = 2;  // Per-allocation credential; ownership is not process-global.
      std::memcpy(key.eid.data(), (*context)->context()->eid.raw, key.eid.size());
    }
    return registrations_.Acquire(key, lease);
  }
  Status Close() {
    std::lock_guard<std::mutex> lock(mutex_);
    closing_ = true;
    auto status = offload::CloseUrmaDestination(pull_destination_);
    if (!status.ok()) return status;
    pull_destination_.reset();
    status = registrations_.Close();
    if (!status.ok()) return status;
    if (!pull_resources_.Shutdown() || !resources.Shutdown())
      return Status::Internal("shared CPU URMA context close failed");
    ready_ = false;
    return Status::OK();
  }
  Status PreparePull(std::uint32_t candidate, std::uint32_t token,
                     std::uint64_t logical_bytes, peer::PeerRegion* out) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (closing_ || !out || !logical_bytes || logical_bytes > bytes_)
      return Status::InvalidArgument("invalid CPU Pull destination range");
    if (pull_destination_)
      return Status::InvalidState("CPU Pull destination already prepared");
    if (pull_resources_.CandidateCount() == 0 && !pull_resources_.Initialize(pull_discovery_))
      return Status::Internal("CPU Pull candidate discovery failed");
    auto* context = pull_resources_.Get(candidate);
    if (!context) return Status::Internal("CPU Pull context initialization failed");
    pull_context_ = context->context();
    pull_bytes_ = logical_bytes;
    pull_token_ = token;
    // CPU READ destination requires LOCAL_WRITE/non_pin=0. Ordinary remote
    // access uses a different flags profile and retains its own registration.
    pull_destination_ = offload::CreateUrmaDestination(pull_context_, memory_, pull_bytes_, token);
    auto status = offload::PrepareUrmaDestination(pull_destination_);
    if (!status.ok()) return status;
    *out = {};
    out->base = reinterpret_cast<std::uintptr_t>(memory_);
    out->length = logical_bytes;
    out->token_value = token;
    std::memcpy(out->eid.data(), pull_context_->eid.raw, out->eid.size());
    pull_ready_ = true;
    return Status::OK();
  }
  std::unique_ptr<offload::Backend> CreatePullBackend(std::shared_ptr<void> lease) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (closing_ || !pull_ready_) return {};
    return offload::CreateBorrowedUrmaBackend(pull_context_, memory_, pull_bytes_,
        pull_token_, std::move(lease), pull_destination_);
  }
  UrmaResourcePool resources;
 private:
  CpuRuntimeOptions options_;
  void* memory_;
  std::uint64_t bytes_;
  const std::size_t mapped_bytes_;
  std::uint64_t epoch_, allocation_, generation_;
  bool attempted_{false}, ready_{false}, closing_{false};
  std::mutex mutex_;
  CpuDdrRegistrationPool registrations_;
  std::shared_ptr<CpuUrmaDiscovery> pull_discovery_;
  UrmaResourcePool pull_resources_;
  std::shared_ptr<offload::UrmaDestination> pull_destination_;
  urma_context_t* pull_context_{nullptr};
  std::uint64_t pull_bytes_{0};
  std::uint32_t pull_token_{0};
  bool pull_ready_{false};
};

using Channel = cpu_runtime_detail::UrmaChannel;

peer::GatherWaitMode ToGatherWaitMode(CpuGatherMode mode) {
  switch (mode) {
    case CpuGatherMode::kAdaptive: return peer::GatherWaitMode::kAdaptive;
    case CpuGatherMode::kActive: return peer::GatherWaitMode::kActive;
    case CpuGatherMode::kPassive: return peer::GatherWaitMode::kPassive;
  }
  return peer::GatherWaitMode::kPassive;
}

class CpuGatherWorker {
 public:
  CpuGatherWorker(void* memory, uint64_t base, uint64_t bytes,
                  std::size_t threads, std::size_t min_bytes,
                  CpuGatherMode mode, uint64_t control_address = 0U,
                  void* workspace_memory = nullptr, uint64_t workspace_base = 0U,
                  uint64_t workspace_bytes = 0U, uint64_t session_id = 0U,
                  uint32_t lane = 0U, bool affinity = false, std::size_t cpu_offset = 0U,
                  peer::GatherReadMode read_mode = peer::GatherReadMode::kAicpu)
      : memory_(static_cast<std::uint8_t*>(workspace_memory ? workspace_memory : memory)),
        base_(workspace_memory ? workspace_base : base),
        bytes_(workspace_memory ? workspace_bytes : bytes),
        control_(reinterpret_cast<peer::GatherControl*>(memory_ +
            (control_address ? control_address - base_ : peer::GatherControlOffset(bytes_)))),
        executor_(memory, base, threads, min_bytes, ToGatherWaitMode(mode), memory_, base_,
                  affinity, cpu_offset, read_mode), mode_(mode),
        session_id_(session_id), lane_(lane),
        max_spans_(read_mode == peer::GatherReadMode::kAiv ? peer::kMaxGatherSpans : UINT32_MAX),
        allow_request_profiles_(read_mode == peer::GatherReadMode::kAicpu) {
    const char* profile = std::getenv("KVAF_GATHER_PROFILE");
    profile_threads_ = profile && std::strcmp(profile, "1") == 0;
    if (profile_threads_) SetProfiling(true);
    std::memset(control_, 0, sizeof(*control_));
    peer::GatherBarrier();
    worker_ = std::thread(&CpuGatherWorker::Run, this);
  }
  ~CpuGatherWorker() {
    stop_.store(true, std::memory_order_release);
    worker_.join();
    DumpProfiles();
  }
 private:
  struct ProfileSample {
    uint64_t sequence{}, observed_ns{}, done_ns{}, notify_poll_window_ns{};
    uint64_t start_ack_ns{}, prepare_ns{}, copy_ns{}, ack_ns{};
    std::size_t active_threads{};
    peer::GatherDescriptorHeader header{};
    peer::CpuGatherCopyProfile copy{};
    std::vector<peer::CpuGatherThreadProfile> threads;
    bool valid{}, notify_poll_window_valid{};
  };

  bool RequestProfiling(uint64_t address) const {
    if (!allow_request_profiles_ || address % 64U != 0U ||
        !peer::GatherRange(base_, peer::GatherControlOffset(bytes_), address,
                           sizeof(peer::GatherDescriptorHeader)))
      return false;
    uint64_t magic{};
    std::memcpy(&magic, memory_ + (address - base_), sizeof(magic));
    return magic == (kGatherChunkedPullMagic | kGatherProfileFlag);
  }

  void SetProfiling(bool enabled) {
    if (enabled == profile_enabled_) return;
    if (enabled) {
      if (profile_samples_.empty()) {
        constexpr std::size_t kSamplesPerLane = 512U;
        profile_samples_.resize(kSamplesPerLane);
        for (auto& sample : profile_samples_) sample.threads.resize(executor_.MaxThreads());
      }
      executor_.EnableProfiling();
    } else {
      executor_.DisableProfiling();
    }
    profile_enabled_ = enabled;
  }

  void DumpProfiles() const {
    if (profile_samples_.empty()) return;
    const auto capacity = profile_samples_.size();
    const auto oldest = (profile_next_ + capacity - profile_count_) % capacity;
    Log("CPU_GATHER_PROFILE_BUFFER session=%" PRIu64 " lane=%u samples=%zu capacity=%zu"
        " dropped=%zu retention=%s\n", session_id_, lane_, profile_count_, capacity,
        profile_dropped_, recent_samples_ ? "recent" : "first");
    std::size_t valid_samples = 0;
    uint64_t copy_ns = 0, addr_wait_ns = 0, memcpy_ns = 0, group_sync_ns = 0;
    for (std::size_t index = 0U; index < profile_count_; ++index) {
      const auto& sample = profile_samples_[(oldest + index) % capacity];
      const auto& copy = sample.copy;
      peer::CpuGatherThreadProfile latest{};
      if (sample.active_threads)
        latest = *std::max_element(sample.threads.begin(), sample.threads.begin() + sample.active_threads,
            [](const auto& a, const auto& b) { return a.done_ns < b.done_ns; });
      const auto coordinator_sync_ns = sample.valid ? sample.threads[0].group_sync_ns : 0U;
      const auto first_ready_ns = copy.first_ready_ns ? copy.first_ready_ns :
          (sample.header.magic & kGatherProfileFlag) ? sample.done_ns : 0U;
      if (sample.valid) {
        ++valid_samples;
        copy_ns += sample.copy_ns;
        addr_wait_ns += latest.addr_wait_ns;
        memcpy_ns += latest.memcpy_ns;
        group_sync_ns += coordinator_sync_ns;
      }
      Log("CPU_GATHER_PROFILE session=%" PRIu64 " lane=%u sequence=%" PRIu64
          " staging_address=%" PRIu64
          " rows=%u bytes=%u active_threads=%zu prepare_ns=%" PRIu64
          " copy_ns=%" PRIu64 " ack_ns=%" PRIu64 " total_ns=%" PRIu64
          " observed_ns=%" PRIu64 " done_ns=%" PRIu64
          " start_ack_ns=%" PRIu64 " notify_poll_window_ns=%" PRIu64
          " notify_poll_window_valid=%u dispatch_to_copy_ns=%" PRIu64
          " join_wait_ns=%" PRIu64 " last_thread_addr_wait_ns=%" PRIu64
          " last_thread_memcpy_ns=%" PRIu64 " coordinator_group_sync_ns=%" PRIu64
          " first_ready_delay_ns=%" PRIu64 " result=%s\n",
          session_id_, lane_, sample.sequence, sample.header.staging_address,
          sample.header.span_count, sample.header.total_bytes,
          sample.active_threads, sample.prepare_ns, sample.copy_ns, sample.ack_ns,
          sample.done_ns - sample.observed_ns, sample.observed_ns, sample.done_ns,
          sample.start_ack_ns, sample.notify_poll_window_ns,
          sample.notify_poll_window_valid ? 1U : 0U,
          sample.valid ? copy.begin_ns - copy.publish_ns : 0U,
          sample.valid ? copy.done_ns - copy.coordinator_done_ns : 0U,
          latest.addr_wait_ns, latest.memcpy_ns,
          coordinator_sync_ns,
          sample.valid && first_ready_ns ? first_ready_ns - sample.observed_ns : 0U,
          sample.valid ? "ok" : "error");
      if (!profile_threads_) continue;
      for (std::size_t worker = 0U; worker < sample.active_threads; ++worker) {
        const auto& thread = sample.threads[worker];
        Log("CPU_GATHER_THREAD_PROFILE session=%" PRIu64 " lane=%u sequence=%" PRIu64
            " worker=%zu tid=%" PRIu64 " cpu=%d wait_path=%u bytes=%" PRIu64
            " ready_ns=%" PRIu64 " start_ns=%" PRIu64 " done_ns=%" PRIu64
            " ready_delay_ns=%" PRIu64 " start_delay_ns=%" PRIu64
            " copy_ns=%" PRIu64 " barrier_ns=%" PRIu64 " work_ns=%" PRIu64
            " thread_cpu_ns=%" PRIu64 " cpu_time_valid=%u progress_publications=%" PRIu64 "\n",
            session_id_, lane_, sample.sequence, worker, thread.tid, thread.cpu,
            thread.wait_path ? 1U : 0U, thread.bytes, thread.ready_ns, thread.start_ns, thread.done_ns,
            thread.ready_ns - copy.publish_ns, thread.start_ns - copy.begin_ns,
            thread.copy_done_ns - thread.start_ns, thread.done_ns - thread.copy_done_ns,
            thread.done_ns - thread.start_ns, thread.thread_cpu_ns,
            thread.cpu_time_valid ? 1U : 0U, thread.progress_publications);
      }
    }
    if (recent_samples_ && valid_samples) {
      Log("CPU_GATHER_PROFILE_SUMMARY session=%" PRIu64 " lane=%u samples=%zu copy_mean_ns=%" PRIu64
          " last_thread_addr_wait_mean_ns=%" PRIu64 " last_thread_memcpy_mean_ns=%" PRIu64
          " coordinator_group_sync_mean_ns=%" PRIu64 "\n",
          session_id_, lane_, valid_samples, copy_ns / valid_samples, addr_wait_ns / valid_samples,
          memcpy_ns / valid_samples, group_sync_ns / valid_samples);
    }
  }

  void Run() {
    executor_.BindWorker(0U);
    std::uint64_t last = 0U;
    uint64_t last_idle_poll_ns = 0U;
    uint32_t poll_count = 0U;
    while (!stop_.load(std::memory_order_acquire)) {
      // One timestamped idle poll in 256, rather than a clock read on every
      // spin. The resulting window bounds local visibility-to-observation;
      // it cannot measure the remote publish-to-visibility delay.
      const auto poll_start = profile_enabled_ && (poll_count++ & 255U) == 0U
          ? BatchGetProfileNowNs() : 0U;
      const auto sequence = __atomic_load_n(&control_->notify, __ATOMIC_ACQUIRE);
      if (!sequence || sequence == last || (sequence & peer::kGatherErrorBit)) {
        if (poll_start != 0U) last_idle_poll_ns = poll_start;
        if (mode_ == CpuGatherMode::kPassive)
          std::this_thread::sleep_for(std::chrono::microseconds(20));
        else
          peer::GatherSpinPause();
        continue;
      }
      last = sequence;
      const auto address = __atomic_load_n(&control_->command, __ATOMIC_ACQUIRE);
      const bool request_profile = RequestProfiling(address);
      recent_samples_ |= request_profile;
      SetProfiling(profile_threads_ || request_profile);
      const auto service_start = profile_enabled_ ? BatchGetProfileNowNs() : 0U;
      const auto notify_poll_window = last_idle_poll_ns != 0U
          ? service_start - last_idle_poll_ns : 0U;
      const bool notify_poll_window_valid = last_idle_poll_ns != 0U;
      last_idle_poll_ns = 0U;
      poll_count = 0U;
      __atomic_store_n(&control_->ack, peer::GatherStartedAck(sequence), __ATOMIC_RELEASE);
      peer::GatherBarrier();
      const auto start_ack_end = profile_enabled_ ? BatchGetProfileNowNs() : 0U;
      bool valid = false;
      std::size_t active_threads = 0U;
      uint64_t prepare_ns = 0U, copy_ns = 0U;
      peer::GatherDescriptorHeader profile_header{};
      try {
        {
          BatchGetProfileScope timer(profile_enabled_ ? &prepare_ns : nullptr);
          active_threads = executor_.PrepareDirect(bytes_, address, sequence, max_spans_,
                                                   control_, &stop_);
        }
        valid = active_threads != 0U;
        if (valid) {
          // PrepareDirect validated the address/header; the caller retains this
          // descriptor until the final ACK. Never dereference an invalid request
          // just to obtain profile metadata.
          if (profile_enabled_)
            std::memcpy(&profile_header, memory_ + (address - base_), sizeof(profile_header));
          BatchGetProfileScope timer(profile_enabled_ ? &copy_ns : nullptr);
          valid = executor_.Copy();
        }
      } catch (const std::exception& error) {
        Log("[KVAF_CPU] GatherRead failed: %s\n", error.what());
        valid = false;
      }
      const auto ack_start = profile_enabled_ ? BatchGetProfileNowNs() : 0U;
      peer::GatherDescriptorHeader* header = nullptr;
      if (valid || (address % 64U == 0U &&
          peer::GatherRange(base_, peer::GatherControlOffset(bytes_), address,
                            sizeof(*header)))) {
        header = reinterpret_cast<peer::GatherDescriptorHeader*>(memory_ + (address - base_));
      }
      peer::FinishGatherCopy(*control_, sequence, valid, header);
      if (profile_enabled_) {
        const auto service_end = BatchGetProfileNowNs();
        // Preallocated, bounded storage: logging here could delay observation
        // of the next notify. Flush only when this lane is stopped/released.
        if (profile_count_ < profile_samples_.size() || recent_samples_) {
          auto& sample = profile_samples_[profile_next_];
          profile_next_ = (profile_next_ + 1U) % profile_samples_.size();
          if (profile_count_ < profile_samples_.size())
            ++profile_count_;
          else
            ++profile_dropped_;
          sample.sequence = sequence;
          sample.observed_ns = service_start;
          sample.done_ns = service_end;
          sample.notify_poll_window_ns = notify_poll_window;
          sample.notify_poll_window_valid = notify_poll_window_valid;
          sample.start_ack_ns = start_ack_end - service_start;
          sample.prepare_ns = prepare_ns;
          sample.copy_ns = copy_ns;
          sample.ack_ns = service_end - ack_start;
          sample.header = profile_header;
          sample.valid = valid;
          sample.active_threads = valid ? active_threads : 0U;
          if (valid) {
            sample.copy = executor_.CopyProfile();
            std::copy_n(executor_.ThreadProfiles().begin(), active_threads, sample.threads.begin());
          }
        } else {
          ++profile_dropped_;
        }
      }
    }
  }
  std::uint8_t* memory_;
  std::uint64_t base_, bytes_;
  peer::GatherControl* control_;
  peer::CpuGatherExecutor executor_;
  CpuGatherMode mode_;
  uint64_t session_id_;
  uint32_t lane_, max_spans_;
  bool allow_request_profiles_, profile_enabled_{false}, profile_threads_{false}, recent_samples_{false};
  std::vector<ProfileSample> profile_samples_;
  std::size_t profile_count_{}, profile_next_{}, profile_dropped_{};
  std::atomic<bool> stop_{false};
  std::thread worker_;
};

struct GatherRoute {
  UrmaResources* resources{};
  std::unique_ptr<CpuDdrRegistration> registration;
  std::vector<Channel> channels;
};

struct GatherWorkspace {
  std::map<uint32_t, GatherRoute> routes;
  void* memory = nullptr;
  std::size_t mapped_bytes = 0U;
  uint64_t bytes = 0U, base = 0U;
  uint32_t window_capacity = 0U, token_bytes = 0U, workers = 0U;
  bool read_only = false;
  std::unique_ptr<CpuDdrRegistration> registration;
};

struct Region {
  uint64_t id = 0U;
  uint32_t candidate_id = 0U;
  UrmaResources* resources = nullptr;
  void* memory = nullptr;
  std::size_t mapped_bytes = 0U;
  bool borrowed = false;
  uint64_t bytes = 0U;
  uint64_t base = 0U;
  std::shared_ptr<CpuDdrRegistration> registration;
  bool shared_registration{false};
  std::unique_ptr<GatherWorkspace> gather_workspace;
  std::vector<Channel> channels;
  std::unique_ptr<CpuGatherWorker> gather;
  std::vector<std::unique_ptr<CpuGatherWorker>> gather_lanes;
  std::unique_ptr<cpu_push::Worker> push;
  std::unique_ptr<cpu_push::aiv::Worker> aiv_push;

  bool HasPush() const { return push || aiv_push; }
};

class CpuService {
 public:
  CpuService(UrmaResourcePool* resource_pool, std::size_t gather_threads,
             std::size_t min_bytes_per_thread, bool gather_affinity,
             CpuGatherMode gather_mode,
             CpuMemoryPageMode memory_page_mode, bool align_capacity,
             bool device_filter_applied, uint64_t& next_session,
             std::shared_ptr<SharedUrmaMemory> shared_memory = {})
      : resource_pool_(resource_pool), shared_memory_(std::move(shared_memory)), gather_threads_(gather_threads),
        min_bytes_per_thread_(min_bytes_per_thread),
        gather_affinity_(gather_affinity), gather_mode_(gather_mode),
        memory_page_mode_(memory_page_mode), align_capacity_(align_capacity),
        device_filter_applied_(device_filter_applied), next_region_id_(next_session) {}
  ~CpuService() { ReleaseAll(); }

  uint32_t CandidateCount() const {
    return resource_pool_ == nullptr ? 0U : resource_pool_->CandidateCount();
  }

  uint32_t DeviceCount() const {
    return resource_pool_ == nullptr ? 0U : resource_pool_->DeviceCount();
  }

  bool DeviceFilterApplied() const { return device_filter_applied_; }

  Result GetCandidateInfo(uint32_t candidate_id, peer::CandidateEidResponse& record) const {
    if (resource_pool_ == nullptr) {
      return Result::kInvalidRequest;
    }
    UrmaCandidate candidate{};
    if (!resource_pool_->GetInfo(candidate_id, &candidate)) {
      return Result::kNotFound;
    }
    if (candidate.device_name.empty() ||
        candidate.device_name.size() >= kDeviceNameBytes) {
      return Result::kResourceError;
    }
    record.info.candidate_id = candidate.id;
    record.info.device_id = candidate.device_id;
    record.info.eid_index = candidate.eid_index;
    std::copy(candidate.eid.begin(), candidate.eid.end(), record.eid);
    std::memcpy(record.info.device_name, candidate.device_name.c_str(),
                candidate.device_name.size());
    return Result::kOk;
  }

  Result Allocate(uint64_t bytes, uint64_t slot_size, uint32_t candidate_id,
                  AllocateRegionResponse* response, void* borrowed = nullptr) {
    if (response == nullptr || bytes == 0U || slot_size == 0U || bytes % slot_size != 0U ||
        bytes > std::numeric_limits<size_t>::max() || resource_pool_ == nullptr) {
      return Result::kInvalidRequest;
    }
    UrmaResources* resources = nullptr;
    if (!borrowed || !shared_memory_) {
      resources = resource_pool_->Get(candidate_id);
      if (!resources) return Result::kResourceError;
    }
    auto region = std::make_unique<Region>();
    const uint64_t id = next_region_id_++;
    region->id = id;
    auto fail = [&] {
      if (!ReleaseRegion(region.get())) regions_.emplace(id, std::move(region));
      return Result::kResourceError;
    };
    region->candidate_id = candidate_id;
    region->resources = resources;
    region->bytes = bytes;
    region->borrowed = borrowed != nullptr;
    region->memory = borrowed;
    if (!borrowed && !AllocateMemory(region->memory, bytes, region->mapped_bytes)) {
      return fail();
    }
    region->bytes = bytes;
    if (!borrowed && bytes >= 64U)
      std::memset(static_cast<uint8_t*>(region->memory) + peer::GatherControlOffset(bytes), 0, 64U);
    Status registered;
    const auto registration_bytes = borrowed && shared_memory_ ? shared_memory_->registration_bytes()
        : CpuDdrRegistrationBytes(bytes, region->mapped_bytes, align_capacity_);
    if (borrowed && shared_memory_) {
      region->shared_registration = true;
      registered = shared_memory_->Acquire(candidate_id, borrowed, bytes, &resources, &region->registration);
      region->resources = resources;
    } else {
      region->registration = std::make_shared<CpuDdrRegistration>();
      registered = region->registration->Register(resources->context(), region->memory,
          registration_bytes, NextToken());
    }
    if (!registered.ok()) {
      Log("[KVAF_CPU] REGION_ALLOCATE_FAILED base=%p bytes=%" PRIu64 " error=%s\n",
          region->memory, bytes, registered.message().c_str());
      return fail();
    }

    region->base =
        borrowed ? reinterpret_cast<std::uint64_t>(borrowed) : region->registration->segment()->seg.ubva.va;
    const auto descriptor = region->registration->Describe(id);
    response->session_id = descriptor.session_id;
    response->peer_base = descriptor.registered_address;
    // The advertised extent is the logical range used by session bounds checks.
    response->peer_length = bytes;
    response->token_id = descriptor.token_id;
    response->token_value = descriptor.token_value;
    response->segment_key_bytes = descriptor.key_bytes;
    std::memcpy(response->peer_eid, descriptor.eid.data(), kEidBytes);
    std::memcpy(response->segment_key, descriptor.key.data(), descriptor.key_bytes);
    if (response->peer_base == 0U || response->token_id == 0U) {
      Log("[KVAF_CPU] REGION_ALLOCATE_FAILED stage=region_descriptor base=0x%" PRIx64
          " token_id=0x%x\n",
        response->peer_base, response->token_id);
      return fail();
    }
    const auto& allocated = *regions_.emplace(id, std::move(region)).first->second;
    const auto mapped_bytes = allocated.shared_registration ? shared_memory_->mapped_bytes() : allocated.mapped_bytes;
    const auto backing_bytes = mapped_bytes ? static_cast<std::uint64_t>(mapped_bytes) : bytes;
    const std::string page_mode = borrowed ? "shared" : CpuMemoryPageModeName(memory_page_mode_);
    Log("[KVAF_CPU] REGION_ALLOCATED session=%" PRIu64 " candidate=%u ub_device=%s eid_index=%u "
        "bytes=%" PRIu64 " base=0x%" PRIx64 " token_id=0x%x reg_flags=0x%x page_mode=%s "
        "memory=%p backing_bytes=%" PRIu64 " capacity_aligned=%s registered_bytes=%" PRIu64 "\n",
        id, candidate_id, resources->device_name().c_str(), resources->eid_index(), bytes,
        response->peer_base, response->token_id, CpuDdrRegistration::Flags().value, page_mode.c_str(),
        allocated.memory, backing_bytes, registration_bytes > bytes ? "yes" : "no", descriptor.registered_bytes);
    return Result::kOk;
  }

  Result PrepareGatherWorkspace(uint64_t session_id, uint64_t bytes,
                                AllocateRegionResponse* response) {
    const auto found = regions_.find(session_id);
    if (found == regions_.end()) return Result::kNotFound;
    auto& region = *found->second;
    if (!response || bytes < 128U || bytes % 64U ||
        bytes > std::numeric_limits<std::size_t>::max())
      return Result::kInvalidRequest;
    if (region.HasPush()) return Result::kInvalidRequest;
    if (!region.gather_workspace) {
      // Never move a running legacy worker's descriptor/control addresses.
      if (region.gather || !region.gather_lanes.empty()) return Result::kResourceError;
      region.gather_workspace = std::make_unique<GatherWorkspace>();
      region.gather_workspace->bytes = bytes;
    }
    auto& workspace = *region.gather_workspace;
    if (bytes > workspace.bytes) return Result::kInvalidRequest;
    if (!workspace.base && !workspace.registration &&
        !AllocateMemory(workspace.memory, workspace.bytes, workspace.mapped_bytes))
      return Result::kResourceError;
    if (!workspace.base) {
      // A failed registration can retain a token. Retire it before retrying,
      // keeping its memory and context alive if retirement itself fails.
      if (workspace.registration && !workspace.registration->Close().ok())
        return Result::kResourceError;
      workspace.registration = std::make_unique<CpuDdrRegistration>();
      auto status = workspace.registration->Register(region.resources->context(), workspace.memory,
          workspace.bytes, region.registration->token_value());
      if (!status.ok()) {
        Log("[KVAF_CPU] GATHER_WORKSPACE_PREPARE_FAILED session=%" PRIu64 " error=%s\n",
            session_id, status.message().c_str());
        return Result::kResourceError;
      }
      const auto descriptor = workspace.registration->Describe(session_id);
      if (!descriptor.registered_address || !descriptor.token_id) return Result::kResourceError;
      workspace.base = descriptor.registered_address;
      std::memset(static_cast<std::uint8_t*>(workspace.memory) +
                      peer::GatherControlOffset(workspace.bytes), 0, 64U);
      Log("[KVAF_CPU] GATHER_WORKSPACE_READY session=%" PRIu64 " bytes=%" PRIu64
          " base=0x%" PRIx64 "\n", session_id, workspace.bytes, workspace.base);
    }
    const auto descriptor = workspace.registration->Describe(session_id);
    response->session_id = session_id;
    response->peer_base = workspace.base;
    response->peer_length = workspace.bytes;
    response->token_id = descriptor.token_id;
    response->token_value = descriptor.token_value;
    response->segment_key_bytes = descriptor.key_bytes;
    std::memcpy(response->peer_eid, descriptor.eid.data(), kEidBytes);
    std::memcpy(response->segment_key, descriptor.key.data(), descriptor.key_bytes);
    return Result::kOk;
  }

  Result PrepareGatherRoute(uint64_t session, uint32_t candidate, AllocateRegionResponse* response) {
    const auto found = regions_.find(session);
    if (found == regions_.end() || !found->second->gather_workspace) return Result::kNotFound;
    auto& region = *found->second;
    auto& workspace = *region.gather_workspace;
    if (!workspace.base) return Result::kInvalidRequest;
    auto* resources = region.resources;
    if (candidate != region.candidate_id)
      resources = shared_memory_ ? shared_memory_->RouteResources(candidate) : resource_pool_->Get(candidate);
    if (!resources) return Result::kNotFound;
    auto& route = workspace.routes[candidate];
    auto* registration = workspace.registration.get();
    if (candidate != region.candidate_id) {
      if (!route.resources) {
        if (route.registration && !route.registration->Close().ok()) return Result::kResourceError;
        route.registration = std::make_unique<CpuDdrRegistration>();
        if (!route.registration->Register(resources->context(), workspace.memory, workspace.bytes,
                                          region.registration->token_value()).ok()) return Result::kResourceError;
      }
      registration = route.registration.get();
    }
    route.resources = resources;
    const auto d = registration->Describe(session);
    response->session_id = session;
    response->peer_base = d.registered_address;
    response->peer_length = workspace.bytes;
    response->token_id = d.token_id;
    response->token_value = d.token_value;
    response->segment_key_bytes = d.key_bytes;
    std::copy_n(d.eid.data(), kEidBytes, response->peer_eid);
    std::copy_n(d.key.data(), d.key_bytes, response->segment_key);
    return Result::kOk;
  }

  Result PrepareGatherWindow(const peer::PrepareGatherWindowRequest& request,
                             peer::PrepareGatherWindowResponse* response) {
    if (!response) return Result::kInvalidRequest;
    const auto found = regions_.find(request.session_id);
    if (found == regions_.end()) return Result::kNotFound;
    const auto alignment = CpuDdrBackingAlignment(memory_page_mode_);
    if (!alignment) return Result::kInvalidRequest;
    const auto capacity = GatherWindowCapacity(request.token_bytes, request.workers, request.budget, alignment);
    if (!capacity) return Result::kInvalidRequest;
    const bool read_only = request.header.version == peer::kAicpuReadOnlyWindowVersion;
    const auto bytes = GatherRemoteWorkspaceBytes(request.token_bytes, request.workers, capacity);
    auto& region = *found->second;
    const bool new_window = !region.gather_workspace || !region.gather_workspace->window_capacity;
    if ((read_only || region.gather_workspace) && new_window &&
        (region.gather || !region.gather_lanes.empty()))
      return Result::kResourceError;
    if (region.gather_workspace &&
        (region.gather_workspace->bytes != bytes ||
         (region.gather_workspace->window_capacity &&
          (region.gather_workspace->window_capacity != capacity ||
           region.gather_workspace->token_bytes != request.token_bytes ||
           region.gather_workspace->workers != request.workers ||
           region.gather_workspace->read_only != read_only))))
      return Result::kInvalidRequest;
    const auto result = PrepareGatherWorkspace(request.session_id, bytes, &response->workspace);
    if (result != Result::kOk) return result;
    auto& workspace = *region.gather_workspace;
    response->backing_bytes = workspace.mapped_bytes ? workspace.mapped_bytes : workspace.bytes;
    if (request.budget && response->backing_bytes > request.budget) return Result::kResourceError;
    if (read_only && new_window) {
      const auto staging_bytes = GatherStagingBytes(request.token_bytes, request.workers, capacity);
      std::memset(workspace.memory, kAicpuReadOnlyFill, staging_bytes);
      peer::GatherBarrier();
      Log("[KVAF_CPU] AICPU_READ_STAGING_PREFILLED session=%" PRIu64 " bytes=%" PRIu64 "\n",
          request.session_id, staging_bytes);
    }
    workspace.read_only = read_only;
    workspace.window_capacity = capacity;
    workspace.token_bytes = request.token_bytes;
    workspace.workers = request.workers;
    response->window_capacity = capacity;
    Log("[KVAF_CPU] GATHER_WINDOW capacity=%u budget=%" PRIu64 " bytes=%" PRIu64
        " backing_bytes=%" PRIu64 "\n", capacity, request.budget, bytes, response->backing_bytes);
    return Result::kOk;
  }

  Result CreateChannel(const CreateChannelRequest& request, CreateChannelResponse* response) {
    if (response == nullptr ||
        (request.local_qp_key_bytes != kJettyKeyBytes &&
         request.local_qp_key_bytes != kNpuJettyKeyBytes) ||
        std::all_of(request.local_eid, request.local_eid + kEidBytes,
                    [](uint8_t byte) { return byte == 0U; }) ||
        request.peer_token_value == 0U || request.local_tp_handle == 0U || request.local_psn == 0U ||
        (request.reserved > 1U && !(request.reserved & peer::kChannelSharedTp))) {
      Log("[KVAF_CPU] CHANNEL_REJECTED key_bytes=%u expected_key_bytes=%u/%u token=0x%x peer_tp=0x%llx "
          "peer_psn=0x%x\n",
          request.local_qp_key_bytes, kJettyKeyBytes, kNpuJettyKeyBytes, request.peer_token_value,
          static_cast<unsigned long long>(request.local_tp_handle), request.local_psn);
      return Result::kInvalidRequest;
    }
    // Wire records are packed; unordered_map binds its key by reference.
    // Load the field by value before passing an aligned native key to STL.
    const std::uint64_t session_id = request.session_id;
    const auto found = regions_.find(session_id);
    if (found == regions_.end()) {
      return Result::kNotFound;
    }
    Region& region = *found->second;
    Log("[KVAF_CPU] CHANNEL_REQUEST session=%" PRIu64 " key_bytes=%u token=0x%x npu_tp=0x%llx npu_psn=0x%x npu_eid=",
        region.id, request.local_qp_key_bytes, request.peer_token_value,
        static_cast<unsigned long long>(request.local_tp_handle), request.local_psn);
    for (uint8_t byte : request.local_eid) {
      std::fprintf(stderr, "%02x", byte);
    }
    std::fprintf(stderr, "\n");
    auto* resources = region.resources;
    auto* collection = &region.channels;
    const auto selector = request.reserved >> 1U;
    if (selector) {
      if (!region.gather_workspace) return Result::kInvalidRequest;
      auto& routes = region.gather_workspace->routes;
      auto it = routes.find(selector - 1U);
      if (it == routes.end() || !it->second.resources) return Result::kInvalidRequest;
      resources = it->second.resources;
      collection = &it->second.channels;
    }
    auto& channels = *collection;
    Channel channel{};
    auto failed = [&] {
      if (!channel.Close()) channels.push_back(std::move(channel));
      return Result::kResourceError;
    };
    const bool share_tp = (request.reserved & peer::kChannelSharedTp) != 0U;
    const bool created = share_tp
        ? channel.CreateLocal(resources->context(), region.registration->token_value())
        : CreateLocalJetty(resources, region.registration->token_value(), &channel.local_jfc,
                            &channel.local_jfr, &channel.local_jetty);
    if (!created) return failed();
    const auto* shared = share_tp ? cpu_runtime_detail::FindSharedChannelTp(
        channels, request.local_eid, request.local_tp_handle) : nullptr;
    if (shared != nullptr) {
      if (shared->peer_psn != request.local_psn) return failed();
      channel.tp = *shared;
    } else {
      channel.tp.shared = share_tp;
      std::copy_n(request.local_eid, kEidBytes, channel.tp.peer_eid.begin());
      channel.tp.peer = request.local_tp_handle;
      channel.tp.peer_psn = request.local_psn;
      channel.tp.local_psn = NextPsn();
      if (!resources->GetCtpForPeer(request.local_eid, &channel.tp.local)) return failed();
    }
    if (!ImportRemoteJetty(resources, request.local_qp_key, request.peer_token_value,
                           channel.tp.local, channel.tp.peer, channel.tp.local_psn,
                           channel.tp.peer_psn, &channel.remote_jetty))
      return failed();
    std::memcpy(response->peer_qp_key, &channel.local_jetty->jetty_id,
                sizeof(channel.local_jetty->jetty_id));
    const urma_transport_mode_t mode = channel.local_jetty->jetty_cfg.jfs_cfg.trans_mode;
    std::memcpy(response->peer_qp_key + sizeof(channel.local_jetty->jetty_id), &mode, sizeof(mode));
    response->peer_qp_key_bytes = kJettyKeyBytes;
    response->peer_tp_handle = channel.tp.local;
    response->peer_psn = channel.tp.local_psn;
    response->reserved = share_tp ? peer::kChannelSharedTp : 0U;
    const bool tp_reused = shared != nullptr;
    channels.push_back(std::move(channel));
    const auto& connected = channels.back();
    Log("[KVAF_CPU] CHANNEL_CREATED session=%" PRIu64 " local_jetty=%u remote_jetty=%u cpu_tp=0x%llx "
        "cpu_psn=0x%x cpu_cq_id=%u cpu_jfr_id=%u peer_tp=0x%llx tp_shared=%u tp_reused=%u\n",
        region.id, connected.local_jetty->jetty_id.id, connected.remote_jetty->id.id,
        static_cast<unsigned long long>(connected.tp.local), connected.tp.local_psn,
        connected.local_jfc->jfc_id.id, connected.local_jfr->jfr_id.id,
        static_cast<unsigned long long>(connected.tp.peer), share_tp, tp_reused);
    return Result::kOk;
  }

  Result Release(uint64_t id) {
    const auto found = regions_.find(id);
    if (found == regions_.end()) {
      return Result::kNotFound;
    }
    if (StopGatherLanes(id) != Result::kOk ||
        StopPush(found->second->push) != Result::kOk ||
        StopPush(found->second->aiv_push) != Result::kOk) return Result::kResourceError;
    Log("[KVAF_CPU] REGION_RELEASE session=%" PRIu64 " channels=%zu\n", id,
        found->second->channels.size());
    if (!ReleaseRegion(found->second.get())) return Result::kResourceError;
    regions_.erase(found);
    return Result::kOk;
  }





  Result EnableDirectGather(uint64_t session_id) {
    const auto found = regions_.find(session_id);
    if (found == regions_.end()) return Result::kNotFound;
    Region& region = *found->second;
    if (region.HasPush() || region.gather != nullptr || !region.gather_lanes.empty()) return Result::kResourceError;
    try {
      const auto* workspace = region.gather_workspace.get();
      if (workspace && (!workspace->base || workspace->read_only)) return Result::kResourceError;
      region.gather = std::make_unique<CpuGatherWorker>(
          region.memory, region.base, region.bytes, gather_threads_,
          min_bytes_per_thread_, gather_mode_, 0U,
          workspace ? workspace->memory : nullptr, workspace ? workspace->base : 0U,
          workspace ? workspace->bytes : 0U, session_id);
    } catch (const std::exception& error) {
      Log("[KVAF_CPU] GATHER_DIRECT_ENABLE_FAILED reason=%s\n", error.what());
      return Result::kResourceError;
    }
    return Result::kOk;
  }

  Result EnableGatherLanes(uint64_t session_id, uint64_t control_address, uint32_t lanes,
                           bool aiv) {
    const auto found = regions_.find(session_id);
    if (found == regions_.end()) return Result::kNotFound;
    auto& region = *found->second;
    const auto* workspace = region.gather_workspace.get();
    if (workspace && (!workspace->base || workspace->read_only)) return Result::kResourceError;
    const auto workspace_base = workspace ? workspace->base : region.base;
    const auto workspace_bytes = workspace ? workspace->bytes : region.bytes;
    if (!lanes || lanes > kGatherMaxWorkers || lanes > gather_threads_ || control_address % 64U ||
        !peer::GatherRange(workspace_base, peer::GatherControlOffset(workspace_bytes), control_address,
                           lanes * sizeof(peer::GatherControl)))
      return Result::kInvalidRequest;
    if (region.HasPush() || region.gather || !region.gather_lanes.empty()) return Result::kResourceError;
    std::vector<std::unique_ptr<CpuGatherWorker>> created;
    std::size_t cpu_offset = 0U;
    try {
      for (uint32_t lane = 0; lane < lanes; ++lane) {
        const auto budget = gather_threads_ / lanes + (lane < gather_threads_ % lanes ? 1U : 0U);
        created.push_back(std::make_unique<CpuGatherWorker>(
            region.memory, region.base, region.bytes, budget, min_bytes_per_thread_,
            gather_mode_, control_address + lane * sizeof(peer::GatherControl),
            workspace ? workspace->memory : nullptr, workspace_base, workspace_bytes,
            session_id, lane, aiv && gather_affinity_, cpu_offset,
            aiv ? peer::GatherReadMode::kAiv : peer::GatherReadMode::kAicpu));
        cpu_offset += budget;
      }
    } catch (const std::exception& error) {
      Log("[KVAF_CPU] GATHER_LANE_SETUP_FAILED reason=%s\n", error.what());
      return Result::kResourceError;
    }
    region.gather_lanes = std::move(created);
    return Result::kOk;
  }

  Result StopGatherLanes(uint64_t session) {
    const auto found = regions_.find(session);
    if (found != regions_.end()) found->second->gather_lanes.clear();
    return Result::kOk;
  }

  template <class Transport, class Worker, class Request, class Response>
  Result OpenCpuPushGet(const Request& request, Response* response,
                        std::unique_ptr<Worker> Region::*slot) {
    constexpr bool aiv = std::is_same_v<Transport, cpu_push::aiv::Transport>;
    const auto& setup = [&]() -> const auto& {
      if constexpr (aiv) return request.base;
      else return request;
    }();
    const auto found = regions_.find(setup.session_id);
    if (found == regions_.end()) return Result::kNotFound;
    auto& region = *found->second;
    if (region.HasPush() || region.gather || !region.gather_lanes.empty()) return Result::kResourceError;
    if (!setup.source_bytes || setup.source_bytes > region.bytes)
      return Result::kInvalidRequest;
    Log("[KVAF_CPU] CPU_PUSH_OPEN session=%llu workers=%u token_bytes=%u hbm_bytes=%llu\n",
        static_cast<unsigned long long>(setup.session_id), setup.workers, setup.token_bytes,
        static_cast<unsigned long long>(setup.hbm_bytes));
    auto transport = std::make_unique<Transport>();
    if constexpr (aiv) {
      if (setup.header.command == static_cast<uint16_t>(Command::kOpenAivCpuGatherPushGet)) {
        const auto status = transport->ConfigureGather(region.memory, region.base, gather_threads_,
            min_bytes_per_thread_, gather_affinity_, ToGatherWaitMode(gather_mode_));
        if (!status.ok()) {
          Log("[KVAF_CPU] CPU_PUSH_OPEN_FAILED reason=%s\n", status.message().c_str());
          return Result::kResourceError;
        }
      }
    } else if (setup.token_value != region.registration->token_value()) {
      return Result::kInvalidRequest;
    }
    const auto status = transport->Initialize(region.resources->context(), region.registration->segment(),
        request, region.resources->tp_query(), region.resources->jetty_import(),
        NextPsn(), response, region.base);
    if (!status.ok()) {
      Log("[KVAF_CPU] CPU_PUSH_OPEN_FAILED reason=%s\n", status.message().c_str());
      const auto stopped = transport->Shutdown();
      if (!stopped.ok()) {
        // Retain the failed setup in the region so STOP can retry teardown.
        region.*slot = std::make_unique<Worker>(std::move(transport));
      }
      return Result::kResourceError;
    }
    region.*slot = std::make_unique<Worker>(std::move(transport));
    return Result::kOk;
  }
  Result StartCpuPushGet(uint64_t session, bool aiv) {
    const auto found = regions_.find(session);
    if (found == regions_.end()) return Result::kNotFound;
    auto& region = *found->second;
    if (aiv ? !region.aiv_push : !region.push) return Result::kNotFound;
    const auto status = aiv ? region.aiv_push->Start() : region.push->Start();
    return status.ok() ? Result::kOk : Result::kResourceError;
  }
  Result StopCpuPushGet(uint64_t session, bool aiv) {
    const auto found = regions_.find(session);
    if (found == regions_.end()) return Result::kOk;
    return aiv ? StopPush(found->second->aiv_push) : StopPush(found->second->push);
  }
  Status StopAllPush() {
    for (auto& entry : regions_)
      if (StopGatherLanes(entry.first) != Result::kOk ||
          StopPush(entry.second->push) != Result::kOk ||
          StopPush(entry.second->aiv_push) != Result::kOk)
        return Status::Internal("CPU DMA queues still live; runtime resources retained");
    return Status::OK();
  }

 private:
  template <class Worker>
  Result StopPush(std::unique_ptr<Worker>& push) {
    if (!push) return Result::kOk;
    const auto status = push->Stop();
    if (!status.ok()) {
      Log("[KVAF_CPU] CPU_PUSH_STOP_FAILED reason=%s\n", status.message().c_str());
      return Result::kResourceError;
    }
    push.reset();
    return Result::kOk;
  }
  bool AllocateMemory(void*& memory, std::size_t bytes, std::size_t& mapped_bytes) {
    // A previous prefault failure may have left an unregistered mapping.
    if (memory && !ReleaseMemory(memory, mapped_bytes)) return false;
    const auto status = AllocateCpuDdr(memory_page_mode_, bytes, memory, mapped_bytes);
    if (!status.ok()) Log("[KVAF_CPU] REGION_ALLOCATE_FAILED %s\n", status.message().c_str());
    return status.ok();
  }

  bool ReleaseMemory(void*& memory, std::size_t& mapped_bytes) {
    const auto status = ReleaseCpuDdr(memory, mapped_bytes);
    if (!status.ok()) Log("[KVAF_CPU] REGION_RELEASE_FAILED %s\n", status.message().c_str());
    return status.ok();
  }

  uint32_t NextToken() {
    ++next_token_;
    if (next_token_ == 0U) {
      ++next_token_;
    }
    return next_token_;
  }

  uint32_t NextPsn() {
    ++next_psn_;
    if (next_psn_ == 0U) {
      ++next_psn_;
    }
    return next_psn_;
  }

  bool CreateLocalJetty(UrmaResources* resources, uint32_t token_value, urma_jfc_t** jfc,
                        urma_jfr_t** jfr, urma_jetty_t** jetty) {
    if (resources == nullptr || jfc == nullptr || jfr == nullptr || jetty == nullptr) {
      return false;
    }
    *jfc = nullptr;
    *jfr = nullptr;
    *jetty = nullptr;
    urma_jfc_cfg_t jfc_config{};
    jfc_config.depth = kHostJfcDepth;
    *jfc = urma_create_jfc(resources->context(), &jfc_config);
    if (*jfc == nullptr) {
      Log("[KVAF_CPU] urma_create_jfc failed scope=channel depth=%u errno=%d\n",
          kHostJfcDepth, errno);
      return false;
    }
    urma_jfs_cfg_t jfs{};
    jfs.depth = kHostJfsDepth;
    jfs.flag.bs.error_suspend = 1U;
    jfs.trans_mode = URMA_TM_RM;
    jfs.priority = kHostJettyPriority;
    jfs.max_sge = 1U;
    jfs.rnr_retry = kHostJettyRnrRetry;
    jfs.err_timeout = kHostJettyErrTimeout;
    jfs.jfc = *jfc;
    urma_jfr_cfg_t jfr_config{};
    jfr_config.depth = kHostJfrDepth;
    jfr_config.trans_mode = URMA_TM_RM;
    jfr_config.max_sge = 1U;
    jfr_config.jfc = *jfc;
    jfr_config.token_value.token = token_value;
    jfr_config.flag.bs.tag_matching = URMA_NO_TAG_MATCHING;
    *jfr = urma_create_jfr(resources->context(), &jfr_config);
    if (*jfr == nullptr) {
      Log("[KVAF_CPU] urma_create_jfr failed depth=%u token=0x%x errno=%d\n", kHostJfrDepth,
          token_value, errno);
      (void)urma_delete_jfc(*jfc);
      *jfc = nullptr;
      return false;
    }
    urma_jetty_cfg_t config{};
    config.flag.bs.share_jfr = URMA_SHARE_JFR;
    config.jfs_cfg = jfs;
    config.shared.jfr = *jfr;
    config.shared.jfc = *jfc;
    *jetty = urma_create_jetty(resources->context(), &config);
    if (*jetty == nullptr) {
      Log("[KVAF_CPU] urma_create_jetty failed jfs_depth=%u jfr_depth=%u token=0x%x errno=%d\n",
          kHostJfsDepth, kHostJfrDepth, token_value, errno);
      (void)urma_delete_jfr(*jfr);
      *jfr = nullptr;
      (void)urma_delete_jfc(*jfc);
      *jfc = nullptr;
      return false;
    }
    return true;
  }

  bool ImportRemoteJetty(UrmaResources* resources, const uint8_t key[kQpKeyBytes], uint32_t token_value,
                         uint64_t cpu_tp_handle,
                         uint64_t npu_tp_handle, uint32_t cpu_psn, uint32_t npu_psn,
                         urma_target_jetty_t** target) {
    if (resources == nullptr || key == nullptr || target == nullptr) {
      return false;
    }
    *target = resources->ImportJettyEx(key, token_value, cpu_tp_handle, npu_tp_handle, cpu_psn, npu_psn);
    if (*target == nullptr) {
      return false;
    }
    return true;
  }

  bool ReleaseRegion(Region* region) {
    if (region == nullptr) return true;
    if (StopPush(region->push) != Result::kOk || StopPush(region->aiv_push) != Result::kOk) {
      Log("[KVAF_CPU] CPU_PUSH_RELEASE_FAILED source region retained\n");
      return false;
    }
    region->gather.reset();
    region->gather_lanes.clear();
    while (!region->channels.empty()) {
      if (!region->channels.back().Close()) return false;
      region->channels.pop_back();
    }
    if (region->gather_workspace) {
      auto& workspace = *region->gather_workspace;
      for (auto& entry : workspace.routes) {
        auto& route = entry.second;
        while (!route.channels.empty()) {
          if (!route.channels.back().Close()) return false;
          route.channels.pop_back();
        }
        if (route.registration && !route.registration->Close().ok()) return false;
      }
      if (workspace.registration && !workspace.registration->Close().ok()) return false;
      workspace.registration.reset();
      if (!ReleaseMemory(workspace.memory, workspace.mapped_bytes)) return false;
      region->gather_workspace.reset();
    }
    if (region->registration) {
      if (!region->shared_registration && !region->registration->Close().ok()) return false;
      region->registration.reset();
    }
    if (region->memory != nullptr) {
      if (!region->borrowed && !ReleaseMemory(region->memory, region->mapped_bytes)) return false;
      region->memory = nullptr;
    }
    return true;
  }

 public:
  bool ReleaseAll() {
    for (auto it = regions_.begin(); it != regions_.end();) {
      if (!ReleaseRegion(it->second.get())) return false;
      it = regions_.erase(it);
    }
    return true;
  }

 private:
  UrmaResourcePool* resource_pool_ = nullptr;
  std::shared_ptr<SharedUrmaMemory> shared_memory_;
  std::size_t gather_threads_{1U};
  std::size_t min_bytes_per_thread_{256U * 1024U};
  bool gather_affinity_{true};
  CpuGatherMode gather_mode_{CpuGatherMode::kAdaptive};
  CpuMemoryPageMode memory_page_mode_{CpuMemoryPageMode::kTransparentHugePage};
  bool align_capacity_{true};
  bool device_filter_applied_{false};
  uint64_t& next_region_id_;
  uint32_t next_token_ = 1U;
  uint32_t next_psn_ = 1U;
  std::unordered_map<uint64_t, std::unique_ptr<Region>> regions_;
};

// Reuse the existing typed command handlers without opening an internal socket.
struct MemoryIo {
  const std::vector<std::uint8_t>& input;
  std::vector<std::uint8_t>& output;
  std::size_t offset = sizeof(MessageHeader);
};
bool ReadAll(MemoryIo* io, void* data, std::size_t bytes) {
  if (bytes > io->input.size() - io->offset) return false;
  std::memcpy(data, io->input.data() + io->offset, bytes);
  io->offset += bytes;
  return true;
}
bool WriteAll(MemoryIo* io, const void* data, std::size_t bytes) {
  const auto* begin = static_cast<const std::uint8_t*>(data);
  io->output.insert(io->output.end(), begin, begin + bytes);
  return true;
}

template <class IO>
void SendStatus(IO fd, Command command, Result result,
                uint16_t version = peer::kProtocolVersion, uint32_t capabilities = 0U) {
  StatusResponse response{};
  response.header = MakeHeader(command, sizeof(response), version);
  response.header.command = ResponseCommand(command);
  response.result = static_cast<int32_t>(result);
  if (result == Result::kOk) response.reserved = capabilities;
  (void)WriteAll(fd, &response, sizeof(response));
}

template <class IO>
void HandleClient(IO fd, CpuService* service, const MessageHeader& header) {
  const Command command = static_cast<Command>(header.command);
  switch (command) {
    case Command::kAllocateRegion: {
      AllocateRegionRequest request{};
      request.header = header;
      if (!IsValidHeader(header, command, sizeof(request)) ||
          !ReadAll(fd, reinterpret_cast<uint8_t*>(&request) + sizeof(header),
                   sizeof(request) - sizeof(header))) {
        SendStatus(fd, command, Result::kInvalidRequest);
        return;
      }
      AllocateRegionResponse response{};
      response.header = MakeHeader(command, sizeof(response));
      response.header.command = ResponseCommand(command);
      response.result = static_cast<int32_t>(
          service->Allocate(request.ddr_bytes, request.slot_size, request.candidate_id, &response));
      (void)WriteAll(fd, &response, sizeof(response));
      return;
    }
    case Command::kPrepareGatherRoute: {
      peer::PrepareGatherRouteRequest q{};
      AllocateRegionResponse response{};
      response.header = MakeHeader(command, sizeof(response));
      response.header.command = ResponseCommand(command);
      response.result = static_cast<int32_t>(Result::kInvalidRequest);
      if (IsValidHeader(header, command, sizeof(q)) &&
          ReadAll(fd, reinterpret_cast<uint8_t*>(&q) + sizeof(header), sizeof(q) - sizeof(header)))
        response.result = static_cast<int32_t>(service->PrepareGatherRoute(q.session_id, q.candidate, &response));
      (void)WriteAll(fd, &response, sizeof(response));
      return;
    }
    case Command::kPrepareGatherWorkspace: {
      peer::PrepareGatherWorkspaceRequest request{};
      request.header = header;
      AllocateRegionResponse response{};
      response.header = MakeHeader(command, sizeof(response));
      response.header.command = ResponseCommand(command);
      response.result = static_cast<int32_t>(Result::kInvalidRequest);
      if (IsValidHeader(header, command, sizeof(request)) &&
          ReadAll(fd, reinterpret_cast<uint8_t*>(&request) + sizeof(header),
                  sizeof(request) - sizeof(header)))
        response.result = static_cast<int32_t>(
            service->PrepareGatherWorkspace(request.session_id, request.bytes, &response));
      (void)WriteAll(fd, &response, sizeof(response));
      return;
    }
    case Command::kPrepareGatherWindow: {
      peer::PrepareGatherWindowRequest request{};
      request.header = header;
      peer::PrepareGatherWindowResponse response{};
      response.header = MakeHeader(command, sizeof(response), header.version);
      response.header.command = ResponseCommand(command);
      response.result = static_cast<int32_t>(Result::kInvalidRequest);
      if (peer::IsSupportedProtocolVersion(command, header.version) &&
          IsValidHeader(header, command, sizeof(request), header.version) &&
          ReadAll(fd, reinterpret_cast<uint8_t*>(&request) + sizeof(header), sizeof(request) - sizeof(header)))
        response.result = static_cast<int32_t>(service->PrepareGatherWindow(request, &response));
      (void)WriteAll(fd, &response, sizeof(response));
      return;
    }
    case Command::kGetCacheCandidateCount:
    case Command::kGetCandidateCount: {
      if (!IsValidHeader(header, command, sizeof(CandidateCountRequest))) {
        SendStatus(fd, command, Result::kInvalidRequest);
        return;
      }
      CandidateCountResponse response{};
      response.header = MakeHeader(command, sizeof(response));
      response.header.command = ResponseCommand(command);
      response.candidate_count = service == nullptr ? 0U : service->CandidateCount();
      response.device_count = service == nullptr ? 0U : service->DeviceCount();
      response.device_filter_applied =
          service != nullptr && service->DeviceFilterApplied() ? 1U : 0U;
      response.result = static_cast<int32_t>(response.candidate_count == 0U
                                                  ? Result::kResourceError
                                                  : Result::kOk);
      (void)WriteAll(fd, &response, sizeof(response));
      return;
    }
    case Command::kGetCandidateInfo: {
      const bool extended = IsValidHeader(header, command, sizeof(peer::CandidateEidRequest));
      peer::CandidateEidRequest request{};
      if ((!extended && !IsValidHeader(header, command, sizeof(CandidateInfoRequest))) ||
          !ReadAll(fd, reinterpret_cast<uint8_t*>(&request) + sizeof(header),
                   header.bytes - sizeof(header)) ||
          (extended && request.response_bytes != sizeof(peer::CandidateEidResponse))) {
        SendStatus(fd, command, Result::kInvalidRequest);
        return;
      }
      const auto bytes = extended ? sizeof(peer::CandidateEidResponse) : sizeof(CandidateInfoResponse);
      peer::CandidateEidResponse response{};
      response.info.header = MakeHeader(command, bytes);
      response.info.header.command = ResponseCommand(command);
      response.info.result = static_cast<int32_t>(
          service == nullptr ? Result::kResourceError
                             : service->GetCandidateInfo(request.info.candidate_id, response));
      (void)WriteAll(fd, &response, bytes);
      return;
    }
    case Command::kCreateChannel: {
      CreateChannelRequest request{};
      request.header = header;
      if (!IsValidHeader(header, command, sizeof(request)) ||
          !ReadAll(fd, reinterpret_cast<uint8_t*>(&request) + sizeof(header),
                   sizeof(request) - sizeof(header))) {
        SendStatus(fd, command, Result::kInvalidRequest);
        return;
      }
      CreateChannelResponse response{};
      response.header = MakeHeader(command, sizeof(response));
      response.header.command = ResponseCommand(command);
      response.result = static_cast<int32_t>(service->CreateChannel(request, &response));
      (void)WriteAll(fd, &response, sizeof(response));
      return;
    }
    case Command::kReleaseRegion: {
      ReleaseRegionRequest request{};
      request.header = header;
      if (!IsValidHeader(header, command, sizeof(request)) ||
          !ReadAll(fd, reinterpret_cast<uint8_t*>(&request) + sizeof(header),
                   sizeof(request) - sizeof(header))) {
        SendStatus(fd, command, Result::kInvalidRequest);
        return;
      }
      SendStatus(fd, command, service->Release(request.session_id));
      return;
    }
    case Command::kEnableDirectGather: {
      EnableDirectGatherRequest request{};
      request.header = header;
      if (!IsValidHeader(header, command, sizeof(request)) ||
          !ReadAll(fd, reinterpret_cast<uint8_t*>(&request) + sizeof(header),
                   sizeof(request) - sizeof(header))) {
        SendStatus(fd, command, Result::kInvalidRequest);
        return;
      }
      SendStatus(fd, command, service->EnableDirectGather(request.session_id));
      return;
    }
    case Command::kEnableGatherLanes:
    case Command::kEnableAivGatherLanes: {
      EnableGatherLanesRequest request{};
      request.header = header;
      if (!IsValidHeader(header, command, sizeof(request)) ||
          !ReadAll(fd, reinterpret_cast<uint8_t*>(&request) + sizeof(header),
                   sizeof(request) - sizeof(header))) {
        SendStatus(fd, command, Result::kInvalidRequest);
        return;
      }
      const bool aiv = command == Command::kEnableAivGatherLanes;
      const auto result = service->EnableGatherLanes(request.session_id, request.control_address,
                                                      request.lanes, aiv);
      SendStatus(fd, command, result, header.version, peer::kGatherLanesChunkedPullGroups |
                 (aiv ? 0U : peer::kGatherLanesPullGroups | peer::kGatherLanesRequestProfiling));
      return;
    }

    case Command::kOpenCpuPushMailbox: {
      peer::OpenCpuPushMailboxRequest request{};
      request.header = header;
      const bool valid = IsValidHeader(header, command, sizeof(request)) &&
          ReadAll(fd, reinterpret_cast<uint8_t*>(&request) + sizeof(header), sizeof(request) - sizeof(header));
      peer::OpenCpuPushMailboxResponse response{};
      response.header = MakeHeader(command, sizeof(response));
      response.header.command = ResponseCommand(command);
      response.result = static_cast<int32_t>(valid ?
          service->OpenCpuPushGet<cpu_push::Transport>(request, &response, &Region::push) :
          Result::kInvalidRequest);
      (void)WriteAll(fd, &response, sizeof(response));
      return;
    }
    case Command::kOpenCpuPushGet:
    case Command::kOpenAivCpuGatherPushGet: {
      const bool extended = header.version == peer::kAivCpuPushJettyProtocolVersion;
      peer::OpenAivCpuPushJettyRequest request{};
      request.base.header = header;
      const auto request_bytes = extended ? sizeof(request) : sizeof(request.base);
      const bool valid = IsValidHeader(header, command, request_bytes, header.version) &&
          ReadAll(fd, reinterpret_cast<uint8_t*>(&request) + sizeof(header), request_bytes - sizeof(header));
      if (!extended) request.payload_jettys = cpu_push::kJettyCount;
      peer::OpenAivCpuPushJettyResponse response{};
      const auto response_bytes = extended ? sizeof(response) : sizeof(response.base);
      response.base.header = MakeHeader(command, response_bytes, header.version);
      response.base.header.command = ResponseCommand(command);
      response.base.result = static_cast<int32_t>(valid ?
          service->OpenCpuPushGet<cpu_push::aiv::Transport>(request, &response, &Region::aiv_push) :
          Result::kInvalidRequest);
      (void)WriteAll(fd, &response, response_bytes);
      return;
    }
    case Command::kStartCpuPushGet:
    case Command::kStopCpuPushGet:
    case Command::kStopGatherLanes: {
      peer::CpuPushGetSessionRequest request{};
      request.header = header;
      if (!IsValidHeader(header, command, sizeof(request), header.version) ||
          !ReadAll(fd, reinterpret_cast<uint8_t*>(&request) + sizeof(header), sizeof(request) - sizeof(header))) {
        SendStatus(fd, command, Result::kInvalidRequest, header.version);
        return;
      }
      if (command == Command::kStopGatherLanes) {
        SendStatus(fd, command, service->StopGatherLanes(request.session_id));
        return;
      }
      const bool aiv = header.version == peer::kAivCpuPushProtocolVersion;
      SendStatus(fd, command, command == Command::kStartCpuPushGet
          ? service->StartCpuPushGet(request.session_id, aiv)
          : service->StopCpuPushGet(request.session_id, aiv), header.version);
      return;
    }

    default: break;
  }
  SendStatus(fd, command, Result::kInvalidRequest);
}

}  // namespace

struct CpuUrmaMemoryPool::Impl {
  std::shared_ptr<SharedUrmaMemory> memory;
};
CpuUrmaMemoryPool::CpuUrmaMemoryPool(const CpuRuntimeOptions& options,
    std::shared_ptr<CpuUrmaDiscovery> pull_discovery, void* memory,
    std::uint64_t bytes, std::size_t mapped_bytes, std::uint64_t epoch, std::uint64_t allocation_request)
    : impl_(std::make_unique<Impl>()) {
  impl_->memory = std::make_shared<SharedUrmaMemory>(options, std::move(pull_discovery), memory,
      bytes, mapped_bytes, epoch, allocation_request);
}
CpuUrmaMemoryPool::~CpuUrmaMemoryPool() { if (!Close().ok()) (void)impl_.release(); }
Status CpuUrmaMemoryPool::Close() {
  if (impl_->memory.use_count() != 1)
    return Status::Busy("CPU URMA memory pool still has execution sessions");
  return impl_->memory->Close();
}
Status CpuUrmaMemoryPool::PrepareCpuPull(std::uint32_t candidate, std::uint32_t token,
    std::uint64_t logical_bytes, peer::PeerRegion* out) {
  return impl_->memory->PreparePull(candidate, token, logical_bytes, out);
}
std::unique_ptr<offload::Backend> CpuUrmaMemoryPool::CreateCpuPullBackend(std::shared_ptr<void> lease) {
  return impl_->memory->CreatePullBackend(std::move(lease));
}

struct UrmaCpuBackend::Impl {
  UrmaResourcePool resources;
  std::shared_ptr<CpuUrmaMemoryPool> memory_pool;
  std::unique_ptr<CpuService> service;
};

UrmaCpuBackend::UrmaCpuBackend() = default;

UrmaCpuBackend::~UrmaCpuBackend() { if (!Shutdown().ok()) (void)impl_.release(); }

Status UrmaCpuBackend::Initialize(const CpuRuntimeOptions& options, uint64_t& next_session,
                                  const std::shared_ptr<CpuUrmaDiscovery>& discovery,
                                  std::shared_ptr<CpuUrmaMemoryPool> memory_pool) {
  if (impl_ != nullptr) return Status::InvalidState("CpuRuntime has already been initialized");
  if (options.has_eid_index && options.ub_device.empty()) {
    return Status::InvalidArgument("CpuRuntime eid_index requires ub_device");
  }
  if (options.gather_threads > 64U)
    return Status::InvalidArgument("CpuRuntime gather_threads must be in [1,64] or auto");
  const auto detected = std::thread::hardware_concurrency();
  const std::size_t gather_threads = options.gather_threads == 0U
      ? std::min<std::size_t>(detected == 0U ? 1U : detected, 32U)
      : options.gather_threads;
  auto impl = std::make_unique<Impl>();
  UrmaResourcePool* resources = &impl->resources;
  std::shared_ptr<SharedUrmaMemory> shared_memory;
  if (memory_pool) {
    shared_memory = memory_pool->impl_->memory;
    auto ready = shared_memory->Initialize(options, discovery);
    if (!ready.ok()) return ready;
    resources = &shared_memory->resources;
    impl->memory_pool = std::move(memory_pool);
  } else if (!impl->resources.Initialize(discovery)) {
    return Status::Internal("CpuRuntime failed to initialize UMDK resources");
  }
  const std::size_t min_bytes_per_thread = options.gather_threads == 0U
      ? 256U * 1024U : 64U * 1024U;
  impl->service = std::make_unique<CpuService>(
      resources, gather_threads, min_bytes_per_thread,
      options.gather_affinity, options.gather_mode,
      options.memory_page_mode, options.align_capacity, !options.ub_device.empty(),
      next_session, std::move(shared_memory));
  impl_ = std::move(impl);
  return Status::OK();
}

Status UrmaCpuBackend::AttachRegion(void* memory, std::uint64_t bytes, std::uint64_t slot_size,
                                    std::uint32_t candidate, peer::PeerRegion* binding) {
  if (!impl_ || !memory || !binding) return Status::InvalidArgument("invalid borrowed region");
  peer::AllocateRegionResponse response{};
  if (impl_->service->Allocate(bytes, slot_size, candidate, &response, memory) != Result::kOk)
    return Status::Internal("cannot register execution DDR binding");
  binding->session_id = response.session_id;
  binding->base = response.peer_base;
  binding->length = response.peer_length;
  binding->token_id = response.token_id;
  binding->token_value = response.token_value;
  binding->segment_key_bytes = response.segment_key_bytes;
  std::copy_n(response.peer_eid, binding->eid.size(), binding->eid.begin());
  std::copy_n(response.segment_key, binding->segment_key.size(), binding->segment_key.begin());
  return Status::OK();
}
Status UrmaCpuBackend::Call(const std::vector<std::uint8_t>& input,
                            std::vector<std::uint8_t>* output) {
  if (!impl_ || !output || input.size() < sizeof(MessageHeader))
    return Status::InvalidArgument("invalid session call");
  MessageHeader header{};
  std::memcpy(&header, input.data(), sizeof(header));
  const auto command = static_cast<Command>(header.command);
  switch (command) {
    case Command::kCreateChannel:
    case Command::kEnableDirectGather:
    case Command::kEnableGatherLanes:
    case Command::kEnableAivGatherLanes:
    case Command::kPrepareGatherRoute:
    case Command::kPrepareGatherWorkspace:
    case Command::kPrepareGatherWindow:
    case Command::kOpenCpuPushMailbox:
    case Command::kOpenCpuPushGet:
    case Command::kOpenAivCpuGatherPushGet:
    case Command::kStopGatherLanes:
    case Command::kStartCpuPushGet:
    case Command::kStopCpuPushGet:
      break;
    default:
      return Status::InvalidArgument("command is not an execution session operation");
  }
  if (!peer::IsSupportedProtocolVersion(command, header.version) ||
      !IsValidHeader(header, command, input.size(), header.version))
    return Status::InvalidArgument("invalid inner header");
  output->clear();
  MemoryIo io{input, *output};
  HandleClient(&io, impl_->service.get(), header);
  return Status::OK();
}

Status UrmaCpuBackend::ServeConnection(int connection_fd, const peer::MessageHeader& header) {
  if (!initialized()) return Status::NotInitialized("CpuRuntime has not been initialized");
  if (connection_fd < 0) return Status::InvalidArgument("CpuRuntime connection fd is invalid");
  HandleClient(connection_fd, impl_->service.get(), header);
  return Status::OK();
}

Status UrmaCpuBackend::ReleaseLink(LinkId link_id) {
  if (!initialized()) return Status::NotInitialized("CpuRuntime has not been initialized");
  const Result result = impl_->service->Release(link_id);
  if (result == Result::kOk) return Status::OK();
  if (result == Result::kNotFound) return Status::NotFound("CpuRuntime Link was not found");
  return Status::Internal("CpuRuntime failed to release Link");
}

Status UrmaCpuBackend::Shutdown() {
  if (impl_ == nullptr) return Status::OK();
  auto stopped = impl_->service->StopAllPush();
  if (!stopped.ok()) return stopped;
  if (!impl_->service->ReleaseAll())
    return Status::Internal("URMA resources still in use; retry close");
  if (!impl_->memory_pool && !impl_->resources.Shutdown())
    return Status::Internal("URMA contexts still in use; retry close");
  impl_.reset();
  return Status::OK();
}

bool UrmaCpuBackend::initialized() const { return impl_ != nullptr; }

}  // namespace kvaf
