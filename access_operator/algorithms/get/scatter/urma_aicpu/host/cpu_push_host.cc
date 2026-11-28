#include "get/scatter/urma_aicpu/include/cpu_push_transport.h"
#include "get/common/aicpu/include/kvaf_aicpu_batch_get.h"
#include "aicpu_urma/kernel_loader.h"
#include "cpu_sgl_write_aiv_abi.h"
#include "cpu_sgl_push_abi.h"
#include "cpu_sgl_push_layout.h"
#if defined(KVAF_ENABLE_AIV_BATCH_GET)
#include "get/cpu_sgl_write/urma_aiv/include/cpu_sgl_write_aiv.h"
#include "get/cpu_sgl_push/include/launch.h"
#include "get/cpu_sgl_push/include/aiv_mailbox_abi.h"
#endif
#include "batch_get_args.h"
#include "aicpu_batch_get_capture.h"
#include "aicpu_batch_get_profile.h"
#include "direct_hccp/direct_hccp_session.h"
#include "direct_hccp/target_channel.h"
#include "peer_link.h"
#include "get_host_timing.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <utility>


namespace kvaf::cpu_push {
namespace d = direct_hccp;
namespace {
constexpr std::size_t kSegmentBytes = 48;  // Direct-HCCP/UMDK exported segment ABI.
Status Error(const char* operation) { return Status::Internal(std::string("CPU push: ") + operation); }
}  // namespace
struct CpuPushTransport::Impl {
  explicit Impl(Config c) : config(std::move(c)) {}
  Config config;
  RemoteRegionDesc source;
  d::DirectHccpApi api;
  d::DirectHccpSession* session{};
  void* context{};
  void* token{};
  void* memory_handle{};
  void* memory{};
  void* coordination{};
  void* status_device{};
  void* status_host{};
  void* profile_device{};
  void* profile_host{};
  std::array<std::unique_ptr<d::TargetChannel>, kJettyCount> channels;
  Layout layout;
  MailboxLaunch mailbox;
  void* mailbox_import{};
  void* mailbox_device{};
  std::unique_ptr<d::TargetChannel> mailbox_channel;
  std::unique_ptr<aicpu_urma::UmdkSession> mailbox_umdk;
  using Invocation = aicpu_urma::AicpuGetInvocation;
  ExecutionViewState views;
  Invocation default_invocation{this};
  Invocation* invocation{&default_invocation};
  bool peer_open{}, initialized{}, profiling{};
  std::uint32_t token_value{};
  using OutputKey = std::pair<std::uintptr_t, std::size_t>;
  struct OutputRegistration {
    OutputTarget target;
    void* handle{};
    std::size_t users{};
  };
  // Registration ownership is independent of invocation and graph lifetimes.
  std::map<OutputKey, OutputRegistration> outputs;
  std::map<Invocation*, OutputKey> bound_outputs;
  ExecutionHealth health;

  Status Drain();
};
static Status DrainScatter(const aicpu_urma::ScatterLaunchView& view, aicpu_urma::AicpuGetInvocation& call) {
  const auto stream = call.pending ? call.pending : call.captured_stream;
  if (!stream) return view.health->failed ? (call.failure.ok() ?
      Status::InvalidState("CPU push failed; shutdown required") : call.failure) : Status::OK();
  bool capturing = false;
  auto allowed = detail::BatchGetCapture(stream, true, false, &capturing);
  if (!allowed.ok()) return allowed;
  const auto bytes = view.options.workers * sizeof(WorkerStatus);
  if (!view.health->failed && aclrtMemcpyAsync(view.completion.host, bytes, view.completion.device, bytes,
                       ACL_MEMCPY_DEVICE_TO_HOST, stream) != ACL_SUCCESS) {
    view.health->failed = true;
    return call.failure = Error("cannot enqueue execution status; resources retained");
  }
  if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) {
    view.health->failed = true;
    return call.failure = Error("stream failed; resources retained");
  }
  call.pending = nullptr;
  if (view.health->failed) return call.failure.ok() ?
      Status::InvalidState("CPU push failed; shutdown required") : call.failure;
  const auto* statuses = static_cast<const WorkerStatus*>(view.completion.host);
  const auto sequence = statuses[0].sequence;
  if (call.graph_active && std::all_of(statuses, statuses + view.options.workers,
      [&](const WorkerStatus& status) { return status.sequence <= call.graph_start_sequence; }))
    return Status::InvalidState("Scatter graph has not replayed; replay or discard it");
  // Report the first real failure before checking agreement between workers.
  for (std::uint32_t w = 0; w < view.options.workers; ++w)
    if (statuses[w].magic == kMagic && statuses[w].sequence &&
        statuses[w].result != static_cast<std::uint64_t>(Result::kOk)) {
      view.health->failed = true;
      return call.failure = Status::Internal("CPU push worker " + std::to_string(w) + " result=" +
          std::to_string(statuses[w].result) + " sequence=" + std::to_string(statuses[w].sequence));
    }
  for (std::uint32_t w = 0; w < view.options.workers; ++w)
    if (statuses[w].magic != kMagic || !sequence || statuses[w].sequence != sequence ||
        statuses[w].result != static_cast<std::uint64_t>(Result::kOk)) {
      view.health->failed = true;
      return call.failure = Status::Internal("CPU push worker " + std::to_string(w) + " result=" +
          std::to_string(statuses[w].result) + " sequence=" + std::to_string(statuses[w].sequence));
    }
  return Status::OK();
}
CpuPushTransport::CpuPushTransport(Config config) : impl_(std::make_unique<Impl>(std::move(config))) {}
CpuPushTransport::~CpuPushTransport() {
  if (!Shutdown().ok()) (void)impl_.release();
}
std::unique_ptr<ExecutionState> CpuPushTransport::CreateExecutionState() {
  return std::make_unique<Impl::Invocation>(impl_.get());
}
Status CpuPushTransport::BindExecutionState(ExecutionState* state) {
  auto* typed = state ? dynamic_cast<Impl::Invocation*>(state) : &impl_->default_invocation;
  if (!typed || typed->owner != impl_.get()) return Status::InvalidArgument("Get invocation belongs to another resource");
  impl_->invocation = typed;
  impl_->views.Bind(typed);
  return Status::OK();
}
aicpu_urma::ScatterLaunchView CpuPushTransport::View() const {
  auto& s = *impl_;
  const auto* status = s.invocation->graph_completion.get();
  const auto* profile = s.invocation->graph_profile.get();
  return {s.views.View(ExecutionDirection::Get), {s.config.workers, s.config.token_bytes},
      s.memory, s.coordination,
      {status ? status->device : s.status_device, status ? status->host : s.status_host,
       s.config.workers * sizeof(WorkerStatus)},
      {profile ? profile->device : s.profile_device, profile ? profile->host : s.profile_host,
       s.config.workers * sizeof(BatchGetWorkerProfile)}, &s.health, s.profiling, s.config.direct_output,
      s.bound_outputs.count(s.invocation) ? s.outputs.at(s.bound_outputs.at(s.invocation)).target : OutputTarget{},
      s.config.sgl_pipeline, s.config.device_push, s.mailbox, s.config.sgl_push_chunked, s.config.sgl_push_head_rows, s.config.sgl_push_cooperative, s.config.sgl_push_publisher_only, s.config.sgl_push_head_cooperative, s.config.sgl_push_trusted_input, s.config.sgl_push_head_fast};
}
bool CpuPushTransport::direct_output() const { return impl_->config.direct_output; }
Status CpuPushTransport::RegisterOutput(const MutableBufferView& output) {
  auto& s = *impl_;
  if (!s.config.direct_output) return Status::OK();
  if (!s.initialized || !output.valid() || output.device != DeviceKind::kNpu)
    return Status::InvalidArgument("CPU SGL Write requires a valid NPU output");
  if (s.health.failed) return Status::InvalidState("CPU push failed; shutdown required");
  const Impl::OutputKey key{reinterpret_cast<std::uintptr_t>(output.data), output.bytes};
  const auto bound = s.bound_outputs.find(s.invocation);
  if (bound != s.bound_outputs.end()) {
    if (bound->second == key) return Status::OK();
    if (s.invocation->graph_active)
      return Status::InvalidArgument("CPU SGL output differs from graph lease");
    auto ready = ReleaseOutput();
    if (!ready.ok()) return ready;
  }
  auto found = s.outputs.find(key);
  if (found == s.outputs.end()) {
    auto& registration = s.outputs[key];
    d::MrRegInfo mr{};
    mr.in.mem.addr = key.first;
    mr.in.mem.size = key.second;
    mr.in.ub.flags = d::MemRegFlags(true);
    mr.in.ub.token_value = s.token_value;
    mr.in.ub.token_id_handle = s.token;
    if (s.api.lmem_register(s.context, &mr, &registration.handle) || !registration.handle) {
      // Retain a partially returned handle for Shutdown to retry its release.
      if (!registration.handle) s.outputs.erase(key);
      else s.health.failed = true;
      return Error("register output");
    }
    if (mr.out.key.size < kSegmentBytes || mr.out.key.size > kOutputSegmentBytes) {
      s.health.failed = true;
      return Error("unexpected output segment ABI; shutdown required");
    }
    registration.target.base = key.first;
    registration.target.bytes = key.second;
    registration.target.token_value = s.token_value;
    registration.target.segment_bytes = kSegmentBytes;
    std::memcpy(registration.target.segment, mr.out.key.value, kSegmentBytes);
    found = s.outputs.find(key);
  }
  ++found->second.users;
  s.bound_outputs[s.invocation] = key;
  return Status::OK();
}
Status CpuPushTransport::ReleaseOutput() {
  auto& s = *impl_;
  const auto bound = s.bound_outputs.find(s.invocation);
  if (bound == s.bound_outputs.end()) return Status::OK();
  // Callers fence execution first. Failed transports retain all registrations
  // until STOP destroys the CPU DMA queues in Shutdown.
  if (s.health.failed || s.invocation->pending)
    return Status::InvalidState("CPU SGL output is still in use; drain or shutdown required");
  auto found = s.outputs.find(bound->second);
  if (found->second.users == 1) {
    if (s.api.lmem_unregister(s.context, found->second.handle)) return Error("unregister output");
    s.outputs.erase(found);
  } else --found->second.users;
  s.bound_outputs.erase(bound);
  return Status::OK();
}
Status CpuPushTransport::Impl::Drain() {
  aicpu_urma::ScatterLaunchView view;
  view.options.workers = config.workers; view.health = &health;
  const auto* report = invocation->graph_completion.get();
  view.completion = {report ? report->device : status_device,
                     report ? report->host : status_host, config.workers * sizeof(WorkerStatus)};
  return DrainScatter(view, *invocation);
}
Status CpuPushTransport::Drain() { return impl_->Drain(); }
Status CpuPushTransport::PrepareGraph(const GetGraphOptions& options) {
  auto& s = *impl_;
  auto& call = *s.invocation;
  if (!s.initialized) return Status::NotInitialized("CPU push is not initialized");
  if (!options.stream || !options.output.data || !options.output.bytes ||
      options.output.device != DeviceKind::kNpu || !options.request_capacity ||
      options.request_capacity > kMaxRequests)
    return Status::InvalidArgument("invalid Scatter graph options");
  if (call.graph_active || call.captured_stream)
    return Status::Busy("Scatter capture already owns this execution state");
  bool capturing = false;
  auto ready = detail::BatchGetCapture(static_cast<aclrtStream>(options.stream), true, false, &capturing);
  if (!ready.ok()) return ready;
  ready = s.Drain();
  if (!ready.ok()) return ready;
  if (call.graph_node &&
      aclrtSynchronizeStream(static_cast<aclrtStream>(options.stream)) != ACL_SUCCESS)
    return Status::CompletionUnknown("Scatter graph preparation could not fence its stream");
  Coordination coordination{};
  if (aclrtMemcpy(&coordination, sizeof(coordination), s.coordination, sizeof(coordination),
                  ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS)
    return Error("cannot read Scatter graph ticket baseline");
  if (coordination.result.value || coordination.claimed.value % s.config.workers)
    return Status::InvalidState("Scatter ticket state is incomplete; shutdown required");
  if (call.graph_node) {
    call.graph_completion = std::make_unique<GetGraphReport>();
    ready = call.graph_completion->Allocate(s.config.workers * sizeof(WorkerStatus));
    if (ready.ok() && s.profiling) {
      call.graph_profile = std::make_unique<GetGraphReport>();
      ready = call.graph_profile->Allocate(s.config.workers * sizeof(BatchGetWorkerProfile));
    }
    if (!ready.ok()) return ready;
  }
  ready = RegisterOutput(options.output);
  if (!ready.ok()) return ready;
  call.graph_start_sequence = coordination.claimed.value / s.config.workers;
  call.graph_stream = static_cast<aclrtStream>(options.stream);
  call.graph_active = true;
  call.submitted = call.profile_submitted = call.profile_complete = false;
  call.last_stream = nullptr;
  return Status::OK();
}
Status CpuPushTransport::FinishGraph(void* stream, bool discard) {
  auto& s = *impl_;
  auto& call = *s.invocation;
  if (!call.graph_active || stream != call.graph_stream)
    return Status::InvalidArgument("Scatter graph stream or lease does not match");
  bool capturing = false;
  auto ready = detail::BatchGetCapture(call.graph_stream, true, false, &capturing);
  if (!ready.ok()) return ready;
  // A failed fence is retryable. It does not prove that the graph or remote
  // producer has completed, so the caller must retain the execution lease.
  if (aclrtSynchronizeStream(call.graph_stream) != ACL_SUCCESS)
    return Status::CompletionUnknown("Scatter graph stream is still pending; lease retained");
  if (s.health.failed)
    return call.failure.ok() ? (call.failure = Status::InvalidState("Scatter graph failed; shutdown required")) : call.failure;
  Coordination coordination{};
  const auto completion = View().completion;
  if (aclrtMemcpy(&coordination, sizeof(coordination), s.coordination, sizeof(coordination),
                  ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS ||
      aclrtMemcpy(completion.host, completion.bytes, completion.device, completion.bytes,
                  ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS)
    return Status::CompletionUnknown("Scatter graph status unavailable; lease retained");
  const auto fail = [&](const std::string& reason) {
    s.health.failed = true;
    return call.failure = Status::Internal(reason);
  };
  if (coordination.result.value)
    return fail("Scatter graph device result=" + std::to_string(coordination.result.value));
  const auto sequence = coordination.claimed.value / s.config.workers;
  if (coordination.claimed.value % s.config.workers || sequence < call.graph_start_sequence)
    return fail("Scatter graph ticket sequence is inconsistent");
  const auto* statuses = static_cast<const WorkerStatus*>(completion.host);
  const bool replayed = call.graph_node ? std::any_of(statuses, statuses + s.config.workers,
      [&](const auto& status) { return status.sequence > call.graph_start_sequence; })
      : sequence > call.graph_start_sequence;
  if (!replayed) {
    if (!discard) return Status::InvalidState("Scatter graph has not replayed; replay or discard it");
  } else {
    const auto node_sequence = call.graph_node ? statuses[0].sequence : sequence;
    if (node_sequence <= call.graph_start_sequence || node_sequence > sequence)
      return fail("Scatter graph status is inconsistent with shared tickets");
    for (std::uint32_t worker = 0; worker < s.config.workers; ++worker)
      if (statuses[worker].magic != kMagic || statuses[worker].sequence != node_sequence ||
          statuses[worker].result != static_cast<std::uint64_t>(Result::kOk))
        return fail("Scatter graph worker " + std::to_string(worker) + " result=" +
            std::to_string(statuses[worker].result) + " sequence=" +
            std::to_string(statuses[worker].sequence));
  }
  call.pending = nullptr;
  ready = ReleaseOutput();
  if (!ready.ok()) return ready;
  // Graph destruction/discard is the caller's responsibility. These buffers
  // and cumulative device tickets remain resident for the next execution.
  call.graph_active = false;
  call.graph_stream = call.captured_stream = call.pending = call.last_stream = nullptr;
  call.prepared = nullptr;
  call.prepared_stream = nullptr;
  call.prepared_profile = nullptr;
  call.profile_complete = call.profile_submitted && replayed;
  call.profile_submitted = call.profile_complete;
  call.prepared_capturing = call.submitted = false;
  return Status::OK();
}
Status CpuPushTransport::Check(void* stream) {
  auto& s = *impl_;
  if (!s.initialized || !s.invocation->last_stream)
    return Status::InvalidState("no AICPU BatchGet has been submitted");
  if (stream != s.invocation->last_stream)
    return Status::InvalidArgument("check_batch_get_status requires the BatchGet execution stream");
  s.invocation->pending = static_cast<aclrtStream>(stream);
  return s.Drain();
}
Status CpuPushTransport::SetKernelProfiling(bool enabled) {
  auto& s = *impl_;
  if (!s.initialized) return Status::NotInitialized("CPU push is not initialized");
  auto ready = s.Drain();
  if (!ready.ok()) return ready;
  if (enabled) {
    ready = detail::AllocateAicpuProfiles(&s.profile_device, &s.profile_host,
        s.config.workers * sizeof(BatchGetWorkerProfile));
    if (!ready.ok()) return ready;
  }
  s.profiling = enabled;
  s.invocation->profile_submitted = s.invocation->profile_complete = false;
  return Status::OK();
}
Status CpuPushTransport::CopyKernelProfiles(std::vector<BatchGetKernelProfile>* profiles) const {
  const auto& s = *impl_;
  if (!s.profiling || !s.invocation->profile_submitted)
    return Status::InvalidState("no profiled CPU push launch");
  if (!s.invocation->profile_complete) {
    bool capturing = false;
    auto ready = detail::BatchGetCapture(s.invocation->last_stream, true, false, &capturing);
    if (!ready.ok()) return ready;
  }
  const auto profile = View().profile;
  auto copied = detail::CopyAicpuProfiles(profile.device, profile.host, s.config.workers, profiles);
  if (copied.ok() && s.config.device_push) for (std::size_t i = 0; i < profiles->size(); ++i) {
    const auto& raw = (*profiles)[i].aicpu_profile;
    const auto wall = raw.exit_ns - raw.enter_ns;
    const auto expected_tag = s.config.sgl_push_trusted_input ? kCpuSglPushTrustedHeadProfile :
        s.config.sgl_push_head_fast ? kCpuSglPushFastHeadProfile : kCpuSglPushHeadProfileV1;
    if (raw.head_profile_tag != expected_tag || raw.head_build_ns > wall || raw.head_doorbell_ns > wall ||
        (raw.head_doorbell_ns && raw.head_build_ns > raw.head_doorbell_ns) ||
        (i && (raw.head_build_ns || raw.head_doorbell_ns)))
      return Status::InvalidState("invalid or missing CPU SGL Push Head profile; rebuild the matching NPU Host and kernel");
  }
  if (copied.ok() && s.config.aiv) for (auto& p : *profiles) {
    // These three stages are disjoint within one worker. Check raw cycles so
    // broken timestamps cannot turn into a plausible-looking bandwidth result.
    auto remaining = p.device_finish_ns - p.device_start_ns;
    for (const auto stage : {p.aicpu_profile.request_ns, p.aicpu_profile.notify_ns, p.aicpu_profile.ack_ns}) {
      if (stage > remaining) {
        const auto& raw = p.aicpu_profile;
        return Status::InvalidState("invalid AIV CPU SGL cycle profile: core=" +
            std::to_string(&p - profiles->data()) + " start=" + std::to_string(raw.enter_ns) +
            " finish=" + std::to_string(raw.exit_ns) + " request=" + std::to_string(raw.request_ns) +
            " notify=" + std::to_string(raw.notify_ns) + " ack=" + std::to_string(raw.ack_ns) +
            "; request/notify/ack exceed worker timeline; rebuild the matching NPU Host and kernel object");
      }
      remaining -= stage;
    }
    // The shared buffer stores raw AIV cycles, never nanoseconds.
    p.kernel_start_cycle = p.device_start_ns;
    p.kernel_finish_cycle = p.device_finish_ns;
    p.drain_wait_cycles = p.aicpu_profile.ack_ns;
    p.device_start_ns = p.device_finish_ns = 0;
  }
  return copied;
}

Status CpuPushTransport::Initialize(const RemoteRegionDesc& source) {
  auto& s = *impl_;
  if (s.context || s.memory || s.initialized) return Status::InvalidState("CPU push already initialized");
  if (s.config.sge_per_wr > 16 || (s.config.sge_per_wr && !s.config.direct_output))
    return Status::InvalidArgument("sge_per_wr requires CPU SGL Write and must be in [0,16]");
  if (s.config.sgl_payload_only && (s.config.device_push || !s.config.direct_output))
    return Status::InvalidArgument("sgl_payload_only requires CPU SGL Write");
  if (s.config.sgl_pipeline && (!s.config.direct_output || s.config.sgl_payload_only))
    return Status::InvalidArgument("sgl_pipeline requires CPU SGL Write without sgl_payload_only");
  if (s.config.sgl_push_chunked && (!s.config.device_push || !s.config.direct_output))
    return Status::InvalidArgument("sgl_push_chunked requires device-pushed direct output");
  if (!s.config.peer_link || !MakeLayout(s.config.token_bytes, s.config.workers, &s.layout, s.config.direct_output) ||
      std::all_of(s.config.local_eid.begin(), s.config.local_eid.end(), [](auto b) { return b == 0; }) ||
      s.config.kernel_json.empty())
    return Status::InvalidArgument("CPU push requires a kernel path, PeerLink, local EID and valid shape");
  if (s.config.sgl_push_cooperative && !s.config.sgl_push_chunked)
    return Status::InvalidArgument("sgl_push_cooperative requires chunked device push");
  if (s.config.sgl_push_cooperative && !ValidCooperativeHeadRows(s.config.sgl_push_head_rows))
    return Status::InvalidArgument("sgl_push_cooperative requires Head rows in [8, 1024], a multiple of 8");
  if (s.config.sgl_push_publisher_only && (!s.config.sgl_push_cooperative || s.config.aiv || s.config.workers < 2))
    return Status::InvalidArgument("sgl_push_publisher_only requires AICPU cooperative push and at least 2 workers");
  if (s.config.sgl_push_head_cooperative && (!s.config.aiv || !s.config.sgl_push_chunked || s.config.sgl_push_cooperative ||
      s.config.sgl_push_publisher_only || !ValidCooperativeHeadRows(s.config.sgl_push_head_rows)))
    return Status::InvalidArgument("sgl_push_head_cooperative requires AIV chunked push, aligned Head rows and no full cooperation");
  if ((s.config.sgl_push_trusted_input || s.config.sgl_push_head_fast) &&
      (!s.config.device_push || !s.config.direct_output || !s.config.sgl_push_chunked ||
       (s.config.sgl_push_trusted_input && !s.config.aiv) || (s.config.sgl_push_head_fast && s.config.aiv)))
    return Status::InvalidArgument("sgl_push_trusted_input requires AIV chunked push; sgl_push_head_fast requires AICPU chunked push");
  if (!ValidPushHeadRows(s.config.sgl_push_head_rows) ||
      (s.config.sgl_push_head_rows != kChunkRows && !s.config.sgl_push_chunked))
    return Status::InvalidArgument("sgl_push_head_rows requires chunked device push and a value in [1, 1024]");
  if (s.config.sgl_push_chunked) s.layout.bytes += PushWorkspaceBytes(s.config.sgl_push_head_rows);
  bool loaded = false;
  if (s.config.aiv) {
#if defined(KVAF_ENABLE_AIV_BATCH_GET)
    loaded = s.config.direct_output && (s.config.device_push
        ? KvafCpuSglPushAivLoadKernel(s.config.kernel_json.c_str()) : KvafCpuSglWriteAivLoadKernel(s.config.kernel_json.c_str())) == 0;
#endif
  } else {
#if defined(KVAF_ENABLE_AICPU_CPU_PUSH)
    loaded = s.config.device_push
        ? aicpu_urma::PrepareUmdkKernel(s.config.kernel_json, aicpu_urma::UmdkKernelKind::CpuSglPush).ok()
        : aicpu_urma::LoadUmdkKernel(s.config.kernel_json.c_str());
#endif
  }
  if (!loaded) return Error("load CPU push device kernel");
  const auto coordination_bytes = s.config.aiv ? sizeof(AivCoordination) : sizeof(Coordination);
  s.source = source;
  peer::PeerRegion region;
  auto result = s.config.peer_link->LookupRegion(source.base, &region);
  if (!result.ok()) return result;
  std::uint32_t physical = 0;
  if (!d::LoadDirectHccp(&s.api) || !d::GetCurrentNpuPhysicalDeviceId(&physical) ||
      !d::AcquireDirectHccpSession(physical, 18, &s.session)) return Error("acquire direct HCCP session");
  d::CtxInitCfg cfg{};
  cfg.mode = d::kOfflineHdc;
  d::CtxInitAttr attr{};
  attr.phy_id = physical;
  std::copy(s.config.local_eid.begin(), s.config.local_eid.end(), attr.ub.eid.raw);
  if (s.api.ctx_init(&cfg, &attr, &s.context) || !s.context) return Error("create RA context");
  d::TokenId token{};
  if (s.api.token_alloc(s.context, &token, &s.token) || !s.token) return Error("allocate RA token");
  const auto status_bytes = s.config.workers * sizeof(WorkerStatus);
  if (aclrtMalloc(&s.memory, s.layout.bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
      aclrtMemset(s.memory, s.layout.bytes, 0, s.layout.staging) != ACL_SUCCESS ||
      aclrtMalloc(&s.coordination, coordination_bytes, ACL_MEM_MALLOC_NORMAL_ONLY) != ACL_SUCCESS ||
      aclrtMalloc(&s.status_device, status_bytes, ACL_MEM_MALLOC_NORMAL_ONLY) != ACL_SUCCESS ||
      aclrtMallocHost(&s.status_host, status_bytes) != ACL_SUCCESS ||
      aclrtMemset(s.coordination, coordination_bytes, 0, coordination_bytes) != ACL_SUCCESS ||
      aclrtMemset(s.status_device, status_bytes, 0, status_bytes) != ACL_SUCCESS)
    return Error("allocate workspace");
  // Match the probe's HBM registration contract; the token is session-local.
  const auto token_value = region.token_value;
  s.token_value = token_value;
  d::MrRegInfo mr{};
  mr.in.mem.addr = reinterpret_cast<std::uint64_t>(s.memory);
  mr.in.mem.size = s.layout.bytes;
  mr.in.ub.flags = d::MemRegFlags(true);
  mr.in.ub.token_value = token_value;
  mr.in.ub.token_id_handle = s.token;
  if (s.api.lmem_register(s.context, &mr, &s.memory_handle) || !s.memory_handle)
    return Error("register HBM workspace");
  static_assert(kSegmentBytes <= peer::kSegKeyBytes);
  if (mr.out.key.size < kSegmentBytes || mr.out.key.size > peer::kSegKeyBytes)
    return Error("unexpected HBM segment ABI");
  std::uint64_t segment_base = 0;
  std::memcpy(&segment_base, mr.out.key.value + 20, sizeof(segment_base));
  peer::OpenCpuPushGetRequest open{};
  open.source_bytes = source.length;
  open.hbm_base = segment_base;
  open.hbm_bytes = s.layout.bytes;
  open.npu_psn = 1;
  open.token_value = token_value;
  open.segment_bytes = kSegmentBytes;
  open.token_bytes = s.config.token_bytes;
  open.workers = s.config.workers;
  open.output_mode = s.config.direct_output ? kDirectOutput : kScatterOutput;
  if (s.config.sgl_payload_only) open.output_mode = kPayloadOnlyOutput;
  if (s.config.sgl_pipeline) open.output_mode = kChunkedOutput;
  if (s.config.device_push) open.output_mode = s.config.sgl_push_chunked ? PushOutputMode(s.config.sgl_push_head_rows, s.config.sgl_push_cooperative, s.config.sgl_push_publisher_only, s.config.sgl_push_head_cooperative) : kPipelinedOutput;
  open.sge_per_wr = s.config.sge_per_wr;
  std::copy(s.config.local_eid.begin(), s.config.local_eid.end(), open.eid);
  std::memcpy(open.segment, mr.out.key.value, open.segment_bytes);
  std::uint64_t npu_tp = 0;
  if (!d::GetPeerTp(s.api, s.context, s.config.local_eid, region.eid, "cpu_push_get", &npu_tp))
    return Error("query NPU CTP");
  open.npu_tp = npu_tp;
  for (std::uint32_t q = 0; q < kJettyCount; ++q) {
    s.channels[q] = std::make_unique<d::TargetChannel>(s.api, s.context);
    result = s.channels[q]->Initialize(s.token, token_value, 1024, 1024, 16384);
    if (!result.ok()) return result;
    const auto& key = s.channels[q]->jetty_info().key;
    open.channels[q].bytes = key.size;
    std::memcpy(open.channels[q].key, key.value, key.size);
  }
  peer::OpenCpuSglPushRequest push{};
  push.base = open;
  if (s.config.device_push) {
    push.control_psn = 1;
    if (s.config.aiv) {
      s.mailbox_channel = std::make_unique<d::TargetChannel>(s.api, s.context);
      result = s.mailbox_channel->InitializeAiv(s.token, token_value, 1024, 16384);
      if (!result.ok()) return result;
      push.control_tp = npu_tp;
      const auto& key = s.mailbox_channel->jetty_info().key;
      push.control.bytes = key.size;
      std::memcpy(push.control.key, key.value, key.size);
    } else {
#if defined(KVAF_ENABLE_AICPU_CPU_PUSH)
      s.mailbox_umdk = std::make_unique<aicpu_urma::UmdkSession>(aicpu_urma::UmdkSessionConfig{
          s.config.kernel_json, 1, s.config.peer_link, s.config.local_eid, aicpu_urma::UmdkQueueProfile::Put});
      aicpu_urma::UmdkControlStatus endpoint{};
      result = s.mailbox_umdk->PrepareMailbox(source.base, s.memory, s.layout.bytes, &endpoint);
      if (!result.ok()) return result;
      push.control_tp = endpoint.tp;
      push.control.bytes = endpoint.key_bytes;
      std::memcpy(push.control.key, endpoint.key, endpoint.key_bytes);
#endif
    }
  }
  peer::OpenCpuSglPushResponse pushed{};
  peer::OpenCpuPushGetResponse reply{};
  // Even a failed/lost response may have created CPU resources. STOP is idempotent.
  s.peer_open = true;
  result = s.config.device_push ? s.config.peer_link->OpenCpuSglPush(source.base, push, &pushed)
                                : s.config.peer_link->OpenCpuPushGet(source.base, open, &reply);
  if (s.config.device_push && result.ok()) reply = pushed.base;
  if (!result.ok()) return result;
  for (std::uint32_t q = 0; q < kJettyCount; ++q) {
    d::QpImportInfoT info{};
    if (!d::ImportPeerJetty(s.api, s.context, reply.channels[q].key, reply.channels[q].bytes,
        token_value, open.npu_tp, reply.cpu_tp, open.npu_psn, reply.cpu_psn, "cpu_push_get",
        &info, s.channels[q]->peer_jetty_output())) return Error("import CPU Jetty");
  }
  if (s.config.device_push) {
    if (!pushed.mailbox_base || pushed.mailbox_bytes < s.layout.staging || pushed.segment_bytes != kSegmentBytes ||
        !pushed.max_write_bytes || pushed.max_write_bytes > 65536)
      return Error("invalid CPU mailbox reply");
    s.mailbox.remote_base = pushed.mailbox_base;
    s.mailbox.bytes = pushed.mailbox_bytes;
    if (s.config.aiv) {
#if defined(KVAF_ENABLE_AIV_BATCH_GET)
      d::MrImportInfo imported{};
      imported.in.key.size = pushed.segment_bytes;
      std::memcpy(imported.in.key.value, pushed.segment, pushed.segment_bytes);
      imported.in.ub.flags = ((1U << 1U) | (1U << 2U)) << 1U;
      imported.in.ub.token_value = token_value;
      if (s.api.rmem_import(s.context, &imported, &s.mailbox_import) || !s.mailbox_import)
        return Error("import CPU mailbox");
      AivMailboxContext context{};
      context.max_write_bytes = pushed.max_write_bytes;
      auto& e = context.entity;
      e.magic = 0x4b564155U; e.version = 1;
      e.remote_host_ddr_address = pushed.mailbox_base;
      e.remote_host_ddr_size = pushed.mailbox_bytes;
      std::uint32_t remote_token = 0;
      std::memcpy(&remote_token, pushed.segment + 44, 4);
      e.remote_token_id = remote_token >> 8;
      e.remote_token_value = token_value;
      e.local_token_id = token.token_id;
      e.local_token_value = token_value;
      e.local_hbm_address = reinterpret_cast<std::uint64_t>(s.memory);
      e.local_hbm_size = s.layout.bytes;
      d::QpImportInfoT info{};
      if (!d::ImportPeerJetty(s.api, s.context, pushed.control.key, pushed.control.bytes, token_value,
          npu_tp, reply.cpu_tp, 1, reply.cpu_psn, "sgl_mailbox", &info, s.mailbox_channel->peer_jetty_output()))
        return Error("import CPU mailbox Jetty");
      e.tp_id = info.out.ub.tpn;
      const auto& sq = s.mailbox_channel->jetty_info().ub;
      const auto& cq = s.mailbox_channel->cq_info().out;
      e.sq_va = sq.sq_buffer_va; e.sq_db_va = sq.db_addr; e.jetty_id = sq.id;
      e.sq_depth = 4096; e.wqe_size = 64;
      e.cq_va = cq.buffer_addr; e.cq_db_va = cq.swdb_addr; e.jfc_id = cq.id;
      e.cq_depth = 16384; e.cqe_size = cq.cqe_size;
      for (std::size_t i = 0; i < 16; ++i) e.remote_eid[i] = region.eid[15 - i];
      if (!e.local_token_id || !e.remote_token_id || !e.tp_id || !e.sq_va || !e.cq_va || e.cqe_size < 32)
        return Error("invalid AIV mailbox queue ABI");
      for (auto& words : context.write_templates) {
        words[0] = (1U << 16) | (1U << 18) | (1U << 20) | (1U << 28) | (1U << 29);
        words[1] = 3U << 8; words[2] = (e.tp_id & 0xffffffU) | (1U << 24);
        words[3] = e.remote_token_id & 0xfffffU;
        std::memcpy(words + 4, e.remote_eid, 16);
        words[8] = e.remote_token_value; words[13] = e.local_token_id;
      }
      if (aclrtMalloc(&s.mailbox_device, sizeof(context), ACL_MEM_MALLOC_NORMAL_ONLY) != ACL_SUCCESS ||
          aclrtMemcpy(s.mailbox_device, sizeof(context), &context, sizeof(context), ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS)
        return Error("upload AIV mailbox context");
      s.mailbox.aiv_context = reinterpret_cast<std::uint64_t>(s.mailbox_device);
#endif
    } else {
#if defined(KVAF_ENABLE_AICPU_CPU_PUSH)
      result = s.mailbox_umdk->ConnectMailbox(pushed.mailbox_base, pushed.segment, pushed.segment_bytes,
          pushed.control.key, pushed.control.bytes, reply.cpu_tp, reply.cpu_psn);
      if (!result.ok()) return result;
      const auto context = s.mailbox_umdk->context();
      s.mailbox.session = context.session; s.mailbox.owner_pid = context.owner_pid;
#endif
    }
  }
  result = s.config.peer_link->StartCpuPushGet(source.base);
  if (!result.ok()) return result;
  s.initialized = true;
  s.views.Bind(s.invocation);
  s.views.Initialize(s.source);
  if (s.config.aiv) {
    std::fprintf(stderr, "[KVAF_AIV] CPU_SGL_WRITE protocol=3 copy=none_direct_output "
        "request_builder=simt workers=%u jettys=%u workspace_policy=huge_first\n",
        s.config.workers, kJettyCount);
  } else {
    std::fprintf(stderr, "[KVAF_AICPU] CPU_PUSH_REFERENCE commit=%s protocol=3 "
        "copy=%s barrier=dsb_sy device_optimization=O3 workspace_policy=huge_first\n",
        kReferenceCommit, s.config.direct_output ? "none_direct_output" : "per_row_memcpy_sp");
  }
  return Status::OK();
}

Status CpuPushTransport::Prepare(const BatchGetExecRequest& exec, std::optional<bool> expected_capture) {
  impl_->views.Prepare();
  auto& s = *impl_;
  auto& call = *s.invocation;
  call.prepared = nullptr;
  if (exec.execution.profile && !exec.execution.synchronize)
    return Status::InvalidArgument("profiling requires synchronize=true");
  call.prepare_started = exec.execution.profile ? BatchGetProfileNowNs() : 0;
  if (exec.execution.profile) *exec.execution.profile = {};
  if (!s.initialized || !exec.execution.stream)
    return Status::InvalidState("CPU push needs initialization and stream");
  if (s.health.failed) return Status::InvalidState("CPU push failed; shutdown required");
  const auto stream = static_cast<aclrtStream>(exec.execution.stream);
  call.profile_complete = false;
  bool capturing = false;
  auto ready = detail::BatchGetCapture(stream, exec.execution.synchronize,
                                       exec.execution.profile != nullptr, &capturing, expected_capture);
  if (!ready.ok()) return ready;
  if (call.captured_stream && call.captured_stream != stream)
    return Status::InvalidArgument("captured AICPU transport must use its capture stream");
  if (capturing) {
    if (call.pending && call.pending != stream)
      return Status::InvalidState("drain previous AICPU work outside capture on its stream");
  } else {
    ready = s.Drain();
    if (!ready.ok()) return ready;
  }
  KernelArgs checked{};
  ready = detail::BuildBatchGetKernelArgs(exec, &checked.request);
  if (!ready.ok()) return ready;
  if (checked.request.request_capacity > kMaxRequests || checked.request.token_bytes != s.config.token_bytes)
    return Status::InvalidArgument("CPU push exceeds request capacity or configured token size");
  ready = RegisterOutput(exec.request->output);
  if (!ready.ok()) return ready;
  const auto bytes = s.config.workers * sizeof(BatchGetWorkerProfile);
  if (exec.execution.profile || s.profiling) {
    if (capturing && (!s.profile_device || !s.profile_host))
      return Status::InvalidState("enable kernel profiling before capture");
    ready = detail::AllocateAicpuProfiles(&s.profile_device, &s.profile_host, bytes);
    if (!ready.ok()) return ready;
  }
  call.prepared_capturing = capturing;
  call.prepared = exec.request;
  call.prepared_stream = exec.execution.stream;
  call.prepared_profile = exec.execution.profile;
  return Status::OK();
}
Status CpuPushTransport::Execute(const BatchGetExecRequest& exec) {
  auto ready = Prepare(exec);
  return ready.ok() ? ExecutePrepared(exec) : ready;
}
Status CpuPushTransport::ExecutePrepared(const BatchGetExecRequest& exec) {
  return LaunchPrepared(exec, View(), impl_->invocation, impl_->config.aiv);
}
Status CpuPushTransport::LaunchPrepared(const BatchGetExecRequest& exec,
                                        const aicpu_urma::ScatterLaunchView& view, ExecutionState* state, bool aiv) {
  const auto submit_started = GetHostTimingStart(exec.host_timing);
  auto* invocation = dynamic_cast<aicpu_urma::AicpuGetInvocation*>(state);
  auto valid_view = view.common.Validate(invocation, ExecutionDirection::Get);
  if (!valid_view.ok()) return valid_view;
  auto* profile = exec.execution.profile;
  if (profile && !exec.execution.synchronize) return Status::InvalidArgument("profiling requires synchronize=true");
  auto& call = *invocation;
  if (!call.prepared || call.prepared != exec.request || call.prepared_stream != exec.execution.stream ||
      call.prepared_profile != profile)
    return Status::InvalidState("Scatter resources were not prepared for this request");
  call.prepared = nullptr;
  const auto begin = call.prepare_started;
  Status result;

  KernelArgs args{};
  result = detail::BuildBatchGetKernelArgs(exec, &args.request);
  args.request.canonical_base = view.common.region().canonical_base;
  args.request.logical_bytes = view.common.region().logical_bytes;
  if (!result.ok()) return result;
  if (args.request.request_capacity > kMaxRequests || args.request.token_bytes != view.options.token_bytes)
    return Status::InvalidArgument("CPU push exceeds request capacity or configured token size");
  const auto profile_bytes = view.options.workers * sizeof(BatchGetWorkerProfile);
  args.workspace = detail::PointerValue(view.workspace);
  args.output = detail::PointerValue(exec.request->output.data);
  args.output_bytes = exec.request->output.bytes;
  args.coordination = detail::PointerValue(view.coordination);
  args.status = detail::PointerValue(view.completion.device);
  args.profile = (profile || view.profiling) ? detail::PointerValue(view.profile.device) : 0;
  args.workers = view.options.workers;
  if ((view.sgl_pipeline && !view.device_push) || view.sgl_push_chunked) args.sequence = kChunkPipelineLaunch;
  if (view.sgl_push_chunked) args.sequence = PushLaunch(view.sgl_push_head_rows, view.sgl_push_cooperative, view.sgl_push_publisher_only, view.sgl_push_head_cooperative, view.sgl_push_trusted_input, view.sgl_push_head_fast);
  const CpuSglWriteArgs direct_args{args, view.output_target};
  const CpuSglPushArgs pushed_args{direct_args, view.mailbox};
  const auto stream = static_cast<aclrtStream>(exec.execution.stream);
  call.pending = call.last_stream = stream;
  if (call.prepared_capturing) call.captured_stream = stream;
  auto stamp = profile ? BatchGetProfileNowNs() : 0;
  if (profile) profile->prepare_ns = stamp - begin;
  int launched = -1;
  if (aiv) {
#if defined(KVAF_ENABLE_AIV_BATCH_GET)
    launched = view.device_push ? KvafCpuSglPushAivLaunch(&pushed_args, stream) : KvafCpuSglWriteAivLaunch(&direct_args, stream);
#endif
  } else {
#if defined(KVAF_ENABLE_AICPU_CPU_PUSH)
    launched = view.device_push
        ? aicpu_urma::LaunchUmdkKernel("KvafAicpuCpuSglPushExecutionV1", &pushed_args, sizeof(pushed_args), stream, args.workers)
        : view.direct_output
        ? aicpu_urma::LaunchUmdkKernel("KvafAicpuCpuSglWriteExecutionV1", &direct_args, sizeof(direct_args), stream, args.workers)
        : aicpu_urma::LaunchUmdkKernel("KvafAicpuCpuPushScatterExecutionV3", &args, sizeof(args), stream, args.workers);
#endif
  }
  if (launched) {
    view.health->failed = true;
    return call.failure = Error("launch kernel");
  }
  call.submitted = true;
  call.profile_submitted = args.profile != 0;
  GetHostTimingRecord(exec.host_timing, &GetProviderTiming::submit_ns, submit_started);
  const auto completion_started = GetHostTimingStart(exec.host_timing);
  if (profile) { const auto now = BatchGetProfileNowNs(); profile->launch_ns = now - stamp; stamp = now; }
  if (!exec.execution.synchronize) return Status::OK();
  if (profile && aclrtMemcpyAsync(view.profile.host, profile_bytes, view.profile.device, profile_bytes,
                                 ACL_MEMCPY_DEVICE_TO_HOST, stream) != ACL_SUCCESS) {
    view.health->failed = true; return call.failure = Error("enqueue profiling result");
  }
  if (profile) { const auto now = BatchGetProfileNowNs(); profile->status_enqueue_ns = now - stamp; stamp = now; }
  result = DrainScatter(view, call);
  if (!result.ok()) return result;
  if (profile) {
    const auto now = BatchGetProfileNowNs(); profile->wait_ns = now - stamp; stamp = now;
    profile->worker_count = view.options.workers;
    std::copy_n(static_cast<const BatchGetWorkerProfile*>(view.profile.host), view.options.workers, profile->workers.begin());
    const auto end = BatchGetProfileNowNs(); profile->finish_ns = end - stamp; profile->total_ns = end - begin;
  }
  GetHostTimingRecord(exec.host_timing, &GetProviderTiming::completion_ns, completion_started);
  return Status::OK();
}

Status CpuPushTransport::Shutdown() {
  impl_->views.Close();
  auto& s = *impl_;
  // Completed eager work no longer depends on its caller-owned stream.
  if (const auto stream = s.invocation->pending ? s.invocation->pending : s.invocation->captured_stream) {
    bool capturing = false;
    auto allowed = detail::BatchGetCapture(stream, true, false, &capturing);
    if (!allowed.ok()) return allowed;
  }
  // A healthy enqueued request still needs the CPU producer. Drain it before
  // STOP; after an execution failure, STOP must run even if draining failed.
  const auto drained = s.health.failed ? Status::OK() : s.Drain();
  if (s.config.device_push) {
    const auto stream = s.invocation->pending ? s.invocation->pending : s.invocation->captured_stream;
    if (stream && aclrtSynchronizeStream(stream) != ACL_SUCCESS)
      return Status::CompletionUnknown("device mailbox sender is not fenced; both mailboxes and output retained");
  }
  // Stop descriptor WRITE initiators before CPU STOP may release its mailbox.
  // Payload targets remain registered until the CPU data queues have stopped.
  if (s.mailbox_channel) {
    auto closed = s.mailbox_channel->Shutdown(); if (!closed.ok()) return closed;
    s.mailbox_channel.reset();
  }
#if defined(KVAF_ENABLE_AICPU_CPU_PUSH)
  if (s.mailbox_umdk) {
    auto closed = s.mailbox_umdk->Shutdown(); if (!closed.ok()) return closed;
    s.mailbox_umdk.reset();
  }
#endif
  // Stop the remote initiator before releasing any HBM, even after kernel failure.
  if (s.peer_open) {
    auto stopped = s.config.peer_link->StopCpuPushGet(s.source.base);
    if (!stopped.ok()) return stopped;
    s.peer_open = false;
  }
  const auto remaining = s.invocation->pending ? s.invocation->pending : s.invocation->captured_stream;
  if (remaining && aclrtSynchronizeStream(remaining) != ACL_SUCCESS)
    return Error("stream still failed/pending; HBM retained");
  s.invocation->pending = nullptr;
  for (auto& channel : s.channels) if (channel) {
    auto closed = channel->Shutdown();
    if (!closed.ok()) return closed;
    channel.reset();
  }
  for (auto it = s.outputs.begin(); it != s.outputs.end();) {
    if (it->second.handle && s.api.lmem_unregister(s.context, it->second.handle))
      return Error("unregister retained output");
    it = s.outputs.erase(it);
  }
  s.bound_outputs.clear();
  if (s.mailbox_import) {
    if (s.api.rmem_unimport(s.context, s.mailbox_import)) return Error("unimport CPU mailbox");
    s.mailbox_import = nullptr;
  }
  if (s.mailbox_device) {
    if (aclrtFree(s.mailbox_device) != ACL_SUCCESS) return Error("free mailbox context");
    s.mailbox_device = nullptr;
  }
  if (s.memory_handle) {
    if (s.api.lmem_unregister(s.context, s.memory_handle)) return Error("unregister HBM");
    s.memory_handle = nullptr;
  }
  if (s.token) { if (s.api.token_free(s.context, s.token)) return Error("free RA token"); s.token = nullptr; }
  if (s.context) { if (s.api.ctx_deinit(s.context)) return Error("destroy RA context"); s.context = nullptr; }
  if (s.session) { d::ReleaseDirectHccpSession(s.session); s.session = nullptr; }
  d::CloseDirectHccp(&s.api);
  for (auto buffer : {&s.memory, &s.coordination, &s.status_device, &s.profile_device}) {
    if (*buffer && aclrtFree(*buffer) != ACL_SUCCESS) return Error("free device buffer");
    *buffer = nullptr;
  }
  for (auto buffer : {&s.status_host, &s.profile_host}) {
    if (*buffer && aclrtFreeHost(*buffer) != ACL_SUCCESS) return Error("free Host buffer");
    *buffer = nullptr;
  }
  s.invocation->last_stream = s.invocation->captured_stream = s.invocation->graph_stream = nullptr;
  s.invocation->graph_active = false;
  s.initialized = s.health.failed = false;
  s.profiling = s.invocation->profile_submitted = s.invocation->profile_complete =
      s.invocation->submitted = false;
  s.invocation->failure = Status::OK();
  return drained;
}
}  // namespace kvaf::cpu_push
