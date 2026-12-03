#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <utility>

#include "get/common/aicpu/include/kvaf_aicpu_batch_get.h"
#include "batch_get_args.h"
#include "aicpu_batch_get_capture.h"
#include "aicpu_batch_get_profile.h"
#include "cpu_gather.h"
#include "aicpu_urma/session.h"
#include "get_host_timing.h"
namespace kvaf::aicpu_urma {
namespace {
Status InvalidArgument(std::string s) { return Status::InvalidArgument(std::move(s)); }
Status Internal(std::string s) { return Status::Internal(std::move(s)); }
using kvaf::detail::BatchGetExecutionState;
using kvaf::detail::BuildBatchGetKernelArgs;
using kvaf::detail::PointerValue;

}  // namespace
struct BatchGetTransport::Impl {
  Impl(UmdkSession& shared, std::uint32_t token, bool direct, std::uint64_t budget,
       std::uint32_t wave_wrs, std::optional<std::uint32_t> address_groups, bool prepared, bool coalesce)
      : session(shared), token_bytes(token), direct_addresses(direct), ddr_bytes(budget),
        read_wave_wrs(wave_wrs), address_groups_per_post(address_groups), prepared_data(prepared),
        coalesce_output_sges(coalesce) {}
  UmdkSession& session;
  std::uint32_t token_bytes;
  bool direct_addresses;
  std::uint64_t ddr_bytes;
  std::uint32_t read_wave_wrs;
  std::optional<std::uint32_t> address_groups_per_post;
  bool prepared_data;
  bool coalesce_output_sges;
  std::uint32_t window_capacity{};
  RemoteRegionDesc region;
  RemoteRegionDesc remote_workspace;
  BatchGetExecutionState execution;
  void* workspace{nullptr};
  void* control{nullptr};
  void* status_host{nullptr};
  void* profile_device{nullptr};
  void* profile_host{nullptr};
  void* trace_device{nullptr};
  void* trace_host{nullptr};
  std::uint64_t cpu_session{}, cpu_epoch{}, cpu_region{};
  std::size_t TraceBytes() const {
    return session.config().workers * kGatherProfileCapacity * sizeof(GatherProfileTraceEntry);
  }
  using Invocation = AicpuGetInvocation;
  ExecutionViewState views;
  Invocation default_invocation{this};
  Invocation* invocation{&default_invocation};
  bool profiling{false};
  std::size_t ProfileBytes() const { return session.config().workers * sizeof(BatchGetWorkerProfile); }
  bool initialized{false}, cpu_enabled{false};
  std::optional<std::uint32_t> peer_gather_capabilities;
  Status Drain(const char* stage = "drain", bool check_status = true);
};
static Status ValidateGather(const GatherLaunchView& view, AicpuGetInvocation& call) {
  const auto* reports = static_cast<const GatherReadStatus*>(view.completion.host);
  const auto sequence = reports[0].sequence;
  if (call.graph_active) {
    bool replayed = false;
    for (unsigned worker = 0; worker < view.options.workers; ++worker)
      replayed = replayed || reports[worker].sequence > call.graph_start_sequence;
    if (!replayed) return Status::InvalidState("Gather graph has not been replayed");
  }
  // Preserve the actual worker error before reporting stale slots from a partial launch.
  for (unsigned worker = 0; worker < view.options.workers; ++worker)
    if (reports[worker].magic == kGatherStatusMagic && reports[worker].result)
      return call.failure = Internal("GatherRead worker " + std::to_string(worker) +
          " failed: sequence=" + std::to_string(reports[worker].sequence) +
          " phase=" + std::to_string(reports[worker].phase) +
          " result=" + std::to_string(reports[worker].result));
  for (unsigned worker = 0; worker < view.options.workers; ++worker) {
    if (reports[worker].magic != kGatherStatusMagic || !sequence || reports[worker].sequence != sequence)
      return call.failure = Internal("GatherRead worker status is stale or incomplete");
    if (view.pull_groups == kGatherPreparedPullEnabled &&
        reports[worker].prepared_mode_stamp != kGatherPreparedPullMagic)
      return call.failure = Internal("loaded AICPU package does not support prepared Gather; rebuild and reinstall it");
    if (view.coalesce_output_sges &&
        reports[worker].sge_mode_stamp != (kGatherDstSgeModeCookie | 1U))
      return call.failure = Internal("loaded AICPU package does not support coalesced destination SGEs; rebuild and reinstall it");
  }
  call.sequence = sequence;
  return Status::OK();
}
static Status DrainGather(const GatherLaunchView& view, AicpuGetInvocation& call, const char* stage,
                           bool completion_enqueued = false, bool check_status = true) {
  const auto stream = call.pending ? call.pending : call.captured_stream;
  if (!stream) return check_status ? call.failure : Status::OK();
  bool capturing = false;
  auto allowed = kvaf::detail::BatchGetCapture(stream, true, false, &capturing);
  if (!allowed.ok()) return allowed;
  if (check_status && call.failure.ok() && call.submitted && !completion_enqueued &&
      aclrtMemcpyAsync(view.completion.host, view.completion.bytes, view.completion.device,
                       view.completion.bytes, ACL_MEMCPY_DEVICE_TO_HOST, stream) != ACL_SUCCESS)
    return Internal("GatherRead status enqueue failed; resources retained");
  const auto result = aclrtSynchronizeStream(stream);
  if (result != ACL_SUCCESS) {
    const char* detail = aclGetRecentErrMsg();
    return Internal("GatherRead stream synchronization failed: acl=" + std::to_string(result) +
                    " stage=" + stage + " workers=" + std::to_string(view.options.workers) +
                    " source_mode=" + (view.direct_addresses ? "direct" : "table") +
                    "; buffers retained; detail=" + (detail ? detail : "unavailable"));
  }
  call.pending = nullptr;
  if (!check_status || !call.submitted) return Status::OK();
  if (!call.failure.ok()) return call.failure;
  auto checked = ValidateGather(view, call);
  call.completion_checked = checked.ok();
  return checked;
}

BatchGetTransport::BatchGetTransport(UmdkSession& session, std::uint32_t token_bytes,
                                     bool direct_addresses, std::uint64_t ddr_bytes,
                                     std::uint32_t read_wave_wrs,
                                     std::optional<std::uint32_t> address_groups_per_post, bool prepared_data,
                                     bool coalesce_output_sges)
    : impl_(std::make_unique<Impl>(session, token_bytes, direct_addresses, ddr_bytes, read_wave_wrs,
                                   address_groups_per_post, prepared_data, coalesce_output_sges)) {}
BatchGetTransport::~BatchGetTransport() = default;
std::unique_ptr<ExecutionState> BatchGetTransport::CreateExecutionState() {
  return std::make_unique<Impl::Invocation>(impl_.get());
}
Status BatchGetTransport::BindExecutionState(ExecutionState* state) {
  auto* typed = state ? dynamic_cast<Impl::Invocation*>(state) : &impl_->default_invocation;
  if (!typed || typed->owner != impl_.get()) return Status::InvalidArgument("Get invocation belongs to another resource");
  impl_->invocation = typed;
  impl_->views.Bind(typed);
  return Status::OK();
}
GatherLaunchView BatchGetTransport::View() const {
  const auto& call = *impl_->invocation;
  const auto* status = call.graph_completion.get();
  const auto* profile = call.graph_profile.get();
  return {impl_->views.View(ExecutionDirection::Get),
      {impl_->session.session(), impl_->session.owner_pid()},
      {impl_->session.config().workers, impl_->token_bytes, impl_->window_capacity,
       impl_->read_wave_wrs}, impl_->direct_addresses,
      impl_->remote_workspace, impl_->workspace,
      {status ? status->device : impl_->execution.status,
       status ? status->host : impl_->status_host, impl_->execution.status_bytes},
      {profile ? profile->device : impl_->profile_device,
       profile ? profile->host : impl_->profile_host,
       impl_->ProfileBytes()},
      impl_->control, impl_->profiling, impl_->cpu_enabled ?
          (impl_->prepared_data ? kGatherPreparedPullEnabled : kGatherChunkedPullEnabled) : 0U,
      impl_->coalesce_output_sges};
}
Status BatchGetTransport::Impl::Drain(const char* stage, bool check_status) {
  GatherLaunchView view;
  view.options.workers = session.config().workers; view.direct_addresses = direct_addresses;
  view.pull_groups = prepared_data ? kGatherPreparedPullEnabled : 0U;
  view.coalesce_output_sges = coalesce_output_sges;
  const auto* report = invocation->graph_completion.get();
  view.completion = {report ? report->device : execution.status,
                     report ? report->host : status_host, execution.status_bytes};
  return DrainGather(view, *invocation, stage, false, check_status);
}
Status BatchGetTransport::Drain(bool check_status) { return impl_->Drain("drain", check_status); }
Status BatchGetTransport::Check(aclrtStream stream) {
  auto& call = *impl_->invocation;
  if (!impl_->initialized || !call.submitted)
    return Status::InvalidState("no AICPU BatchGet has been submitted");
  if (stream != call.last_stream)
    return InvalidArgument("check_batch_get_status requires the BatchGet execution stream");
  if (!call.captured_stream && call.completion_checked) return call.failure;
  call.pending = stream;
  return impl_->Drain("check");
}
Status BatchGetTransport::PrepareGraph(const GetGraphOptions& options) {
  auto& call = *impl_->invocation;
  if (!impl_->initialized) return Status::NotInitialized("Gather is not initialized");
  if (call.graph_active || call.captured_stream) return Status::Busy("Gather capture already bound");
  if (!options.output.valid() || options.output.device != DeviceKind::kNpu ||
      !options.request_capacity)
    return InvalidArgument("Gather graph requires output and valid request capacity");
  bool capturing = false;
  auto ready = kvaf::detail::BatchGetCapture(static_cast<aclrtStream>(options.stream), true, false, &capturing);
  if (!ready.ok()) return ready;
  ready = impl_->Drain("graph_prepare");
  if (ready.ok() && call.graph_node &&
      aclrtSynchronizeStream(static_cast<aclrtStream>(options.stream)) != ACL_SUCCESS)
    return Status::CompletionUnknown("Gather graph preparation could not fence its stream");
  if (ready.ok() && !impl_->cpu_enabled) ready = Warmup();
  if (!ready.ok()) return ready;
  GatherExecutionControl control{};
  if (aclrtMemcpy(&control, sizeof(control), impl_->control, sizeof(control), ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS)
    return Internal("cannot read Gather graph sequence baseline");
  if (control.failed || control.claimed % impl_->session.config().workers)
    return Status::InvalidState("Gather execution failed or incomplete; shutdown required");
  if (call.graph_node) {
    call.graph_completion = std::make_unique<GetGraphReport>();
    ready = call.graph_completion->Allocate(impl_->execution.status_bytes);
    if (ready.ok() && impl_->profiling) {
      call.graph_profile = std::make_unique<GetGraphReport>();
      ready = call.graph_profile->Allocate(impl_->ProfileBytes());
    }
    if (!ready.ok()) return ready;
  }
  ready = impl_->session.PinBuffer(impl_->remote_workspace.base, options.output.data, options.output.bytes);
  if (!ready.ok()) return ready;
  call.graph_start_sequence = control.claimed / impl_->session.config().workers;
  call.graph_stream = static_cast<aclrtStream>(options.stream);
  call.graph_active = true;
  call.submitted = call.profile_submitted = call.profile_complete = call.completion_checked = false;
  call.last_stream = nullptr;
  return Status::OK();
}
Status BatchGetTransport::FinishGraph(void* stream, bool discard) {
  auto& call = *impl_->invocation;
  if (!call.graph_active) return Status::NotFound("Gather graph lease not found");
  if (!stream || stream != call.graph_stream)
    return InvalidArgument("graph release requires its prepared execution stream");
  bool capturing = false;
  auto ready = kvaf::detail::BatchGetCapture(static_cast<aclrtStream>(stream), true, false, &capturing);
  if (!ready.ok()) return ready;
  if (aclrtSynchronizeStream(static_cast<aclrtStream>(stream)) != ACL_SUCCESS)
    return Status::CompletionUnknown("Gather graph completion unresolved; resources retained");
  if (!call.failure.ok()) return call.failure;
  bool replay_completed = false;
  if (call.captured_stream) {
    const auto view = View();
    GatherExecutionControl control{};
    if (aclrtMemcpy(&control, sizeof(control), impl_->control, sizeof(control), ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS ||
        aclrtMemcpy(view.completion.host, view.completion.bytes, view.completion.device,
                    view.completion.bytes, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS)
      return Status::CompletionUnknown("cannot read Gather graph status; resources retained");
    const auto sequence = control.claimed / view.options.workers;
    if (control.failed || control.claimed % view.options.workers || sequence < call.graph_start_sequence)
      return call.failure = Internal("Gather graph device failed or ticket sequence is incomplete");
    const auto* reports = static_cast<const GatherReadStatus*>(view.completion.host);
    const bool replayed = call.graph_node ? std::any_of(reports, reports + view.options.workers,
        [&](const auto& report) { return report.sequence > call.graph_start_sequence; })
        : sequence > call.graph_start_sequence;
    if (!replayed) {
      if (!discard) return Status::InvalidState("Gather graph has not been replayed");
    } else {
      ready = ValidateGather(view, call);
      if (!ready.ok()) return ready;
      if (call.sequence > sequence || (!call.graph_node && call.sequence != sequence))
        return call.failure = Internal("Gather graph status is inconsistent with shared tickets");
      replay_completed = true;
    }
  }
  // The caller owns graph destruction. Only after it has stopped replaying may
  // the owner retire this graph's registrations and release its execution lease.
  call.graph_active = false;
  call.graph_stream = call.captured_stream = call.pending = call.last_stream = nullptr;
  call.prepared = nullptr;
  call.prepared_stream = nullptr;
  call.prepared_profile = nullptr;
  call.prepared_capturing = false;
  call.submitted = false;
  call.completion_checked = false;
  call.profile_complete = call.profile_submitted && replay_completed;
  call.profile_submitted = call.profile_complete;
  return Status::OK();
}
Status BatchGetTransport::SetKernelProfiling(bool enabled) {
  if (!impl_->initialized) return Status::NotInitialized("GatherRead is not initialized");
  auto ready = impl_->Drain();
  if (!ready.ok()) return ready;
  if (enabled) {
    ready = kvaf::detail::AllocateAicpuProfiles(&impl_->profile_device, &impl_->profile_host,
        impl_->ProfileBytes());
    if (!ready.ok()) return ready;
    if (!impl_->trace_device && aclrtMalloc(&impl_->trace_device, impl_->TraceBytes(),
                                           ACL_MEM_MALLOC_NORMAL_ONLY) != ACL_SUCCESS)
      return Internal("cannot allocate Gather correlation trace");
    if (!impl_->trace_host && aclrtMallocHost(&impl_->trace_host, impl_->TraceBytes()) != ACL_SUCCESS)
      return Internal("cannot allocate Gather correlation trace Host buffer");
    if (aclrtMemset(impl_->trace_device, impl_->TraceBytes(), 0, impl_->TraceBytes()) != ACL_SUCCESS)
      return Internal("cannot reset Gather correlation trace");
  }
  const auto trace_address = enabled ? reinterpret_cast<std::uint64_t>(impl_->trace_device) : 0U;
  auto* trace_control = static_cast<std::uint8_t*>(impl_->control) + offsetof(GatherExecutionControl, profile_trace);
  if (aclrtMemcpy(trace_control, sizeof(trace_address), &trace_address, sizeof(trace_address),
                  ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS)
    return Internal("cannot configure Gather correlation trace");
  impl_->profiling = enabled;
  impl_->invocation->profile_submitted = impl_->invocation->profile_complete = false;
  return Status::OK();
}
Status BatchGetTransport::CopyKernelProfiles(std::vector<BatchGetKernelProfile>* profiles) const {
  const auto& call = *impl_->invocation;
  if (!impl_->profiling || !call.profile_submitted)
    return Status::InvalidState("no profiled GatherRead launch");
  if (!call.profile_complete) {
    bool capturing = false;
    auto ready = kvaf::detail::BatchGetCapture(call.last_stream, true, false, &capturing);
    if (!ready.ok()) return ready;
  }
  const auto view = View();
  auto copied = kvaf::detail::CopyAicpuProfiles(view.profile.device, view.profile.host,
                                                view.options.workers, profiles);
  if (!copied.ok()) return copied;
  if (aclrtMemcpy(view.completion.host, view.completion.bytes, view.completion.device,
                  view.completion.bytes, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS)
    return Internal("cannot read Gather ready progress counters");
  const auto* reports = static_cast<const GatherReadStatus*>(view.completion.host);
  if (impl_->trace_device && aclrtMemcpy(impl_->trace_host, impl_->TraceBytes(), impl_->trace_device,
                                       impl_->TraceBytes(), ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS)
    return Internal("cannot read Gather correlation trace");
  const auto controls = view.remote_workspace.base +
      GatherStagingBytes(view.options.token_bytes, view.options.workers, view.options.window_capacity) +
      view.options.workers * GatherLaneDescriptorBytes(view.options.workers, view.options.window_capacity);
  for (unsigned w = 0; w < view.options.workers; ++w) {
    (*profiles)[w].gather_ready_progress = GatherReadyProgress(reports[w], (*profiles)[w].aicpu_profile);
    (*profiles)[w].gather_pull_progress = GatherPullProgress(reports[w], (*profiles)[w].aicpu_profile);
    (*profiles)[w].gather_link = GatherProfileCorrelation(reports[w], (*profiles)[w].aicpu_profile,
        impl_->cpu_session, controls + w * sizeof(peer::GatherControl), w, impl_->cpu_epoch, impl_->cpu_region);
    (*profiles)[w].gather_trace.clear();
    if (impl_->trace_host) {
      const auto* entries = static_cast<const GatherProfileTraceEntry*>(impl_->trace_host) + w * kGatherProfileCapacity;
      for (std::size_t i = 0; i < kGatherProfileCapacity; ++i)
        if (entries[i].sequence) (*profiles)[w].gather_trace.push_back(entries[i]);
      auto& trace = (*profiles)[w].gather_trace;
      std::sort(trace.begin(), trace.end(), [](const auto& a, const auto& b) { return a.sequence < b.sequence; });
    }
  }
  return Status::OK();
}
Status BatchGetTransport::Initialize(const RemoteRegionDesc& region) {
  if (impl_->initialized) return Status::InvalidState("UMDK operator already initialized");
  if (!ValidGatherReadWaveConfig(impl_->read_wave_wrs))
    return InvalidArgument("gather_read_wave_wrs must be in [1, 4096]");
  const auto workers = impl_->session.config().workers;
  if (!impl_->session.config().peer_link || !impl_->token_bytes || !workers ||
      workers > kGatherMaxWorkers)
    return InvalidArgument("Gather requires a peer link, token size and valid worker count");
  GatherExecutionControl initial{};
  initial.chunks = impl_->session.config().chunks;
  initial.coalesce_output_sges = impl_->coalesce_output_sges ? 1U : 0U;
  if (!ResolveGatherAddressGroupsPerPost(impl_->address_groups_per_post,
          std::getenv("KVAF_GATHER_ADDRESS_GROUPS_PER_POST"), &initial.address_groups_per_post))
    return InvalidArgument("gather_address_groups_per_post / KVAF_GATHER_ADDRESS_GROUPS_PER_POST "
                           "must be a positive integer");
  if (!initial.chunks.valid()) return InvalidArgument("Gather sized chunks require divisor >= 2 and 1..32 tails");
  if (initial.chunks.enabled())
    return InvalidArgument("GatherRead pipeline requires fixed windows");
  peer::PeerRegion workspace;
  auto found = impl_->session.config().peer_link->PrepareGatherWindow(
      region.base, impl_->ddr_bytes, impl_->token_bytes, workers, &workspace, &impl_->window_capacity);
  if (!found.ok()) return found;
  const auto workspace_bytes = GatherRemoteWorkspaceBytes(impl_->token_bytes, workers, impl_->window_capacity);
  if (!workspace.base || (workspace.base & 63U) || workspace.length != workspace_bytes ||
      workspace.base > UINT64_MAX - workspace.length)
    return InvalidArgument("Gather received an invalid remote workspace");
  if (impl_->read_wave_wrs == kGatherDefaultReadWaveWrs)
    std::fprintf(stderr, "[KVAF] GATHER_READ_CONFIG workers=%u read_wave_wrs=auto "
        "miss_count_threshold=8192 small_wave_wrs=512 large_wave_wrs=64 window_capacity=%u "
        "address_groups_per_post=%u prepared_data=%u dst_sge_mode=%s\n",
        workers, impl_->window_capacity, initial.address_groups_per_post, impl_->prepared_data ? 1U : 0U,
        impl_->coalesce_output_sges ? "coalesced" : "token");
  else
    std::fprintf(stderr, "[KVAF] GATHER_READ_CONFIG workers=%u read_wave_wrs=%u "
        "read_wave_mode=fixed window_capacity=%u address_groups_per_post=%u prepared_data=%u dst_sge_mode=%s\n",
        workers, impl_->read_wave_wrs, impl_->window_capacity, initial.address_groups_per_post,
        impl_->prepared_data ? 1U : 0U, impl_->coalesce_output_sges ? "coalesced" : "token");
  impl_->region = region;
  impl_->cpu_session = workspace.session_id;
  impl_->cpu_epoch = workspace.epoch;
  impl_->cpu_region = workspace.region_id;
  impl_->remote_workspace = {workspace.base, workspace.length, 0, DeviceKind::kCpu};
  auto& state = impl_->execution;
  state.status_bytes = impl_->session.config().workers * sizeof(GatherReadStatus);
  if (aclrtMalloc(&state.status, state.status_bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
      aclrtMalloc(&impl_->workspace, GatherWorkspaceBytes(workers, impl_->window_capacity),
                  ACL_MEM_MALLOC_HUGE_FIRST) !=
          ACL_SUCCESS ||
      aclrtMallocHost(&impl_->status_host, state.status_bytes) != ACL_SUCCESS ||
      aclrtMalloc(&impl_->control, sizeof(GatherExecutionControl), ACL_MEM_MALLOC_NORMAL_ONLY) != ACL_SUCCESS ||
      aclrtMemcpy(impl_->control, sizeof(initial), &initial, sizeof(initial), ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS ||
      aclrtMemset(state.status, state.status_bytes, 0, state.status_bytes) != ACL_SUCCESS) {
    (void)Shutdown();
    return Internal("failed to allocate UMDK execution buffers");
  }
  impl_->initialized = true;
  impl_->views.Bind(impl_->invocation);
  impl_->views.Initialize(region);
  return Status::OK();
}
Status BatchGetTransport::Shutdown() {
  impl_->views.Close();
  auto drained = impl_->Drain("shutdown", false);
  if (!drained.ok()) return drained;
  if (impl_->workspace) (void)aclrtFree(impl_->workspace);
  if (impl_->control) (void)aclrtFree(impl_->control);
  if (impl_->status_host) (void)aclrtFreeHost(impl_->status_host);
  if (impl_->profile_device) (void)aclrtFree(impl_->profile_device);
  if (impl_->profile_host) (void)aclrtFreeHost(impl_->profile_host);
  if (impl_->trace_device) (void)aclrtFree(impl_->trace_device);
  if (impl_->trace_host) (void)aclrtFreeHost(impl_->trace_host);
  if (impl_->execution.status) (void)aclrtFree(impl_->execution.status);
  impl_->workspace = impl_->status_host = nullptr;
  impl_->profile_device = impl_->profile_host = nullptr;
  impl_->trace_device = impl_->trace_host = nullptr;
  impl_->cpu_session = 0U;
  impl_->cpu_epoch = impl_->cpu_region = 0U;
  impl_->execution = {};
  impl_->remote_workspace = {};
  impl_->control = nullptr;
  *impl_->invocation = Impl::Invocation{impl_.get()};
  impl_->profiling = false;
  impl_->initialized = impl_->cpu_enabled = false;
  impl_->peer_gather_capabilities.reset();
  return Status::OK();
}
Status BatchGetTransport::Warmup() {
  if (!impl_->initialized) return Status::NotInitialized("Gather not initialized");
  const auto workers = impl_->session.config().workers;
  auto s =
      impl_->session.Ensure(impl_->remote_workspace.base, impl_->workspace,
                            GatherWorkspaceBytes(workers, impl_->window_capacity));
  if (!s.ok()) return s;
  if (!impl_->peer_gather_capabilities) {
    const auto staging = impl_->remote_workspace.base;
    const auto controls = staging + GatherStagingBytes(impl_->token_bytes, workers, impl_->window_capacity) +
                          workers * GatherLaneDescriptorBytes(workers, impl_->window_capacity);
    std::uint32_t capabilities = 0U;
    s = impl_->session.config().peer_link->EnableGatherLanesWithCapabilities(
        impl_->region.base, controls, workers, capabilities);
    if (!s.ok()) return s;
    impl_->peer_gather_capabilities = capabilities;
  }
  const auto capabilities = *impl_->peer_gather_capabilities;
  if (!(capabilities & peer::kGatherLanesChunkedPullGroups))
    return Status::InvalidState("GatherRead pipeline requires a CPU service with chunked address support");
  impl_->cpu_enabled = true;
  return Status::OK();
}
Status BatchGetTransport::Prepare(const BatchGetExecRequest& exec, std::optional<bool> expected_capture) {
  impl_->views.Prepare();
  auto& call = *impl_->invocation;
  call.prepared = nullptr;
  if (exec.execution.profile && !exec.execution.synchronize)
    return InvalidArgument("BatchGet profiling requires synchronize=true");
  call.prepare_started = exec.execution.profile ? BatchGetProfileNowNs() : 0;
  if (exec.execution.profile) *exec.execution.profile = {};
  if (!impl_->initialized || !exec.execution.stream)
    return InvalidArgument("UMDK BatchGet needs initialization and stream");
  if (!call.failure.ok()) return call.failure;
  const auto stream = static_cast<aclrtStream>(exec.execution.stream);
  bool capturing = false;
  auto allowed = kvaf::detail::BatchGetCapture(stream, exec.execution.synchronize,
                                              exec.execution.profile != nullptr, &capturing, expected_capture);
  if (!allowed.ok()) return allowed;
  if (call.captured_stream && call.captured_stream != stream)
    return InvalidArgument("captured AICPU transport must use its capture stream");
  if (capturing) {
    if (call.pending && call.pending != stream)
      return Status::InvalidState("drain previous AICPU work outside capture on its stream");
  } else {
    auto drained = impl_->Drain("previous_request");
    if (!drained.ok()) return drained;
  }
  auto valid = BuildBatchGetKernelArgs(exec, &call.prepared_input);
  if (!valid.ok()) return valid;
  if (call.prepared_input.token_bytes != impl_->token_bytes)
    return InvalidArgument("UMDK BatchGet differs from configured token size");
  if (impl_->direct_addresses && (exec.request->access_table.opaque != 0U ||
      call.prepared_input.table_capacity < call.prepared_input.request_capacity))
    return InvalidArgument("invalid direct address request");
  const auto profile_bytes = impl_->ProfileBytes();
  if (exec.execution.profile || impl_->profiling) {
    if (capturing && (!impl_->profile_device || !impl_->profile_host))
      return Status::InvalidState("enable kernel profiling before capture");
    auto allocated = kvaf::detail::AllocateAicpuProfiles(&impl_->profile_device, &impl_->profile_host, profile_bytes);
    if (!allocated.ok()) return allocated;
  }
  if (exec.execution.profile) exec.execution.profile->workers.resize(impl_->session.config().workers);
  auto ready = impl_->session.Ensure(impl_->remote_workspace.base, impl_->workspace,
      GatherWorkspaceBytes(impl_->session.config().workers, impl_->window_capacity), capturing);
  if (!ready.ok()) return ready;
  ready = impl_->session.Ensure(impl_->remote_workspace.base, exec.request->output.data,
                                exec.request->output.bytes, capturing);
  if (!ready.ok()) return ready;
  if (!impl_->cpu_enabled) {
    if (capturing) return Status::InvalidState("CPU gather lanes are not prepared; warm up outside capture");
    ready = Warmup();
    if (!ready.ok()) return ready;
  }
  call.prepared_capturing = capturing;
  call.prepared = exec.request;
  call.prepared_stream = exec.execution.stream;
  call.prepared_profile = exec.execution.profile;
  return Status::OK();
}
Status BatchGetTransport::Execute(const BatchGetExecRequest& exec) {
  auto ready = Prepare(exec);
  return ready.ok() ? ExecutePrepared(exec) : ready;
}
Status BatchGetTransport::ExecutePrepared(const BatchGetExecRequest& exec) {
  return LaunchPrepared(exec, View(), impl_->invocation);
}
Status BatchGetTransport::LaunchPrepared(const BatchGetExecRequest& exec,
                                         const GatherLaunchView& view, ExecutionState* state) {
  const auto submit_started = GetHostTimingStart(exec.host_timing);
  auto* invocation = dynamic_cast<AicpuGetInvocation*>(state);
  auto valid_view = view.common.Validate(invocation, ExecutionDirection::Get);
  if (!valid_view.ok()) return valid_view;
  auto* profile = exec.execution.profile;
  if (profile && !exec.execution.synchronize)
    return InvalidArgument("BatchGet profiling requires synchronize=true");
  auto& call = *invocation;
  if (call.prepared != exec.request || call.prepared_stream != exec.execution.stream ||
      call.prepared_profile != profile || !call.prepared)
    return Status::InvalidState("Gather resources were not prepared for this request");
  call.prepared = nullptr;
  const auto begin = call.prepare_started;
  UmdkBatchGetArgs launch{};
  launch.request = call.prepared_input;
  launch.request.canonical_base = view.common.region().canonical_base;
  launch.request.logical_bytes = view.common.region().logical_bytes;
  if (view.direct_addresses) launch.request.indices = launch.request.offsets = 0U;
  const auto workers = view.options.workers;
  const auto profile_bytes = view.profile.bytes;
  const auto staging = view.remote_workspace.base;
  const auto descriptors = staging + GatherStagingBytes(view.options.token_bytes, workers, view.options.window_capacity);
  const auto controls = descriptors + workers * GatherLaneDescriptorBytes(workers, view.options.window_capacity);
  auto& args = launch.gather;
  args.execution_control = PointerValue(view.control);
  args.context = {view.context.session, view.context.owner_pid};
  args.core_status = PointerValue(view.completion.device);
  args.scratch = PointerValue(view.workspace);
  args.source_descriptor = args.scratch + kGatherDescriptorOffset;
  args.output = PointerValue(exec.request->output.data);
  args.output_extent = exec.request->output.bytes;
  args.remote_staging = staging;
  args.remote_descriptor = descriptors;
  args.remote_notify = controls;
  args.remote_ack = args.remote_notify + 8U;
  args.remote_command = args.remote_notify + 16U;
  args.worker_count = view.options.workers;
  args.pull_groups = view.pull_groups;
  args.window_capacity = view.options.window_capacity;
  args.read_wave_wrs = view.options.read_wave_wrs;
  args.profile = (profile || view.profiling) ? PointerValue(view.profile.device) : 0U;
  const auto stream = static_cast<aclrtStream>(exec.execution.stream);
  call.completion_checked = false;
  call.pending = stream;
  call.last_stream = stream;
  if (call.prepared_capturing) call.captured_stream = stream;
  auto stamp = profile ? BatchGetProfileNowNs() : 0U;
  if (profile) profile->prepare_ns = stamp - begin;
  if (LaunchBatchGet(&launch, stream))
    return call.failure = Internal("UMDK BatchGet launch failed; shutdown required");
  call.submitted = true;
  call.profile_submitted = args.profile != 0;
  call.profile_complete = false;
  GetHostTimingRecord(exec.host_timing, &GetProviderTiming::submit_ns, submit_started);
  const auto completion_started = GetHostTimingStart(exec.host_timing);
  if (profile) {
    const auto now = BatchGetProfileNowNs();
    profile->launch_ns = now - stamp;
    stamp = now;
  }
  if (!exec.execution.synchronize) return Status::OK();
  if (aclrtMemcpyAsync(view.completion.host, view.completion.bytes, view.completion.device,
                       view.completion.bytes, ACL_MEMCPY_DEVICE_TO_HOST,
                       stream) != ACL_SUCCESS)
    return Internal("BatchGet status enqueue failed");
  if (profile) {
    if (aclrtMemcpyAsync(view.profile.host, profile_bytes, view.profile.device,
                         profile_bytes, ACL_MEMCPY_DEVICE_TO_HOST, stream) != ACL_SUCCESS)
      return Internal("BatchGet profile enqueue failed");
    const auto now = BatchGetProfileNowNs();
    profile->status_enqueue_ns = now - stamp;
    stamp = now;
  }
  auto completed = DrainGather(view, call, "completion", true);
  if (profile) {
    const auto now = BatchGetProfileNowNs();
    profile->wait_ns = now - stamp;
    stamp = now;
  }
  if (!completed.ok()) return completed;
  if (profile) {
    profile->worker_count = workers;
    const auto* samples = static_cast<const BatchGetWorkerProfile*>(view.profile.host);
    std::copy_n(samples, workers, profile->workers.begin());
    const auto* reports = static_cast<const GatherReadStatus*>(view.completion.host);
    for (unsigned w = 0; w < workers; ++w) {
      profile->gather_ready_progress[w] = GatherReadyProgress(reports[w], profile->workers[w]);
      profile->gather_pull_progress[w] = GatherPullProgress(reports[w], profile->workers[w]);
      const auto& owner = *static_cast<const Impl*>(call.owner);
      profile->gather_links[w] = GatherProfileCorrelation(reports[w], profile->workers[w],
          owner.cpu_session, controls + w * sizeof(peer::GatherControl), w, owner.cpu_epoch, owner.cpu_region);
    }
    const auto end = BatchGetProfileNowNs();
    profile->finish_ns = end - stamp;
    profile->total_ns = end - begin;
  }
  GetHostTimingRecord(exec.host_timing, &GetProviderTiming::completion_ns, completion_started);
  return Status::OK();
}
}  // namespace kvaf::aicpu_urma
