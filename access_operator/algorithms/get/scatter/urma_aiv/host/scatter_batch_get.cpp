#include "scatter_batch_get.h"
#include "sequential_batch_get_common.h"
#include "get_host_timing.h"

#include <cstddef>

namespace kvaf {
using namespace sequential_detail;
namespace {
Status PrepareScatterBatchGetArguments(const BatchGetExecRequest& exec, const ScatterLaunchView& view,
                                       KvafScatterBatchGetArgs& args) {
  const auto status = exec.execution.trusted_npu_request
      ? sequential_detail::FillInput(*exec.request, view.cores, view.token_bytes, &args.request)
      : sequential_detail::Input(exec, {view.cores, view.token_bytes}, &args.request);
  if (!status.ok()) return status;
  if (exec.execution.trusted_npu_request) args.reserved |= kScatterTrustedInputs;
  if (view.jettys_per_core) args.request.jettys_per_core = view.jettys_per_core;
  args.request.core_status = Ptr(view.status_device);
  args.request.channel_entity = view.mailbox_address;
  args.request.queue_state = view.mailbox_address + offsetof(KvafScatterMailboxContext, queue);
  return Status::OK();
}

Status CheckExecutionState(const ScatterLaunchView& view) {
  if (!view.initialized) return Status::NotInitialized("sequential BatchGet is not initialized");
  if (view.progress.health.failed) return Status::InvalidState("sequential BatchGet failed; shutdown/reinitialize required");
  return Status::OK();
}

Status ReadStatus(const ScatterLaunchView& view, const void* device, aclrtStream stream, GetProviderTiming* timing) {
  const auto copy = GetHostTimingStart(timing);
  const aclError copied = aclrtMemcpyAsync(view.status_host, view.StatusBytes(), device,
                                          view.StatusBytes(), ACL_MEMCPY_DEVICE_TO_HOST, stream);
  GetHostTimingRecord(timing, &GetProviderTiming::status_copy_ns, copy);
  if (copied != ACL_SUCCESS) {
    view.progress.health.failed = true; return view.AclFailure("copy_status", copied);
  }
  const auto sync = GetHostTimingStart(timing);
  const aclError synchronized = aclrtSynchronizeStream(stream);
  GetHostTimingRecord(timing, &GetProviderTiming::stream_sync_ns, sync);
  if (synchronized != ACL_SUCCESS) {
    view.progress.health.failed = true; return view.AclFailure("synchronize", synchronized);
  }
  return Status::OK();
}

Status ValidateStatus(const ScatterLaunchView& view, uint64_t expected, GetProviderTiming* timing = nullptr) {
  BatchGetProfileScope validation(timing ? &timing->status_validate_ns : nullptr);
  const auto* statuses = static_cast<const KvafSequentialStatus*>(view.status_host);
  for (uint32_t i = 0; i < view.cores; ++i) {
    const auto& lane = statuses[i];
    if (lane.magic != KVAF_SEQ_STATUS_MAGIC || lane.sequence != expected ||
        lane.result != KVAF_SEQ_OK || lane.phase != KVAF_SEQ_COMPLETE) {
      view.progress.health.failed = true;
      return Status::Internal("AIV sequential BatchGet worker=" + std::to_string(i) +
          " sequence=" + std::to_string(expected) + " observed_sequence=" +
          std::to_string(lane.sequence) + " phase=" + std::to_string(lane.phase) +
          " result=" + std::to_string(lane.result));
    }
  }
  return Status::OK();
}

Status ReadGraphStatus(const ScatterLaunchView& view, ScatterInvocation& node, bool require_replay) {
  auto status = ReadStatus(view, node.graph.device, node.graph.stream, nullptr);
  if (!status.ok()) return status;
  if (!GraphNodeHasRun(view.status_host, view.cores))
    return require_replay ? Status::InvalidState("Scatter graph node has not been replayed") : Status::OK();
  const auto observed = static_cast<const KvafSequentialStatus*>(view.status_host)[0].sequence;
  if (!observed || observed < node.checked_sequence || observed > UINT32_MAX) {
    view.progress.health.failed = true;
    return Error("invalid Scatter graph sequence");
  }
  status = ValidateStatus(view, observed);
  if (status.ok()) node.checked_sequence = observed;
  return status;
}
}  // namespace

Status ScatterLaunchView::AclFailure(const char* phase, aclError code) const {
  return Status::DeviceError("AIV sequential BatchGet: mode=cpu_push_scatter sequence=" +
      std::to_string(progress.sequence) + " phase=" + phase + " acl=" + std::to_string(code) +
      "; resources retained");
}

Status ScatterHostOperator::Drain(const ScatterLaunchView& view, const ScatterInvocation& active,
    ScatterInvocation& eager, GetProviderTiming* timing) {
  if (view.progress.health.failed) return Status::InvalidState("sequential BatchGet failed; shutdown/reinitialize required");
  if (!eager.pending) return Status::OK();
  const auto valid = view.common.Validate(&active, ExecutionDirection::Get);
  if (!valid.ok()) return valid;
  BatchGetProfileScope completion(timing ? &timing->completion_ns : nullptr);
  auto status = ReadStatus(view, view.status_device, eager.pending, timing);
  if (!status.ok()) return status;
  eager.pending = nullptr;
  return ValidateStatus(view, view.progress.sequence, timing);
}

Status ScatterHostOperator::PrepareGraph(const GetGraphOptions& options,
    const ScatterLaunchView& view, ScatterInvocation& node, const ScatterInvocation& eager) {
  const auto status = CheckExecutionState(view);
  if (!status.ok()) return status;
  const auto valid = view.common.Validate(&node, ExecutionDirection::Get);
  if (!valid.ok()) return valid;
  const auto stream = static_cast<aclrtStream>(options.stream);
  if (!node.graph_node || !stream || eager.pending)
    return Status::InvalidState("prepare Scatter graph leases on an idle stream before capture");
  auto capture = RequireOutsideGetCapture(stream);
  const auto bytes = view.StatusBytes() +
      (ScatterProfileEnabled(view.args.reserved) ? view.ProfileBytes() : 0);
  return capture.ok() ? view.progress.graphs.Prepare(stream, bytes, node.graph) : capture;
}
Status ScatterHostOperator::CheckGraph(void* stream, const ScatterLaunchView& view, ScatterInvocation& node) {
  const auto status = CheckExecutionState(view);
  if (!status.ok()) return status;
  if (!node.graph_node || !node.graph.captured || node.graph.stream != stream)
    return Status::InvalidState("check Scatter replay using a captured graph lease and its stream");
  const auto valid = view.common.Validate(&node, ExecutionDirection::Get);
  if (!valid.ok()) return valid;
  auto checked = RequireOutsideGetCapture(node.graph.stream);
  if (checked.ok()) checked = ReadGraphStatus(view, node, true);
  if (checked.ok()) view.progress.last_checked_graph = &node;
  return checked;
}
Status ScatterHostOperator::FinishGraph(void* stream, bool discard,
    const ScatterLaunchView& view, ScatterInvocation& node) {
  if (!node.graph_node || !node.graph.device || node.graph.stream != stream)
    return Status::InvalidState("finish Scatter using its prepared graph lease and stream");
  const auto valid = view.common.Validate(&node, ExecutionDirection::Get);
  if (!valid.ok()) return valid;
  if (view.progress.health.failed && !discard)
    return Status::InvalidState("destroy and discard the failed Scatter graph");
  auto status = RequireOutsideGetCapture(node.graph.stream);
  if (!status.ok()) return status;
  if (node.graph.captured && !view.progress.health.failed) {
    status = ReadGraphStatus(view, node, false);
    if (!status.ok() && !discard) return status;
  }
  if (view.progress.health.failed) {
    const auto result = aclrtSynchronizeStream(node.graph.stream);
    if (result != ACL_SUCCESS) return view.AclFailure("external_graph_synchronize", result);
  }
  status = view.progress.graphs.Release(node.graph, view.progress.health.failed);
  if (!status.ok()) return status;
  node.checked_sequence = 0;
  if (view.progress.last_checked_graph == &node) view.progress.last_checked_graph = nullptr;
  return Status::OK();
}

Status ScatterHostOperator::Execute(const BatchGetExecRequest& exec, const ScatterLaunchView& view,
    ScatterInvocation& active, ScatterInvocation& invocation) {
  auto* timing = exec.host_timing;
  auto state = CheckExecutionState(view);
  if (!state.ok()) return state;
  const auto valid = view.common.Validate(&active, ExecutionDirection::Get);
  if (!valid.ok()) return valid;
  auto& node = active;
  const bool attach_graph = exec.execution.graph_lease != 0;
  if (!exec.request || !exec.execution.stream)
    return Status::InvalidArgument("BatchGet needs a request and stream");
  const auto prepare = GetHostTimingStart(timing);
  const auto stream = static_cast<aclrtStream>(exec.execution.stream);
  if (view.progress.graphs.stream && view.progress.graphs.stream != stream)
    return Status::InvalidState("Scatter eager and graphs must share one stream while leases are live");
  if (attach_graph || !exec.execution.trusted_npu_request) {
    bool capturing = false;
    const auto status = QueryGetCapture(stream, &capturing);
    if (!status.ok()) return status;
    if (attach_graph) {
      if (!capturing || !node.graph_node || !node.graph.device || node.graph.captured ||
          node.graph.stream != stream || invocation.pending || exec.execution.synchronize)
        return Status::InvalidState("capture Scatter with an unused graph lease");
    } else if (capturing) {
      return Status::InvalidState("use a Get graph lease for Scatter capture");
    }
  }
  auto result = Drain(view, active, invocation, timing);
  if (!result.ok()) return result;
  auto args = view.args;
  result = PrepareScatterBatchGetArguments(exec, view, args);
  if (!result.ok()) return result;
  GetHostTimingRecord(timing, &GetProviderTiming::prepare_ns, prepare);
  if (attach_graph) {
    args.sequence = 0;
    args.reserved |= kScatterDeviceSequence;
    args.request.core_status = Ptr(node.graph.device);
    node.graph.captured = true;
    if (KvafScatterBatchGetLaunch(&args, stream)) {
      view.progress.health.failed = true;
      return Status::CompletionUnknown("Scatter graph launch failed; destroy and discard the graph");
    }
    return Status::OK();
  }
  if (view.progress.sequence == UINT32_MAX) return Status::InvalidState("BatchGet sequence exhausted; rebuild Runtime");
  args.sequence = ++view.progress.sequence;
  view.progress.last_checked_graph = nullptr;
  view.progress.profile_ready = false;
  invocation.pending = stream;
  // Every launched core overwrites its complete status. Drain checks this
  // request's monotonically increasing sequence, so an old status cannot pass.
  // Avoid submitting a separate device memset task before every kernel.
  const auto launch = GetHostTimingStart(timing);
  const auto launch_result = KvafScatterBatchGetLaunch(&args, invocation.pending);
  if (timing) {
    const auto elapsed = GetHostTimingStart(timing) - launch;
    timing->submit_ns += elapsed;
    timing->aiv_kernel_launch_ns += elapsed;
  }
  if (launch_result) {
    view.progress.health.failed = true; return Error("enqueue failed; resources retained");
  }
  view.progress.profile_ready = ScatterProfileEnabled(args.reserved);
  return exec.execution.synchronize ? Drain(view, active, invocation, timing) : Status::OK();
}

Status ScatterHostOperator::CopyProfiles(std::vector<ScatterBatchGetCoreProfile>* profiles,
    const ScatterLaunchView& view, const ScatterInvocation& active, ScatterInvocation& eager) {
  if (!profiles) return Status::InvalidArgument("scatter profile output is null");
  const auto* graph = active.graph_node ? &active : view.progress.last_checked_graph;
  if (!view.initialized || view.progress.health.failed || !ScatterProfileEnabled(view.args.reserved) ||
      (graph ? !graph->checked_sequence : !view.progress.profile_ready))
    return Status::InvalidState("enable scatter profiling and complete a BatchGet first");
  const auto valid = view.common.Validate(&active, ExecutionDirection::Get);
  if (!valid.ok()) return valid;
  if (!graph) {
    auto result = Drain(view, active, eager);
    if (!result.ok()) return result;
  }
  const auto sequence = graph ? graph->checked_sequence : view.progress.sequence;
  profiles->resize(view.cores);
  const auto* source = static_cast<const char*>(graph ? graph->graph.device : view.status_device) + view.StatusBytes();
  const auto copied = aclrtMemcpy(profiles->data(), view.ProfileBytes(), source,
                                 view.ProfileBytes(), ACL_MEMCPY_DEVICE_TO_HOST);
  if (copied != ACL_SUCCESS) { view.progress.health.failed = true; return view.AclFailure("copy_profile", copied); }
  uint64_t requests = 0;
  const auto& first = profiles->front();
  for (uint32_t core = 0; core < profiles->size(); ++core) {
    const auto& p = (*profiles)[core];
    if (p.magic != kScatterProfileMagic || p.sequence != sequence ||
        !p.window_count || p.window_count != first.window_count || p.wire_sequence != first.wire_sequence ||
        !p.start_cycle || p.inputs_ready_cycle < p.start_cycle ||
        p.done_cycle < p.inputs_ready_cycle || p.finish_cycle < p.done_cycle ||
        p.pipeline != ScatterOptionEnabled(view.args.reserved, kScatterPipeline) ||
        (p.requests && (!p.scatter_cycles || !p.scatter_chunks ||
            p.scatter_start_cycle < p.inputs_ready_cycle ||
            p.scatter_finish_cycle > p.finish_cycle || p.scatter_finish_cycle <= p.scatter_start_cycle ||
            p.scatter_cycles > p.scatter_finish_cycle - p.scatter_start_cycle)) ||
        p.bytes != p.requests * view.token_bytes ||
        (!core && p.notify_cycle && (p.notify_cycle < p.inputs_ready_cycle || p.notify_cycle > p.done_cycle)))
      return Error("invalid scatter profile; rebuild Host and AIV kernel together");
    requests += p.requests;
  }
  if (requests && (!first.wire_sequence || first.cpu_magic != cpu_push::ProfileToken(first.wire_sequence)))
    return Error("CPU push profile report missing; rebuild and restart the CPU service");
  return Status::OK();
}
}  // namespace kvaf
