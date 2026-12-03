#include "aicpu_urma/session.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "aicpu_urma/kernel_loader.h"
#include "batch_get_profile.h"

namespace kvaf::aicpu_urma {

Status UmdkSession::CompletePending(UmdkControlStatus& status) {
  if (aclrtSynchronizeStream(pending_) != ACL_SUCCESS)
    return Status::Internal("UMDK stream completion failed; resources retained");
  if (aclrtMemcpy(&status, sizeof(status), reinterpret_cast<void*>(args_.status), sizeof(status),
                  ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS || status.magic != kUmdkControlMagic)
    return Status::Internal("UMDK completion status unavailable; resources retained");
  // A recovered prepare/destroy must update ownership before teardown continues.
  if (args_.op == UmdkControlOp::kPrepare) {
    args_.session = status.session;
    args_.owner_pid = status.owner_pid;
  } else if (args_.op == UmdkControlOp::kDestroy && status.result == 0) {
    args_.session = 0;
  }
  pending_ = nullptr;
  return Status::OK();
}

Status UmdkSession::Drain() {
  if (!pending_) return Status::OK();
  UmdkControlStatus status{};
  return CompletePending(status);
}

Status UmdkSession::Run(UmdkControlOp op, UmdkControlStatus& status) {
  if (failed_ && op != UmdkControlOp::kDestroy)
    return Status::InvalidState("UMDK session failed; shut down before reuse");
  args_.op = op;
  auto* device_status = reinterpret_cast<void*>(args_.status);
  if (aclrtMemset(device_status, sizeof(status), 0, sizeof(status)) != ACL_SUCCESS)
    return Status::Internal("failed to clear UMDK setup status");
  const auto launch = LaunchUmdkKernel("KvafAicpuUmdkControl", &args_, sizeof(args_), stream_);
  if (launch != 0) {
    failed_ = true;
    return Status::Internal("UMDK kernel launch failed");
  }
  pending_ = stream_;
  auto completed = CompletePending(status);
  if (!completed.ok()) {
    failed_ = true;
    return completed;
  }
  return CheckCompletion(status);
}

Status UmdkSession::CheckCompletion(const UmdkControlStatus& status) {
  if (status.result != 0) {
    failed_ = true;
    std::fprintf(stderr,
                 "==============[KVAF_AICPU_URMA]=========== UMDK_SETUP_ERROR op=%u workers=%u "
                 "result=%d errno=%d stage=%s detail=%s\n",
                 static_cast<unsigned>(args_.op), args_.worker_count, status.result,
                 status.error_number, status.stage, status.detail);
    return Status::Internal("UMDK setup/cleanup failed");
  }
  return Status::OK();
}

Status UmdkSession::RunHbmRegistration(UmdkControlOp op, UmdkControlStatus& status,
                                       const char* buffer_role) {
  const char* timing = std::getenv("KVAF_URMA_MR_TIMING");
  if (timing == nullptr || std::strcmp(timing, "1") != 0) return Run(op, status);

  args_.timing_request = kUmdkHbmTimingMagic;
  const auto start = std::chrono::steady_clock::now();
  auto result = Run(op, status);
  const auto control_us = std::chrono::duration<double, std::micro>(
      std::chrono::steady_clock::now() - start).count();
  args_.timing_request = 0;
  const bool device_timed = status.timing_magic == kUmdkHbmTimingMagic;
  std::fprintf(stderr,
      "==============[KVAF_URMA_MR]=========== backend=aicpu phase=%s role=%s session=%llu bytes=%llu "
      "failed=%d control_us=%.1f device_timed=%d token_alloc_us=%.1f register_seg_us=%.1f\n",
      op == UmdkControlOp::kPrepare ? "prepare" : "register", buffer_role,
      static_cast<unsigned long long>(args_.session),
      static_cast<unsigned long long>(args_.buffer_bytes), !result.ok(), control_us, device_timed,
      device_timed ? status.timing_ns[0] / 1000.0 : 0.0,
      device_timed ? status.timing_ns[1] / 1000.0 : 0.0);
  return result;
}

Status UmdkSession::Shutdown() {
  connected_ = false;  // A partial teardown must never be reused as a live session.
  if (pending_ && args_.op == UmdkControlOp::kWrite) {
    // The write may have failed before producing a valid status. Closing the
    // device queues below is what makes it safe to release its buffers.
    if (aclrtSynchronizeStream(pending_) != ACL_SUCCESS)
      return Status::Internal("UMDK WRITE stream completion failed; resources retained");
    pending_ = nullptr;
  } else {
    auto drained = Drain();
    if (!drained.ok()) return drained;
  }
  if (args_.session != 0) {
    UmdkControlStatus status{};
    auto result = Run(UmdkControlOp::kDestroy, status);
    if (!result.ok()) return result;
  }
  if (write_done_) {
    if (aclrtDestroyEvent(write_done_) != ACL_SUCCESS)
      return Status::Internal("failed to destroy UMDK WRITE event");
    write_done_ = nullptr;
  }
  if (write_status_) {
    if (aclrtFreeHost(write_status_) != ACL_SUCCESS)
      return Status::Internal("failed to free UMDK WRITE host status");
    write_status_ = nullptr;
  }
  if (args_.status != 0) (void)aclrtFree(reinterpret_cast<void*>(args_.status));
  if (stream_ != nullptr) (void)aclrtDestroyStream(stream_);
  args_ = {};
  stream_ = nullptr;
  failed_ = false;
  registered_buffers_.clear();
  return Status::OK();
}

Status UmdkSession::Load() {
  if (!config_.peer_link || config_.kernel_json.empty() || !config_.workers ||
      config_.workers > 8U ||
      std::all_of(config_.local_eid.begin(), config_.local_eid.end(), [](auto b) { return b == 0; }) ||
      !LoadUmdkKernel(config_.kernel_json.c_str()))
    return Status::InvalidArgument("UMDK requires PeerLink, kernel JSON, Host-selected EID and 1..8 workers");
  return Status::OK();
}

bool UmdkSession::HasRegisteredBuffer(void* buffer, std::size_t bytes) const {
  const auto address = reinterpret_cast<std::uint64_t>(buffer);
  for (const auto& registered : registered_buffers_) {
    if (address >= registered.first && address - registered.first <= registered.second &&
        bytes <= registered.second - (address - registered.first))
      return true;
  }
  return false;
}

bool UmdkSession::CanReadWhileWriting(std::uint64_t region_base, void* output,
                                    std::size_t output_bytes, aclrtStream stream) const {
  return !failed_ && connected_ && stream && pending_ == stream &&
         args_.op == UmdkControlOp::kWrite && args_.remote_address == region_base &&
         HasRegisteredBuffer(output, output_bytes);
}

Status UmdkSession::Ensure(std::uint64_t region_base, void* output, std::size_t output_bytes,
                           const char* buffer_role, bool prepared_only, aclrtStream read_stream) {
  // An ordered read of a registered buffer needs no session control work.
  if (CanReadWhileWriting(region_base, output, output_bytes, read_stream)) return Status::OK();
  if (failed_ || pending_)
    return Status::InvalidState("UMDK session failed; shut down before reuse");
  auto& link = *config_.peer_link;
  const auto workers = config_.workers;
  if (connected_ && args_.remote_address == region_base && args_.worker_count == workers) {
    if (HasRegisteredBuffer(output, output_bytes)) return Status::OK();
    if (prepared_only)
      return Status::InvalidState("AICPU BatchGet output is not registered; warm up outside capture");
    args_.local_buffer = reinterpret_cast<std::uint64_t>(output);
    args_.buffer_bytes = output_bytes;
    UmdkControlStatus registered{};
    auto result = RunHbmRegistration(UmdkControlOp::kRegisterBuffer, registered, buffer_role);
    if (result.ok()) registered_buffers_.push_back({args_.local_buffer, output_bytes});
    return result;
  }
  if (prepared_only)
    return Status::InvalidState("AICPU BatchGet session is not prepared; warm up outside capture");
  auto result = Shutdown();
  if (!result.ok()) return result;
  peer::PeerRegion region;
  result = link.LookupRegion(region_base, &region);
  if (!result.ok()) return result;
  if (aclrtCreateStream(&stream_) != ACL_SUCCESS)
    return Status::Internal("failed to create UMDK setup stream");
  void* status_buffer = nullptr;
  if (aclrtMalloc(&status_buffer, sizeof(UmdkControlStatus), ACL_MEM_MALLOC_HUGE_FIRST) !=
      ACL_SUCCESS) {
    (void)Shutdown();
    return Status::Internal("failed to allocate UMDK status");
  }
  args_.status = reinterpret_cast<std::uint64_t>(status_buffer);
  args_.local_buffer = reinterpret_cast<std::uint64_t>(output);
  args_.buffer_bytes = output_bytes;
  args_.worker_count = workers;
  args_.token = region.token_value;
  args_.remote_address = region.base;
  std::copy(region.eid.begin(), region.eid.end(), args_.route_eid);
  std::copy(config_.local_eid.begin(), config_.local_eid.end(), args_.local_eid);
  UmdkControlStatus prepared{};
  result = RunHbmRegistration(UmdkControlOp::kPrepare, prepared, buffer_role);
  if (!result.ok()) return result;
  if (!std::equal(config_.local_eid.begin(), config_.local_eid.end(), prepared.eid))
    return Status::Internal("AICPU context EID differs from the Host-selected EID");
  if (prepared.key_bytes != 28 || region.segment_key_bytes > sizeof(args_.segment))
    return Status::Internal("invalid UMDK peer descriptor");
  args_.segment_bytes = region.segment_key_bytes;
  std::copy_n(region.segment_key.begin(), args_.segment_bytes, args_.segment);
  for (std::uint32_t queue = 0; queue < workers * 2U; ++queue) {
    const bool control = queue < workers;
    const auto index = control ? kUmdkControlQueueIndex + queue : queue - workers;
    args_.worker_index = index;
    auto descriptor = prepared;
    if (index != 0) {
      result = Run(UmdkControlOp::kQueryWorker, descriptor);
      if (!result.ok()) return result;
    }
    std::array<std::uint8_t, peer::kQpKeyBytes> local_key{}, peer_key{};
    std::copy_n(descriptor.key, descriptor.key_bytes, local_key.begin());
    result = link.CreateChannel(region.base, local_key.data(), descriptor.key_bytes, descriptor.eid,
                                region.token_value, descriptor.tp, 1, &peer_key, &args_.key_bytes,
                                &args_.peer_tp, &args_.peer_psn, true);
    if (!result.ok()) return result;
    if (args_.key_bytes > sizeof(args_.peer_key))
      return Status::Internal("invalid UMDK Jetty key size");
    std::copy_n(peer_key.begin(), args_.key_bytes, args_.peer_key);
    UmdkControlStatus connected{};
    result = Run(UmdkControlOp::kConnect, connected);
    if (!result.ok()) return result;
  }
  args_.worker_index = 0;
  connected_ = true;
  registered_buffers_.push_back({reinterpret_cast<std::uint64_t>(output), output_bytes});
  return Status::OK();
}

Status UmdkSession::SubmitWrite(void* descriptors, const void* pinned_descriptors,
                               std::uint32_t count, aclrtStream stream, Launch launch,
                               bool* in_flight, BatchPutProfile* profile) {
  if (failed_ || pending_)
    return Status::InvalidState("UMDK session failed; shut down before reuse");
  if (!connected_ || !stream || !descriptors || !pinned_descriptors ||
      !count || count > kUmdkMaxTransfers)
    return Status::InvalidArgument("UMDK WRITE requires a connected session and descriptors");
  if (!write_done_ && aclrtCreateEvent(&write_done_) != ACL_SUCCESS)
    return Status::Internal("failed to create UMDK WRITE event");
  if (!write_status_ && aclrtMallocHost(&write_status_, sizeof(UmdkControlStatus)) != ACL_SUCCESS)
    return Status::Internal("failed to allocate UMDK WRITE host status");
  args_.transfer_spans = reinterpret_cast<std::uint64_t>(descriptors);
  args_.transfer_count = count;
  args_.op = UmdkControlOp::kWrite;
  args_.timing_request = profile ? kUmdkPutTimingMagic : 0;
  pending_ = stream;
  *in_flight = true;
  const auto descriptor_bytes = count * sizeof(UmdkTransfer);
  {
    BatchGetProfileScope timing(profile ? &profile->descriptor_upload_ns : nullptr);
    if (aclrtMemcpyAsync(descriptors, descriptor_bytes, pinned_descriptors, descriptor_bytes,
                         ACL_MEMCPY_HOST_TO_DEVICE, stream) != ACL_SUCCESS) {
      failed_ = true;
      return Status::Internal("UMDK WRITE descriptor enqueue failed; shutdown required");
    }
  }
  BatchGetProfileScope timing(profile ? &profile->enqueue_ns : nullptr);
  auto* status = reinterpret_cast<void*>(args_.status);
  if (aclrtMemsetAsync(status, sizeof(UmdkControlStatus), 0, sizeof(UmdkControlStatus),
                       stream) != ACL_SUCCESS || launch(&args_, stream) != 0 ||
      aclrtMemcpyAsync(write_status_, sizeof(UmdkControlStatus), status, sizeof(UmdkControlStatus),
                       ACL_MEMCPY_DEVICE_TO_HOST, stream) != ACL_SUCCESS ||
      aclrtRecordEvent(write_done_, stream) != ACL_SUCCESS) {
    failed_ = true;
    return Status::Internal("UMDK WRITE enqueue failed; shutdown required");
  }
  return Status::OK();
}

Status UmdkSession::FinishWrite(BatchPutProfile* profile) {
  if (failed_ || !pending_ || args_.op != UmdkControlOp::kWrite)
    return Status::InvalidState("UMDK WRITE cannot complete; check submission or shut down");
  const auto start = profile ? BatchGetProfileNowNs() : 0;
  if (aclrtSynchronizeEvent(write_done_) != ACL_SUCCESS) {
    failed_ = true;
    return Status::Internal("UMDK WRITE event completion failed; resources retained");
  }
  if (profile) profile->wait_ns = BatchGetProfileNowNs() - start;
  BatchGetProfileScope timing(profile ? &profile->status_read_ns : nullptr);
  UmdkControlStatus status{};
  std::memcpy(&status, write_status_, sizeof(status));
  if (status.magic != kUmdkControlMagic) {
    failed_ = true;
    return Status::Internal("UMDK WRITE completion status unavailable; resources retained");
  }
  pending_ = nullptr;
  args_.timing_request = 0;
  if (profile && status.timing_magic == kUmdkPutTimingMagic) {
    profile->device_timed = true;
    profile->device_write_ns = status.timing_ns[0];
  }
  return CheckCompletion(status);
}
}  // namespace kvaf::aicpu_urma
