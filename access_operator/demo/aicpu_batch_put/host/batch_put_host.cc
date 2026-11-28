#include <cstring>
#include <vector>

#include "aicpu_batch_put/include/kvaf_aicpu_batch_put.h"
#include "meta_manager.h"
#include "aicpu_urma/session.h"
namespace kvaf::aicpu_urma {
Status BatchPutTransport::Shutdown() {
  auto drained = session_.Drain();
  if (!drained.ok()) return drained;
  if (transfers_) (void)aclrtFree(transfers_);
  if (pinned_transfers_) (void)aclrtFreeHost(pinned_transfers_);
  transfers_ = nullptr;
  pinned_transfers_ = nullptr;
  capacity_ = 0;
  host_transfers_ = std::vector<UmdkTransfer>{};
  return Status::OK();
}
Status BatchPutTransport::Execute(const RemoteRegionDesc& region, const BatchPutExecRequest& exec) {
  bool in_flight = false;
  auto submitted = Submit(region, exec, &in_flight);
  return submitted.ok() ? session_.FinishWrite() : submitted;
}

Status BatchPutTransport::Submit(const RemoteRegionDesc& region, const BatchPutExecRequest& exec,
                                 bool* in_flight) {
  if (!exec.request || !exec.put_desc || !exec.execution.stream)
    return Status::InvalidArgument(
        "UMDK BatchPut requires initialized operator, input, destination and stream");
  const auto& request = *exec.request;
  if (!request.input.valid() || request.input.device != DeviceKind::kNpu || request.keys.empty() ||
      request.keys.size() != request.input_offsets.size() ||
      request.keys.size() != request.lengths.size() ||
      request.keys.size() != exec.put_desc->entries.size())
    return Status::InvalidArgument("invalid BatchPut layout");
  const auto stream = static_cast<aclrtStream>(exec.execution.stream);
  aclmdlRICaptureStatus capture = ACL_MODEL_RI_CAPTURE_STATUS_NONE;
  aclmdlRI graph = nullptr;
  if (aclmdlRICaptureGetInfo(stream, &capture, &graph) != ACL_SUCCESS)
    return Status::Internal("cannot query BatchPut stream capture state");
  if (capture != ACL_MODEL_RI_CAPTURE_STATUS_NONE)
    return Status::NotImplemented("AICPU BatchPut requires eager execution");
  auto* profile = exec.execution.profile;
  auto start = profile ? BatchGetProfileNowNs() : 0;
  auto ready =
      session_.Ensure(region.base, const_cast<void*>(request.input.data), request.input.bytes,
                      "put_source");
  if (profile) profile->ensure_hbm_ns = BatchGetProfileNowNs() - start;
  if (!ready.ok()) return ready;
  start = profile ? BatchGetProfileNowNs() : 0;
  auto& transfers = host_transfers_;
  transfers.clear();
  transfers.reserve(request.keys.size());
  for (std::size_t index = 0; index < request.keys.size(); ++index) {
    const auto offset = request.input_offsets[index], length = request.lengths[index];
    const auto& destination = exec.put_desc->entries[index];
    if (!length || offset > request.input.bytes || length > request.input.bytes - offset ||
        !destination.address || destination.reserved_length != length)
      return Status::InvalidArgument("invalid BatchPut span");
    UmdkTransfer transfer{destination.address,
                          reinterpret_cast<std::uint64_t>(request.input.data) + offset, length};
    if (!transfers.empty() && transfers.back().local + transfers.back().bytes == transfer.local &&
        transfers.back().remote + transfers.back().bytes == transfer.remote)
      transfers.back().bytes += length;
    else
      transfers.push_back(transfer);
  }
  if (transfers.empty() || transfers.size() > kUmdkMaxTransfers)
    return Status::InvalidArgument("UMDK BatchPut exceeds the transfer list capacity");
  const auto bytes = transfers.size() * sizeof(UmdkTransfer);
  if (bytes > capacity_) {
    void* allocation = nullptr;
    if (aclrtMalloc(&allocation, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
      return Status::Internal("failed to allocate UMDK WRITE descriptors");
    void* pinned = nullptr;
    if (aclrtMallocHost(&pinned, bytes) != ACL_SUCCESS) {
      (void)aclrtFree(allocation);
      return Status::Internal("failed to allocate pinned UMDK WRITE descriptors");
    }
    if (transfers_ != nullptr) (void)aclrtFree(transfers_);
    if (pinned_transfers_ != nullptr) (void)aclrtFreeHost(pinned_transfers_);
    transfers_ = allocation;
    pinned_transfers_ = pinned;
    capacity_ = bytes;
  }
  std::memcpy(pinned_transfers_, transfers.data(), bytes);
  if (profile) profile->descriptor_prepare_ns = BatchGetProfileNowNs() - start;
  return session_.SubmitWrite(transfers_, pinned_transfers_, transfers.size(), stream,
                              LaunchBatchPut, in_flight, profile);
}

}  // namespace kvaf::aicpu_urma
