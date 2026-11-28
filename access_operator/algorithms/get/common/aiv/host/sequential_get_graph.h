#pragma once

#include <cstddef>
#include <acl/acl.h>

#include "sequential_batch_get_common.h"

namespace kvaf::sequential_detail {

// The Dispatcher owns one invocation per lease. Only the transport and the
// capture stream are shared. Each captured node writes its own device status.
struct GraphNodeStatus {
  aclrtStream stream{};
  void* device{};
  bool captured{}, recovery_fenced{};
};

struct GraphResidency {
  aclrtStream stream{};
  std::size_t leases{};
  void* spare_status{};  // Retain if freeing an unsuccessful preparation fails.

  Status Prepare(aclrtStream requested, uint64_t bytes, GraphNodeStatus& node) {
    if (!requested || node.device || (stream && stream != requested))
      return Status::InvalidState("prepare AIV Get graph leases on one stream");
    auto retired = ReleaseSpareStatus();
    if (!retired.ok()) return retired;
    if (aclrtMalloc(&spare_status, bytes, ACL_MEM_MALLOC_NORMAL_ONLY) != ACL_SUCCESS)
      return Error("allocate graph node status");
    if (aclrtMemset(spare_status, bytes, 0, bytes) != ACL_SUCCESS) {
      (void)ReleaseSpareStatus();
      return Error("initialize graph node status");
    }
    node.stream = stream = requested;
    node.device = spare_status;
    spare_status = nullptr;
    ++leases;
    return Status::OK();
  }

  Status Release(GraphNodeStatus& node, bool failed) {
    if (aclrtFree(node.device) != ACL_SUCCESS) return Error("free graph node status");
    node = {};
    node.recovery_fenced = failed;
    if (--leases == 0) stream = nullptr;
    return Status::OK();
  }

  Status ReleaseSpareStatus() {
    if (spare_status && aclrtFree(spare_status) != ACL_SUCCESS) return Error("free unused graph node status");
    spare_status = nullptr;
    return Status::OK();
  }
};

inline Status QueryGetCapture(aclrtStream stream, bool* capturing) {
  aclmdlRICaptureStatus capture = ACL_MODEL_RI_CAPTURE_STATUS_NONE;
  aclmdlRI graph = nullptr;
  if (aclmdlRICaptureGetInfo(stream, &capture, &graph) != ACL_SUCCESS)
    return Error("query stream capture state");
  *capturing = capture != ACL_MODEL_RI_CAPTURE_STATUS_NONE;
  return Status::OK();
}

inline Status RequireOutsideGetCapture(aclrtStream stream) {
  bool capturing = false;
  auto status = QueryGetCapture(stream, &capturing);
  if (!status.ok()) return status;
  if (capturing)
    return Status::InvalidState("AIV Get graph operation requires a stream outside capture");
  return Status::OK();
}

inline bool GraphNodeHasRun(const void* status_host, uint32_t cores) {
  const auto* lanes = static_cast<const KvafSequentialStatus*>(status_host);
  for (uint32_t i = 0; i < cores; ++i)
    if (lanes[i].magic || lanes[i].sequence) return true;
  return false;
}
}  // namespace kvaf::sequential_detail
