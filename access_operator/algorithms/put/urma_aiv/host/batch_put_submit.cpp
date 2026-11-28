#include "batch_put_submit.h"

#include <chrono>
#include <cstdio>

namespace {
class PutTimingScope {
 public:
  explicit PutTimingScope(uint64_t* result) : result_(result) {
    if (result_) start_ = std::chrono::steady_clock::now();
  }
  ~PutTimingScope() { Finish(); }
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

int32_t KvafExecuteBatchPutSubmitSync(
    const KvafExecuteBatchPutLaunchArgs& arguments, aclrtStream stream,
    KvafBatchPutCoreStatus* core_status, uint32_t core_status_count,
    uint32_t* launch_attempted, uint64_t* submit_ns, uint64_t* completion_ns) {
  if (launch_attempted) *launch_attempted = 0U;
  PutTimingScope submit(submit_ns);
  const auto& request = arguments.request;
  const uint64_t status_bytes = static_cast<uint64_t>(core_status_count) * sizeof(*core_status);
  // One same-stream reset orders this report before the kernel. If it fails,
  // recovery must not interpret a previous invocation's report as this Put.
  const aclError seed_result = aclrtMemsetAsync(
      reinterpret_cast<void*>(request.core_status), status_bytes, 0, status_bytes, stream);
  if (seed_result != ACL_SUCCESS) {
    std::fprintf(stderr, "[KVAF_AIV] DIRECT_BATCH_PUT_RUNTIME_ERROR phase=seed_status acl=%d\n",
                 static_cast<int>(seed_result));
    return KVAF_BATCH_PUT_RUNTIME_ERROR;
  }
  const int32_t result = KvafExecuteBatchPutLaunchInternalTracked(
      &arguments, stream, launch_attempted);
  if (result != KVAF_BATCH_PUT_SUCCESS) {
    std::fprintf(stderr, "[KVAF_AIV] DIRECT_BATCH_PUT_RUNTIME_ERROR phase=launch result=%d\n", result);
    return KVAF_BATCH_PUT_RUNTIME_ERROR;
  }
  // Copy before waiting: the successful path pays one stream synchronization
  // for both kernel completion and the completion report.
  const aclError status_copy_result = aclrtMemcpyAsync(
      core_status, status_bytes, reinterpret_cast<void*>(request.core_status),
      status_bytes, ACL_MEMCPY_DEVICE_TO_HOST, stream);
  if (status_copy_result != ACL_SUCCESS) {
    std::fprintf(stderr, "[KVAF_AIV] DIRECT_BATCH_PUT_RUNTIME_ERROR phase=copy_status acl=%d\n",
                 static_cast<int>(status_copy_result));
    return KVAF_BATCH_PUT_RUNTIME_ERROR;
  }
  submit.Finish();
  PutTimingScope completion(completion_ns);
  const aclError synchronize_result = aclrtSynchronizeStream(stream);
  if (synchronize_result != ACL_SUCCESS) {
    std::fprintf(stderr, "[KVAF_AIV] DIRECT_BATCH_PUT_RUNTIME_ERROR phase=synchronize acl=%d\n",
                 static_cast<int>(synchronize_result));
    return KVAF_BATCH_PUT_RUNTIME_ERROR;
  }
  for (uint32_t core = 0U; core < core_status_count; ++core) {
    const uint64_t begin = static_cast<uint64_t>(request.row_count) * core / core_status_count;
    const uint64_t end = static_cast<uint64_t>(request.row_count) * (core + 1U) / core_status_count;
    if (core_status[core].magic != KVAF_AIV_BATCH_PUT_STATUS_MAGIC ||
        core_status[core].result != KVAF_BATCH_PUT_CORE_SUCCESS ||
        core_status[core].processed_request_count != end - begin ||
        core_status[core].failed_request_index != UINT64_MAX) {
      return KVAF_BATCH_PUT_KERNEL_ERROR;
    }
  }
  return KVAF_BATCH_PUT_SUCCESS;
}
