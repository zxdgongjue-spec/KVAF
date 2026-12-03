#pragma once
#include "access_operator.h"
#include <array>
namespace kvaf {
struct UmdkAccessOperatorConfig {
  std::string kernel_json;
  std::uint32_t workers{1U};
  std::shared_ptr<PeerLink> peer_link;
  std::uint32_t token_bytes{0U};
  std::string batch_get_mode{"gather_read"};
  std::array<std::uint8_t, 16> local_eid{};
  bool slot_sized_staging{false};
  bool enable_async_batch_put{true};
};
// Runtime adapter for the AICPU demos. gather_read and BatchPut share UMDK;
// cpu_push_scatter owns an independent Host-side direct HCCP target.
class UmdkAccessOperator final : public AccessOperator {
 public:
  explicit UmdkAccessOperator(UmdkAccessOperatorConfig config);
  ~UmdkAccessOperator() override;
  Status Initialize(const RemoteRegionDesc&) override;
  Status Shutdown() override;
  Status ExecuteBatchPut(const BatchPutExecRequest&) override;
  bool SupportsAsyncBatchPut() const override;
  Status SubmitBatchPut(const BatchPutExecRequest&, bool* in_flight) override;
  Status FinishBatchPut(BatchPutProfile*) override;
  Status ExecuteBatchGet(const BatchGetExecRequest&) override;
  bool CanEnqueueRangeGetWhileWriting(MutableBufferView output, void* stream) const override;
  Status ExecuteBatchGetRanges(const BatchGetRangesExecRequest&) override;
  Status WaitForAccessTable(AccessTableHandle) override;
  Status CheckBatchGetRangesStatus(void* stream) override;
  Status CheckBatchGetStatus(void* stream);
  Status SetBatchGetKernelProfiling(bool enabled);
  Status CopyBatchGetKernelProfiles(std::vector<BatchGetKernelProfile>* profiles) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace kvaf
