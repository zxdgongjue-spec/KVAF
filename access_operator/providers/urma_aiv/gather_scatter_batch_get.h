#pragma once
#include <memory>
#include "access_operator.h"

namespace kvaf {
// Get-only adapter for URMA AIV Gather and Scatter.
class GatherScatterBatchGet : public AccessOperator {
 public:
  Status ExecuteBatchPut(const BatchPutExecRequest&) final {
    return Status::NotImplemented("AIV Gather/Scatter provider is Get-only");
  }
};
std::unique_ptr<GatherScatterBatchGet> CreateGatherScatterBatchGet(GetAlgorithm algorithm, AccessOperatorConfig config);
}  // namespace kvaf
