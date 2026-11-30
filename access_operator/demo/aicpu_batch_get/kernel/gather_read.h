#pragma once
#include "aicpu_batch_get/include/batch_get_abi.h"
namespace kvaf::aicpu_urma {
std::uint32_t ExecuteGatherRead(UmdkBatchGetArgs*);
std::uint32_t ExecuteGatherReadRanges(UmdkBatchGetRangesArgs*);
std::uint32_t ExecuteDirectReadRanges(UmdkBatchGetRangesArgs*);
}  // namespace kvaf::aicpu_urma
