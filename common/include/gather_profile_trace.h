#pragma once

#include "batch_get_profile.h"

namespace kvaf {

inline constexpr std::uint64_t kGatherProfileStride = 16U;
inline constexpr std::size_t kGatherProfileCapacity = 512U;

inline bool GatherProfileSelected(std::uint64_t sequence) {
  return sequence && sequence % kGatherProfileStride == 0U;
}

inline std::uint64_t GatherProfilePriority(std::uint64_t sequence) {
  // SplitMix64 supplies a deterministic priority independent of request order.
  auto value = sequence + 0x9e3779b97f4a7c15ULL;
  value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31U);
}

inline std::size_t GatherProfileSlot(std::uint64_t sequence) {
  return GatherProfilePriority(sequence) % kGatherProfileCapacity;
}

inline bool GatherProfileShouldStore(std::uint64_t sequence, std::uint64_t previous) {
  return !previous || GatherProfilePriority(sequence) < GatherProfilePriority(previous);
}

struct alignas(64) GatherProfileTraceEntry {
  std::uint64_t sequence{}, launch_sequence{}, window_base{};
  BatchGetWorkerProfile profile{};
};
static_assert(sizeof(GatherProfileTraceEntry) == 256U);

inline BatchGetWorkerProfile GatherProfileDelta(const BatchGetWorkerProfile& before,
                                                const BatchGetWorkerProfile& after,
                                                std::uint64_t begin, std::uint64_t end) {
  BatchGetWorkerProfile result{};
  result.enter_ns = begin;
  result.exit_ns = end;
#define GATHER_DELTA(field) result.field = after.field - before.field
  GATHER_DELTA(request_ns); GATHER_DELTA(input_cache_ns); GATHER_DELTA(descriptor_cache_ns);
  GATHER_DELTA(source_write_ns); GATHER_DELTA(notify_ns); GATHER_DELTA(read_ns); GATHER_DELTA(ack_ns);
  GATHER_DELTA(read_setup_ns); GATHER_DELTA(wr_build_ns); GATHER_DELTA(ready_wait_ns);
  GATHER_DELTA(post_ns); GATHER_DELTA(cq_wait_ns);
  GATHER_DELTA(bytes); GATHER_DELTA(spans); GATHER_DELTA(read_wqes);
  GATHER_DELTA(post_calls); GATHER_DELTA(ready_queries);
#undef GATHER_DELTA
  return result;
}

}  // namespace kvaf
