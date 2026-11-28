#pragma once

#include "cpu_push_get_abi.h"
#include "status.h"

namespace kvaf::cpu_push {

inline std::uint64_t LoadMailboxWord(const void* address) {
  return __atomic_load_n(static_cast<const std::uint64_t*>(address), __ATOMIC_ACQUIRE);
}

inline std::uint64_t LoadMailboxSequence(const void* notify_address, bool& profile) {
  // The device strongly orders its notify WRITE after the request data.
  const auto notify = LoadMailboxWord(notify_address);
  profile = (notify & kProfileNotify) != 0;
  return notify & ~kProfileNotify;
}

inline bool ValidMailboxSequence(std::uint64_t sequence, std::uint64_t previous) {
  return sequence > previous && sequence <= UINT32_MAX;
}

inline Status ValidateMailboxHeader(const Request& request, std::uint64_t sequence,
                                    std::uint32_t capacity, std::uint32_t token_bytes,
                                    std::uint32_t workers, bool allow_empty) {
  if (request.magic != kMagic || request.sequence != sequence || !ValidMailboxSequence(sequence, 0) ||
      (!allow_empty && !request.count) || request.count > capacity ||
      request.token_bytes != token_bytes || request.workers != workers)
    return Status::InvalidArgument("CPU push request header mismatch");
  if ((request.reserved & kHeadStart) &&
      (request.reserved_words[0] != kChunkRows || request.count <= kChunkRows))
    return Status::InvalidArgument("CPU push descriptor prefix mismatch");
  return Status::OK();
}

}  // namespace kvaf::cpu_push
