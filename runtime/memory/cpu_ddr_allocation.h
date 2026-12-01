#pragma once

#include <cstddef>
#include <cstdint>

#include "cpu_runtime.h"

namespace kvaf {

std::string CpuMemoryPageModeName(CpuMemoryPageMode mode);
// Explicit HugeTLB backing is rounded to this size. Heap/THP uses the logical
// length (alignment 1); invalid page modes return zero.
std::size_t CpuDdrBackingAlignment(CpuMemoryPageMode mode);

// mapped_bytes is nonzero only for an owned, explicit HugeTLB mapping.
inline std::uint64_t CpuDdrRegistrationBytes(std::uint64_t bytes, std::size_t mapped_bytes,
                                            bool align_capacity) {
  return align_capacity && mapped_bytes ? mapped_bytes : bytes;
}

// Keep any allocation owned by the caller if prefaulting fails. The mapping
// length is tracked separately from the logical length exposed to clients.
Status AllocateCpuDdr(CpuMemoryPageMode mode, std::size_t bytes, void*& memory,
                      std::size_t& mapped_bytes);
Status ReleaseCpuDdr(void*& memory, std::size_t& mapped_bytes);

}  // namespace kvaf
