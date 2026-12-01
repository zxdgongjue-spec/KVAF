#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

#include "runtime.h"

namespace kvaf {

enum class CpuGatherMode { kAdaptive, kActive, kPassive };
enum class CpuMemoryPageMode {
  kDefault,
  kTransparentHugePage,
  // Explicit HugeTLB modes use log2(page size in bytes).
  kHugeTlb2M = 21,
  kHugeTlb1G = 30,
};

bool ParseCpuMemoryPageMode(std::string_view text, CpuMemoryPageMode& mode);

struct CpuRuntimeOptions {
  std::string ub_device;
  bool has_eid_index{false};
  std::uint32_t eid_index{0};
  std::uint32_t gather_threads{12U};
  CpuGatherMode gather_mode{CpuGatherMode::kActive};
  CpuMemoryPageMode memory_page_mode{CpuMemoryPageMode::kTransparentHugePage};
  std::string hal_library{"libascend_hal.so"};
  bool gather_affinity{true};
  bool align_capacity{true};
};

// CPU endpoint Runtime. Allocation requests select URMA or UBmem per session;
// RuntimeService owns the listening socket and calls ServeConnection.
class CpuRuntime final : public Runtime {
 public:
  CpuRuntime();
  ~CpuRuntime() override;

  CpuRuntime(const CpuRuntime&) = delete;
  CpuRuntime& operator=(const CpuRuntime&) = delete;

  Status Initialize(const CpuRuntimeOptions& options);

  Status LinkTo(const LinkTarget& target) override;
  Status AcceptLink(const LinkTarget& peer) override;
  Status ReleaseLink(LinkId link_id) override;
  Status ServeConnection(int connection_fd) override;
  Status Shutdown() override;
  bool initialized() const override;
  RuntimeCapabilities capabilities() const override;

 private:
  Status ReleaseLinkUnlocked(LinkId);
  mutable std::shared_mutex lifecycle_;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace kvaf
