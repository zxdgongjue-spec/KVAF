#pragma once

#include <array>
#include <memory>
#include <utility>
#include <vector>

#include "acl/acl.h"
#include "peer_link.h"
#include "aicpu_urma/control_abi.h"
#include "requests.h"

namespace kvaf::aicpu_urma {

struct UmdkSessionConfig {
  std::string kernel_json;
  std::uint32_t workers{1U};
  std::shared_ptr<peer::PeerLink> peer_link;
  std::array<std::uint8_t, 16> local_eid{};
};

class UmdkSession {
 public:
  explicit UmdkSession(UmdkSessionConfig config) : config_(std::move(config)) {}
  Status Load();
  Status Ensure(std::uint64_t region_base, void* output, std::size_t output_bytes,
                const char* buffer_role, bool prepared_only = false,
                aclrtStream read_stream = nullptr);
  bool CanReadWhileWriting(std::uint64_t region_base, void* output,
                           std::size_t output_bytes, aclrtStream stream) const;
  Status Shutdown();
  // A failed launch/completion blocks reuse until Shutdown succeeds.
  Status Drain();
  using Launch = int32_t (*)(const UmdkControlArgs*, aclrtStream);
  Status SubmitWrite(void* descriptors, const void* pinned_descriptors, std::uint32_t count,
                     aclrtStream stream, Launch, bool* in_flight, BatchPutProfile*);
  Status FinishWrite(BatchPutProfile* profile = nullptr);
  const UmdkSessionConfig& config() const { return config_; }
  std::uint64_t session() const { return args_.session; }
  std::uint64_t owner_pid() const { return args_.owner_pid; }

 private:
  bool HasRegisteredBuffer(void* buffer, std::size_t bytes) const;
  Status Run(UmdkControlOp op, UmdkControlStatus& status);
  Status RunHbmRegistration(UmdkControlOp op, UmdkControlStatus& status, const char* buffer_role);
  Status CompletePending(UmdkControlStatus& status);
  Status CheckCompletion(const UmdkControlStatus& status);
  UmdkSessionConfig config_;
  UmdkControlArgs args_{};
  aclrtStream stream_{nullptr};
  aclrtStream pending_{nullptr};
  aclrtEvent write_done_{nullptr};
  void* write_status_{nullptr};
  bool connected_{false}, failed_{false};
  std::vector<std::pair<std::uint64_t, std::size_t>> registered_buffers_;
};

}  // namespace kvaf::aicpu_urma
