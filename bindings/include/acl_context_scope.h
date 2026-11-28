#pragma once

#include <acl/acl.h>

#include <string>

#include "status.h"

namespace kvaf::acl_python {

// Use only around native ACL work, after resolving framework Tensor/Stream
// metadata. In particular, do not run Torch device/stream operations while a
// different Context is temporarily current: Torch maintains its own device
// state. The resource owner must keep target alive for the entire operation.
class AclContextScope final {
 public:
  AclContextScope() = default;
  AclContextScope(const AclContextScope&) = delete;
  AclContextScope& operator=(const AclContextScope&) = delete;

  ~AclContextScope() noexcept {
    // Exception-unwinding fallback only. Normal callers use Restore() so an
    // unsuccessful restoration is observable instead of silently ignored.
    if (restore_required_) (void)aclrtSetCurrentContext(previous_);
  }

  Status Enter(aclrtContext target) {
    if (entered_ || restore_required_)
      return Status::InvalidState("ACL Context scope is already active");
    if (!target) return Status::InvalidArgument("Runtime ACL Context is null");

    previous_ = nullptr;
    const auto queried = aclrtGetCurrentContext(&previous_);
    if (queried != ACL_SUCCESS && queried != ACL_ERROR_RT_CONTEXT_NULL)
      return Failure("aclrtGetCurrentContext", queried);
    if (queried == ACL_ERROR_RT_CONTEXT_NULL) previous_ = nullptr;
    if (previous_ == target) {
      entered_ = true;
      return Status::OK();
    }

    // An unbound calling thread has no prior Context to restore. Attach it to
    // target, retaining the old API's first-use device binding behavior; never
    // call SetCurrentContext(nullptr) or ResetDevice to detach it.
    // Mark restoration before the API: even a failed switch should attempt to
    // restore an existing caller Context before the native scope is left.
    restore_required_ = previous_ != nullptr;
    const auto selected = aclrtSetCurrentContext(target);
    if (selected != ACL_SUCCESS) return Failure("aclrtSetCurrentContext", selected);
    entered_ = true;
    return Status::OK();
  }

  Status Restore() {
    if (restore_required_) {
      const auto restored = aclrtSetCurrentContext(previous_);
      if (restored != ACL_SUCCESS)
        return Failure("restoring caller ACL Context", restored);
      restore_required_ = false;
    }
    entered_ = false;
    return Status::OK();
  }

 private:
  static Status Failure(const char* operation, aclError error) {
    return Status::Internal(std::string(operation) + " failed (ACL " +
                            std::to_string(error) + ")");
  }

  aclrtContext previous_{nullptr};
  bool entered_{false};
  bool restore_required_{false};
};

}  // namespace kvaf::acl_python
