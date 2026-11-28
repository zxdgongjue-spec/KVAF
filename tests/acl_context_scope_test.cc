#include "acl_context_scope.h"

#include <cstdlib>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
void Check(bool passed, const char* expression) {
  if (!passed) {
    std::cerr << "Context check failed: " << expression << '\n';
    std::abort();
  }
}
#define CHECK(expression) Check((expression), #expression)
struct FakeAcl {
  aclrtContext current{nullptr};
  aclError query_error{ACL_SUCCESS};
  aclError switch_error{ACL_SUCCESS};
  bool switch_despite_error{false};
  int queries{0};
  std::vector<aclrtContext> switches;
};
thread_local FakeAcl acl;

aclrtContext Context(std::uintptr_t id) {
  return reinterpret_cast<aclrtContext>(id);
}
void Reset(aclrtContext current = nullptr) {
  acl = {};
  acl.current = current;
}

void SameContextHasNoSwitch() {
  Reset(Context(1));
  for (int i = 0; i < 100; ++i) {
    kvaf::acl_python::AclContextScope scope;
    CHECK(scope.Enter(Context(1)).ok());
    CHECK(scope.Restore().ok());
  }
  CHECK(acl.queries == 100);
  CHECK(acl.switches.empty());
}

void RestoreAnActualDifferentContext() {
  Reset(Context(1));
  {
    kvaf::acl_python::AclContextScope scope;
    CHECK(scope.Enter(Context(2)).ok());
    CHECK(acl.current == Context(2));
    CHECK(scope.Restore().ok());
    CHECK(acl.current == Context(1));
  }
  CHECK((acl.switches == std::vector<aclrtContext>{Context(2), Context(1)}));
  // An external framework can change Context between calls, including to a
  // different Context on the same device. Never use a cached last-device hint.
  acl.current = Context(3);
  {
    kvaf::acl_python::AclContextScope scope;
    CHECK(scope.Enter(Context(1)).ok());
  }
  CHECK(acl.current == Context(3));
}

void AttachAnUnboundThread() {
  for (const auto query_error : {ACL_SUCCESS, ACL_ERROR_RT_CONTEXT_NULL}) {
    Reset();
    acl.query_error = query_error;
    {
      kvaf::acl_python::AclContextScope scope;
      CHECK(scope.Enter(Context(1)).ok());
      CHECK(scope.Restore().ok());
    }
    CHECK(acl.current == Context(1));
    CHECK((acl.switches == std::vector<aclrtContext>{Context(1)}));
  }
}

void FailBeforeWorkAndRestoreFailedSwitch() {
  Reset(Context(1));
  {
    kvaf::acl_python::AclContextScope scope;
    CHECK(!scope.Enter(nullptr).ok());
    CHECK(acl.queries == 0 && acl.switches.empty());
    acl.query_error = 100001;
    CHECK(!scope.Enter(Context(2)).ok());
    CHECK(acl.switches.empty());
  }
  Reset(Context(1));
  {
    kvaf::acl_python::AclContextScope scope;
    acl.switch_error = 100002;
    acl.switch_despite_error = true;
    CHECK(!scope.Enter(Context(2)).ok());
    CHECK(acl.current == Context(2));
    acl.switch_error = ACL_SUCCESS;
    CHECK(scope.Restore().ok());
  }
  CHECK(acl.current == Context(1));
}

void ReportRestorationFailureAndAllowRetry() {
  Reset(Context(1));
  {
    kvaf::acl_python::AclContextScope scope;
    CHECK(scope.Enter(Context(2)).ok());
    acl.switch_error = 100003;
    const auto status = scope.Restore();
    CHECK(!status.ok());
    CHECK(status.message().find("100003") != std::string::npos);
    CHECK(acl.current == Context(2));
    CHECK(!scope.Enter(Context(3)).ok());
    acl.switch_error = ACL_SUCCESS;
    CHECK(scope.Restore().ok());
    CHECK(scope.Restore().ok());
  }
  CHECK(acl.current == Context(1));
  CHECK(acl.switches.size() == 3);
}

void RestoreDuringExceptionUnwinding() {
  Reset(Context(1));
  try {
    kvaf::acl_python::AclContextScope scope;
    CHECK(scope.Enter(Context(2)).ok());
    throw std::runtime_error("submission threw");
  } catch (const std::runtime_error&) {
  }
  CHECK(acl.current == Context(1));
}

void BackgroundThreadsUseTheirOwnCurrentContext() {
  Reset(Context(1));
  std::thread worker([] {
    Reset(Context(3));
    kvaf::acl_python::AclContextScope scope;
    CHECK(scope.Enter(Context(1)).ok());
    CHECK(scope.Restore().ok());
    CHECK(acl.current == Context(3));
    CHECK(acl.queries == 1);
  });
  worker.join();
  CHECK(acl.current == Context(1));
  CHECK(acl.queries == 0 && acl.switches.empty());
}
}  // namespace

extern "C" aclError aclrtGetCurrentContext(aclrtContext* out) {
  ++acl.queries;
  *out = acl.current;
  return acl.query_error;
}
extern "C" aclError aclrtSetCurrentContext(aclrtContext current) {
  CHECK(current != nullptr);
  acl.switches.push_back(current);
  if (acl.switch_error == ACL_SUCCESS || acl.switch_despite_error)
    acl.current = current;
  return acl.switch_error;
}

int main() {
  SameContextHasNoSwitch();
  RestoreAnActualDifferentContext();
  AttachAnUnboundThread();
  FailBeforeWorkAndRestoreFailedSwitch();
  ReportRestorationFailureAndAllowRetry();
  RestoreDuringExceptionUnwinding();
  BackgroundThreadsUseTheirOwnCurrentContext();
  std::cout << "ACL Context scope checks passed\n";
}
