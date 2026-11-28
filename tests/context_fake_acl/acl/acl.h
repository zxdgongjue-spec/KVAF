#pragma once

// Minimal declarations for the Context guard's hardware-independent tests.
using aclError = int;
using aclrtContext = void*;
constexpr aclError ACL_SUCCESS = 0;
constexpr aclError ACL_ERROR_RT_CONTEXT_NULL = 107002;

extern "C" {
aclError aclrtGetCurrentContext(aclrtContext*);
aclError aclrtSetCurrentContext(aclrtContext);
}
