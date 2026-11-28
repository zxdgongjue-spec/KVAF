#pragma once
// Host submission fault tests only; production builds use CANN declarations.
#include "../../offload_fake_acl/acl/acl.h"

using aclrtBinary = void*;
using aclrtBinHandle = void*;
using aclrtFuncHandle = void*;
enum {
  ACL_RT_LAUNCH_KERNEL_ATTR_SCHEM_MODE,
  ACL_RT_LAUNCH_KERNEL_ATTR_DYN_UBUF_SIZE,
  ACL_RT_LAUNCH_KERNEL_ATTR_TIMEOUT_US,
  ACL_RT_LAUNCH_KERNEL_ATTR_ENGINE_TYPE,
  ACL_RT_ENGINE_TYPE_AIV,
};
struct aclrtLaunchKernelAttr {
  int id{};
  struct {
    std::uint32_t schemMode{}, dynUBufSize{}, engineType{};
    struct { std::uint32_t timeoutLow{}, timeoutHigh{}; } timeoutUs;
  } value;
};
struct aclrtLaunchKernelCfg {
  std::uint32_t numAttrs{};
  aclrtLaunchKernelAttr* attrs{};
};
extern "C" {
aclError aclrtMemsetAsync(void*, std::size_t, int, std::size_t, aclrtStream);
aclrtBinary aclrtCreateBinary(const void*, std::size_t);
aclError aclrtBinaryLoad(aclrtBinary, aclrtBinHandle*);
aclError aclrtDestroyBinary(aclrtBinary);
aclError aclrtBinaryGetFunction(aclrtBinHandle, const char*, aclrtFuncHandle*);
aclError aclrtLaunchKernelWithHostArgs(aclrtFuncHandle, std::uint32_t, aclrtStream,
    const aclrtLaunchKernelCfg*, void*, std::size_t, void*, std::size_t);
}
