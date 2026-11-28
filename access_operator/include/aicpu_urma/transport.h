#pragma once
#include "aicpu_urma/control_abi.h"
namespace kvaf::aicpu_urma {
std::uint32_t UmdkTransferPost(const UmdkContext*, const UmdkTransfer*, std::uint32_t count, std::uint32_t worker);
// Five short, ordered writes from one registered workspace to one CPU mailbox.
// Each free control-flight slot caches its own WR/SGE template until queue teardown.
std::uint32_t UmdkTransferPostHead(const UmdkContext*, const UmdkTransfer*, std::uint32_t count, std::uint32_t worker);
std::uint32_t UmdkTransferWait(const UmdkContext*, std::uint32_t worker);
std::uint32_t UmdkTransferSync(const UmdkContext*, bool write, const UmdkTransfer*,
                               std::uint32_t count, std::uint32_t worker);
}  // namespace kvaf::aicpu_urma
