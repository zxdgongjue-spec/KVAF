#ifndef KVAF_AIV_BATCH_PUT_SUBMIT_H_
#define KVAF_AIV_BATCH_PUT_SUBMIT_H_

// Host-only execution helpers. Keep ACL types out of the shared device ABI.
#include "batch_put_internal.h"
#include "kvaf_aiv_batch_put.h"

extern "C" int32_t KvafExecuteBatchPutLaunchInternalTracked(
    const KvafExecuteBatchPutLaunchArgs* arguments, aclrtStream stream,
    uint32_t* launch_attempted);

// Caller owns validated transport/input handles and holds the launch mutex.
int32_t KvafExecuteBatchPutSubmitSync(
    const KvafExecuteBatchPutLaunchArgs& arguments, aclrtStream stream,
    KvafBatchPutCoreStatus* core_status, uint32_t core_status_count,
    uint32_t* launch_attempted, uint64_t* submit_ns, uint64_t* completion_ns);

#endif  // KVAF_AIV_BATCH_PUT_SUBMIT_H_
