#pragma once
#include <acl/acl.h>
#include "access_operator.h"
#include "execution_view.h"
#include "kvaf_aiv_batch_get.h"
#include "gather_batch_get_abi.h"
#include "batch_get_graph.h"

extern "C" int32_t KvafGatherBatchGetLoadKernel(const char* path);
extern "C" int32_t KvafGatherBatchGetLaunch(const KvafGatherBatchGetArgs* args, void* stream);
namespace kvaf {
namespace aiv_batch_get_detail {
inline const char* ProbeName(uint32_t probe) {
  switch (probe) {
    case KVAF_GATHER_PROBE_ACK: return "ack";
    case KVAF_GATHER_PROBE_WQE: return "wqe";
    case KVAF_GATHER_PROBE_SQ: return "sq";
    case KVAF_GATHER_PROBE_FIRST_READ: return "first_read";
    default: return "none";
  }
}
}  // namespace aiv_batch_get_detail

struct GatherResources;

struct GatherInvocation final : ExecutionState {
  explicit GatherInvocation(const GatherResources* resources) : owner(resources) {}
  bool HasPendingResources() const { return pending || output_buffer; }
  const GatherResources* owner;
  aclrtStream pending{};
  KvafBatchGetLocalBuffer* output_buffer{};
  bool pending_profile{}, profile_valid{}, pending_status_check{}, head_start{};
  uint64_t profile_begin_ns{};
  GatherBatchGetProfile latest_profile{};
  aiv_batch_get_detail::GraphNodeStatus graph;
  uint64_t graph_output_entity{};
};

struct GatherProgress {
  ExecutionHealth health;
  aiv_batch_get_detail::GraphResidency graphs;
  uint64_t sequence{};
};

class GatherOutputRegistration {
 public:
  int Acquire(const MutableBufferView&, KvafBatchGetLocalBuffer**, uint64_t* entity);
  void Release(KvafBatchGetLocalBuffer*&);
 private:
  friend struct GatherResources;
  KvafBatchGetTransport* transport_{};
};

struct GatherLaunchView {
  ExecutionViewCommon common;
  const KvafGatherBatchGetArgs& args;
  GatherProgress& progress;
  GatherOutputRegistration& outputs;
  uint32_t cores, token_bytes;
  void* status_device;
  void* status_host;
  void* queues;
  void* profile_device;
  void* profile_host;
  bool initialized, profiling, check_async_status;

  uint64_t StatusBytes() const { return cores * sizeof(KvafAivBatchGetStatus); }
  uint64_t ProfileBytes() const { return cores * sizeof(KvafGatherBatchGetCoreProfile); }
  Status AclFailure(const char* phase, aclError code) const;
};

class GatherHostOperator {
 public:
  static Status Execute(const BatchGetExecRequest&, const GatherLaunchView&, GatherInvocation& active,
                        GatherInvocation& eager);
  static Status Drain(const GatherLaunchView&, const GatherInvocation& active, GatherInvocation& eager);
  static Status PrepareGraph(const GetGraphOptions&, const GatherLaunchView&, GatherInvocation& node,
                             GatherInvocation& eager);
  static Status CheckGraph(void*, const GatherLaunchView&, const GatherInvocation& node);
  static Status FinishGraph(void*, bool discard, const GatherLaunchView&, GatherInvocation& node);
  static Status CopyProfile(GatherBatchGetProfile*, const GatherLaunchView&, const GatherInvocation& active,
                            const GatherInvocation& eager);
};
}  // namespace kvaf
