#include "gather_read.h"

#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <type_traits>

#include "cpu_gather.h"
#include "transport_internal.h"
#include "aicpu_urma/cache.h"

namespace kvaf::aicpu_urma {
namespace {
using namespace detail;

template <typename T>
void EnsureSlots(std::vector<T>& slots, std::size_t count) {
  if (count > slots.size()) slots.resize(count);
}

constexpr std::uint32_t kGatherWaveWrs = 4096U;

struct FixedReadSpans {
  static constexpr std::uint32_t max_wr_bytes = 65536U;
  std::uint32_t token_bytes;
  const std::int32_t* rows;

  explicit FixedReadSpans(const AicpuBatchGetInput& request)
      : token_bytes(request.token_bytes),
        rows(reinterpret_cast<const std::int32_t*>(request.output_indices)) {}
  std::uint32_t Length(std::uint32_t) const { return token_bytes; }
  std::uint64_t Destination(std::uint32_t i) const {
    return static_cast<std::uint64_t>(rows[i]) * token_bytes;
  }
};

struct RangeReadSpans {
  std::uint32_t max_wr_bytes;
  const std::int64_t* lengths;
  const std::int64_t* destinations;

  explicit RangeReadSpans(const AicpuBatchGetRangesInput& request)
      : max_wr_bytes(request.read_chunk_bytes),
        lengths(reinterpret_cast<const std::int64_t*>(request.lengths)),
        destinations(reinterpret_cast<const std::int64_t*>(request.output_offsets)) {}
  std::uint32_t Length(std::uint32_t i) const { return static_cast<std::uint32_t>(lengths[i]); }
  std::uint64_t Destination(std::uint32_t i) const { return destinations[i]; }
};

struct DirectRangeReadSpans : RangeReadSpans {
  const std::uint64_t* addresses;
  const std::int32_t* indices;
  const std::int64_t* offsets;

  explicit DirectRangeReadSpans(const AicpuBatchGetRangesInput& request)
      : RangeReadSpans(request),
        addresses(reinterpret_cast<const std::uint64_t*>(request.address_table)),
        indices(reinterpret_cast<const std::int32_t*>(request.indices)),
        offsets(reinterpret_cast<const std::int64_t*>(request.source_offsets)) {}
  std::uint64_t Source(std::uint32_t i) const { return addresses[indices[i]] + offsets[i]; }
};

template <typename ReadSpans>
constexpr bool kDirectRanges = std::is_same_v<ReadSpans, DirectRangeReadSpans>;

void BeginGatherWave(RequestBuffer& queue, std::uint32_t sgl_size, std::uint32_t wave_wrs) {
  EnsureSlots(queue.wrs, wave_wrs);
  EnsureSlots(queue.local_sges, queue.wrs.size() * sgl_size);
  EnsureSlots(queue.remote_sges, queue.wrs.size());
  queue.wr_count = 0U;
}

// Resolve this request's fixed addresses and registration once, before batches.
// Only allocation capacity survives a request; no WR/layout contents are cached.
struct GatherBuildLayout {
  std::uint64_t output, staging;
  std::uint32_t sgl_size;
  urma_target_seg_t* local_segment;
  urma_target_seg_t* remote_segment;
  urma_jfs_wr_t prototype{};

  GatherBuildLayout(Queue& worker, const GatherReadArgs& args, bool direct_ranges)
      : output(args.output),
        staging(args.remote_staging),
        sgl_size(direct_ranges ? 1U : std::min(args.sgl_size, kvaf::kGatherMaxSglSize)),
        local_segment(LocalSegment(args.output, args.output_extent)),
        remote_segment(state.remote) {
    prototype.opcode = URMA_OPC_READ;
    prototype.flag.bs.comp_order = 1;
    prototype.flag.bs.place_order = URMA_RELAX_ORDER;
    prototype.tjetty = worker.target;
    prototype.rw.src.num_sge = 1U;
  }
};

template <typename ReadSpans>
void BuildReadBatch(Queue& worker, const GatherBuildLayout& layout, const ReadSpans& spans,
                    std::uint32_t& span_index,
                    std::uint32_t last, std::uint32_t& span_offset, std::uint64_t& source_offset,
                    std::uint32_t batch_wrs, std::uint32_t& local_index) {
  auto& queue = worker.requests;
  auto index = span_index;
  auto offset = span_offset;
  auto source_position = source_offset;
  auto* local = queue.local_sges.data();
  auto* remote = queue.remote_sges.data();
  auto* requests = queue.wrs.data();
  auto sequence = worker.sequence;
  auto wr_count = queue.wr_count;
  const auto wave_wrs = static_cast<std::uint32_t>(queue.wrs.size());
  const auto wr_limit = wr_count + std::min(batch_wrs, wave_wrs - wr_count);
  while (index < last && wr_count < wr_limit) {
    const auto wr_index = wr_count++;
    const auto local_begin = local_index;
    std::uint32_t bytes = 0U, local_count = 0U;
    auto source = layout.staging + source_position;
    if constexpr (kDirectRanges<ReadSpans>) {
      const auto length = spans.Length(index);
      bytes = length - offset;
      if (spans.max_wr_bytes) bytes = std::min(bytes, spans.max_wr_bytes);
      source = spans.Source(index) + offset;
      local[local_index++] = {layout.output + spans.Destination(index) + offset, bytes,
                              layout.local_segment, nullptr};
      local_count = 1U;
      offset += bytes;
      if (offset == length) {
        ++index;
        offset = 0U;
      }
    } else if (spans.max_wr_bytes == 0U) {
      // One complete range per SGE. The validated lane payload fits uint32,
      // so the sum of these lengths fits the source SGE's byte field.
      local_count = std::min(last - index, layout.sgl_size);
      for (std::uint32_t row = 0; row < local_count; ++row, ++index) {
        const auto length = spans.Length(index);
        const auto target = layout.output + spans.Destination(index);
        local[local_index++] = {target, length, layout.local_segment, nullptr};
        bytes += length;
      }
    } else {
      while (index < last && local_count < layout.sgl_size && bytes < spans.max_wr_bytes) {
        const auto span_length = spans.Length(index);
        const auto length = std::min(span_length - offset, spans.max_wr_bytes - bytes);
        const auto target = layout.output + spans.Destination(index) + offset;
        local[local_index++] = {target, length, layout.local_segment, nullptr};
        ++local_count;
        bytes += length;
        offset += length;
        if (offset == span_length) {
          ++index;
          offset = 0U;
        }
      }
    }
    source_position += bytes;
    remote[wr_index] = {source, bytes, layout.remote_segment, nullptr};
    auto wr = layout.prototype;
    wr.user_ctx = ++sequence;
    wr.rw.src.sge = reinterpret_cast<urma_sge_t*>(&remote[wr_index]);
    wr.rw.dst.sge = reinterpret_cast<urma_sge_t*>(local + local_begin);
    wr.rw.dst.num_sge = local_count;
    wr.next = requests + wr_index + 1U;
    requests[wr_index] = wr;
  }
  if (wr_count != 0U) {
    auto& tail = requests[wr_count - 1U];
    tail.next = nullptr;
    const bool final = index == last || wr_count == wave_wrs;
    tail.flag.bs.place_order = final ? URMA_STRONG_ORDER : URMA_RELAX_ORDER;
    tail.flag.bs.complete_enable = final;
  }
  queue.wr_count = wr_count;
  worker.sequence = sequence;
  span_index = index;
  span_offset = offset;
  source_offset = source_position;
}

struct GatherPrefix {
  const GatherReadArgs& args;
  GatherReadStatus& gather;
  std::uint32_t worker_index;
  std::uint64_t ready_bytes = 0;
  BatchGetWorkerProfile* profile = nullptr;
};

bool WaitBatchPrefix(GatherPrefix& prefix, const urma_jfs_wr_t& tail,
                     UmdkControlStatus& submitted) {
  const auto& args = prefix.args;
  const auto& source = *reinterpret_cast<const Sge*>(tail.rw.src.sge);
  const auto required = source.addr + source.len - args.remote_staging;
  if (required <= prefix.ready_bytes) return true;
  auto& gather = prefix.gather;
  gather.phase = kWaitReadyPrefix;
  const auto scratch = args.scratch;  // Already offset to this worker's mailbox.
  const UmdkTransfer transfer{
      args.remote_descriptor + offsetof(kvaf::peer::GatherDescriptorHeader, ready_bytes), scratch,
      8};
  bool success = false;
  for (std::uint32_t poll = 0; poll < 10000; ++poll) {
    UmdkControlStatus query{};
    if (prefix.profile) ++prefix.profile->ready_queries;
    // The dedicated control Jetty can complete this query while data READs
    // remain outstanding; controls use their own WR storage.
    if (!TransferControl(false, &transfer, 1, query, prefix.worker_index)) {
      errno = query.error_number;
      Fail(submitted, query.stage, query.result);
      gather.result = kGatherTransportFailed;
      break;
    }
    // READ DMA replaced the cached progress word; CQ completion precedes this load.
    FlushUmdkCache(reinterpret_cast<const void*>(scratch), 8);
    prefix.ready_bytes = *reinterpret_cast<const volatile std::uint64_t*>(scratch);
    if ((prefix.ready_bytes & kvaf::peer::kGatherErrorBit) != 0 ||
        prefix.ready_bytes > args.bytes) {
      gather.result = kCpuGatherFailed;
      Fail(submitted, "CPU ready prefix error");
      break;
    }
    if (prefix.ready_bytes >= required) {
      success = true;
      break;
    }
  }
  if (!success) {
    gather.ack_seen = prefix.ready_bytes;
    if (gather.result == 0) {
      gather.result = kGatherTimeout;
      errno = ETIMEDOUT;
      Fail(submitted, "waiting for CPU ready prefix timed out", ETIMEDOUT);
    }
  } else
    gather.phase = kReadStaging;
  return success;
}

template <typename ReadSpans>
bool ReadBatches(Queue& worker, const ReadSpans& spans,
                 const GatherReadArgs& args, GatherReadStatus& status,
                 std::uint32_t first, std::uint32_t last, std::uint64_t bytes,
                 UmdkControlStatus& error,
                 BatchGetWorkerProfile* profile) {
  if (first == last) return true;
  const auto setup_start = profile ? BatchGetProfileNowNs() : 0U;
  const GatherBuildLayout layout(worker, args, kDirectRanges<ReadSpans>);
  if (!layout.local_segment) return Fail(error, "READ output is not registered");
  GatherPrefix prefix{args, status, args.worker_index, 0U, profile};
  if (profile) profile->read_setup_ns += BatchGetProfileNowNs() - setup_start;
  std::uint64_t max_wrs = (args.source_span_count + layout.sgl_size - 1U) / layout.sgl_size;
  // A nonzero byte limit can also end a WR partway through an SGE.
  if (spans.max_wr_bytes != 0U)
    max_wrs += (bytes + spans.max_wr_bytes - 1U) / spans.max_wr_bytes;
  const auto wave_wrs = static_cast<std::uint32_t>(std::min<std::uint64_t>(kGatherWaveWrs, max_wrs));
  std::uint32_t span_offset = 0;
  std::uint64_t remote_offset = 0;
  while (first < last) {
    auto& queue = worker.requests;
    {
      BatchGetProfileScope timer(profile ? &profile->read_setup_ns : nullptr);
      BeginGatherWave(queue, layout.sgl_size, wave_wrs);
    }
    std::uint32_t local_index = 0;
    const auto start = NowNs();
    do {
      const auto batch_first = queue.wr_count;
      {
        BatchGetProfileScope timer(profile ? &profile->wr_build_ns : nullptr);
        BuildReadBatch(worker, layout, spans, first, last, span_offset, remote_offset,
                          args.sq_batch_wqes, local_index);
      }
      auto* tail = &queue.wrs[queue.wr_count - 1U];
      bool ready = true;
      if constexpr (!kDirectRanges<ReadSpans>) {
        if (args.pipeline_chunk_bytes) {
          BatchGetProfileScope timer(profile ? &profile->ready_wait_ns : nullptr);
          ready = WaitBatchPrefix(prefix, *tail, error);
        }
      }
      bool posted = false;
      if (ready) {
        BatchGetProfileScope timer(profile ? &profile->post_ns : nullptr);
        posted = PostBatch(worker, &queue.wrs[batch_first], tail, error);
      }
      if (!ready || !posted) {
        worker.poisoned = true;
        return false;
      }
      if (profile) {
        profile->read_wqes += queue.wr_count - batch_first;
        ++profile->post_calls;
      }
    } while (first < last && queue.wr_count < queue.wrs.size());
    // Retain every WR/SGL slot until the final ordered CQE for this wave.
    {
      BatchGetProfileScope timer(profile ? &profile->cq_wait_ns : nullptr);
      // Range waves can spend time waiting on CPU gather between posts.
      const auto cq_start = std::is_same_v<ReadSpans, FixedReadSpans> ? start : NowNs();
      if (!WaitCompletion(worker, queue.wrs[queue.wr_count - 1U].user_ctx, cq_start, 1000, error))
        return false;
    }
  }
  return true;
}

template <typename ReadSpans>
std::uint32_t ReadPayload(const ReadSpans& spans,
                          const GatherReadArgs& args, GatherReadStatus& status,
                          std::uint32_t first, std::uint32_t last, std::uint64_t bytes,
                          BatchGetWorkerProfile* profile) {
  std::shared_lock<std::shared_mutex> lock(state_mutex);
  const auto worker_index = args.worker_index;
  if (worker_index >= state.worker_count || args.worker_count != state.worker_count ||
      args.context.owner_pid != static_cast<std::uint64_t>(getpid()) ||
      args.context.session != state.session || args.sgl_size == 0 || args.sq_batch_wqes == 0)
    return kGatherTransportFailed;
  std::lock_guard<std::mutex> worker_lock(worker_mutexes[worker_index]);
  auto& worker = DataQueue(worker_index);
  if (worker.poisoned || worker.target == nullptr || state.remote == nullptr)
    return kGatherTransportFailed;
  UmdkControlStatus error{};
  if (!ReadBatches(worker, spans, args, status, first, last, bytes, error, profile)) {
    std::fprintf(stderr,
                 "==============[KVAF_AICPU_URMA]=========== "
                 "%s_UMDK_READ_ERROR worker=%u stage=%s result=%d errno=%d cq_status=%d "
                 "cq_context=%llu\n",
                 kDirectRanges<ReadSpans> ? "DIRECT" : "GATHER",
                 worker_index, error.stage, error.result, error.error_number,
                 error.cq_status, static_cast<unsigned long long>(error.cq_context));
    status.cqe_word = error.cq_status != 0 ? error.cq_status : error.error_number;
    return status.result != 0 ? static_cast<std::uint32_t>(status.result) : kGatherTransportFailed;
  }
  return 0;
}

void Flush(const void* address, std::uint64_t bytes) { FlushUmdkCache(address, bytes); }

void WaitAck(const GatherReadArgs& args, GatherReadStatus& status) {
  const UmdkTransfer transfer{args.remote_ack, args.scratch + 8U, 8U};
  for (unsigned poll = 0; poll < 10000U; ++poll) {
    status.result = UmdkTransferSync(&args.context, false, &transfer, 1U, args.worker_index);
    if (status.result) return;
    // READ DMA replaced the ACK word in this running kernel, without a CANN handoff.
    Flush(reinterpret_cast<void*>(transfer.local), transfer.bytes);
    status.ack_seen = *reinterpret_cast<const volatile std::uint64_t*>(transfer.local);
    if (status.ack_seen == args.sequence) return;
    if (status.ack_seen == (args.sequence | kvaf::peer::kGatherErrorBit)) {
      status.result = kCpuGatherFailed;
      return;
    }
  }
  status.result = kGatherTimeout;
}

// Build only the source descriptor consumed by the remote CPU. READ destinations
// come directly from the caller's output_indices; no target list is materialized.
bool BuildCurrentRequest(const UmdkBatchGetArgs& launch, GatherReadArgs& args,
                         std::uint32_t first, std::uint32_t last, GatherReadStatus&,
                         BatchGetWorkerProfile* profile) {
  const auto& request = launch.request;
  if (!request.address_table || (request.indices && !request.offsets) || !request.miss_count ||
      !request.output_indices || !args.output || !request.token_bytes ||
      request.request_capacity > kGatherMaxSpans)
    return false;
  const auto* addresses = reinterpret_cast<const std::uint64_t*>(request.address_table);
  const auto* indices = reinterpret_cast<const std::int32_t*>(request.indices);
  const auto* offsets = reinterpret_cast<const std::int32_t*>(request.offsets);
  // Input tensors are ready before this CANN kernel starts, as in the control
  // and CPU-push kernels. AICPU only reads them; no per-request cache sweep.
  auto* descriptor = reinterpret_cast<kvaf::peer::GatherDescriptorHeader*>(args.source_descriptor);
  auto* sources = reinterpret_cast<kvaf::peer::GatherSpan*>(descriptor + 1);
  if (!request.indices) {
    for (auto i = first; i < last; ++i)
      sources[args.source_span_count++] = {addresses[i], request.token_bytes, 0U};
  } else {
    for (auto i = first; i < last; ++i)
      sources[args.source_span_count++] = {addresses[indices[i]] + offsets[i], request.token_bytes, 0U};
  }
  const auto bytes = static_cast<std::uint64_t>(args.source_span_count) * request.token_bytes;
  if (bytes > UINT32_MAX) return false;
  args.bytes = static_cast<std::uint32_t>(bytes);
  *descriptor = {kvaf::peer::kGatherDescriptorMagic, args.sequence, args.remote_staging,
                 args.source_span_count, args.bytes, args.pipeline_chunk_bytes, request.token_bytes};
  if (args.bytes) {
    BatchGetProfileScope timer(profile ? &profile->descriptor_cache_ns : nullptr);
    // AICPU wrote this descriptor; the following in-kernel URMA WRITE DMA reads it.
    Flush(descriptor, kvaf::peer::GatherDescriptorBytes(args.source_span_count));
  }
  return true;
}

template <bool direct_ranges>
bool BuildRangeRequest(const UmdkBatchGetRangesArgs& launch, GatherReadArgs& args,
                       std::uint32_t first, std::uint32_t last, GatherReadStatus& status,
                       std::uint64_t& total) {
  const auto& r = launch.request;
  if (!r.address_table || !r.valid_table || !r.table_lengths || !r.indices ||
      !r.source_offsets || !r.lengths || !r.output_offsets || !args.output ||
      !r.table_capacity || r.request_capacity > kGatherMaxSpans ||
      (!direct_ranges && !launch.lane_staging_bytes))
    return false;
  if (first == last) return true;

  const auto* addresses = reinterpret_cast<const std::uint64_t*>(r.address_table);
  const auto* valid = reinterpret_cast<const std::uint8_t*>(r.valid_table);
  const auto* table_lengths = reinterpret_cast<const std::uint64_t*>(r.table_lengths);
  const auto* indices = reinterpret_cast<const std::int32_t*>(r.indices);
  const auto* offsets = reinterpret_cast<const std::int64_t*>(r.source_offsets);
  const auto* lengths = reinterpret_cast<const std::int64_t*>(r.lengths);
  const auto* destinations = reinterpret_cast<const std::int64_t*>(r.output_offsets);
  auto* descriptor = reinterpret_cast<peer::GatherDescriptorHeader*>(args.source_descriptor);
  auto* sources = direct_ranges ? nullptr : reinterpret_cast<peer::GatherSpan*>(descriptor + 1);
  const auto capacity = std::min<std::uint64_t>(launch.lane_staging_bytes, UINT32_MAX);
  for (auto i = first; i < last; ++i) {
    status.failed_request = i;
    const auto index = indices[i];
    if (index < 0 || static_cast<std::uint32_t>(index) >= r.table_capacity || !valid[index] ||
        offsets[i] < 0 || lengths[i] <= 0 || destinations[i] < 0)
      return false;
    const auto address = addresses[index];
    const auto object_bytes = table_lengths[index];
    const auto offset = static_cast<std::uint64_t>(offsets[i]);
    const auto length = static_cast<std::uint64_t>(lengths[i]);
    const auto destination = static_cast<std::uint64_t>(destinations[i]);
    if (!peer::GatherRange(launch.kv_base, launch.kv_bytes, address, object_bytes) ||
        offset > object_bytes || length > object_bytes - offset ||
        destination > args.output_extent || length > args.output_extent - destination)
      return false;
    if constexpr (direct_ranges) {
      if (length > UINT32_MAX) return false;
    } else {
      if (length > capacity - total) {
        status.result = kGatherStagingExceeded;
        status.required_bytes = total + length;
        return false;
      }
      sources[i - first] = {address + offset, static_cast<std::uint32_t>(length), 0U};
    }
    total += length;
  }
  status.failed_request = UINT64_MAX;
  args.source_span_count = last - first;
  if constexpr (!direct_ranges) {
    args.bytes = static_cast<std::uint32_t>(total);
    *descriptor = {peer::kGatherDescriptorMagic, args.sequence, args.remote_staging,
                   args.source_span_count, args.bytes, args.pipeline_chunk_bytes, 0U};
    Flush(descriptor, peer::GatherDescriptorBytes(args.source_span_count));
  }
  return true;
}

bool StartGather(GatherReadArgs& args, GatherReadStatus& status, BatchGetWorkerProfile* profile) {
  const UmdkTransfer descriptor{args.remote_descriptor, args.source_descriptor,
                                kvaf::peer::GatherDescriptorBytes(args.source_span_count)};
  status.phase = kWriteSourceList;
  {
    BatchGetProfileScope timer(profile ? &profile->source_write_ns : nullptr);
    status.result = UmdkTransferSync(&args.context, true, &descriptor, 1U, args.worker_index);
  }
  if (status.result) return false;
  status.phase = kNotifyCpu;
  auto* scratch = reinterpret_cast<std::uint64_t*>(args.scratch);
  scratch[0] = args.sequence;
  scratch[2] = args.remote_descriptor;
  // AICPU just wrote sequence/descriptor pointer; URMA WRITE DMA reads this line.
  // AICPU does not write it again until the next request, so polls need no pre-READ flush.
  Flush(scratch, 24U);
  const UmdkTransfer notify[] = {{args.remote_command, args.scratch + 16U, 8U},
                                 {args.remote_notify, args.scratch, 8U}};
  {
    BatchGetProfileScope timer(profile ? &profile->notify_ns : nullptr);
    status.result = UmdkTransferSync(&args.context, true, notify, 2U, args.worker_index);
  }
  if (!status.result && !args.pipeline_chunk_bytes) {
    status.phase = kWaitCpuAck;
    BatchGetProfileScope timer(profile ? &profile->ack_ns : nullptr);
    WaitAck(args, status);
  }
  return !status.result;
}
template <typename ReadSpans, typename Launch>
std::uint32_t ExecuteRead(Launch* launch, std::uint64_t request_count, std::uint64_t lane_staging_bytes) {
  constexpr bool ranges = !std::is_same_v<ReadSpans, FixedReadSpans>;
  constexpr bool direct_ranges = kDirectRanges<ReadSpans>;
  if (!launch || !request_count || !launch->gather.core_status ||
      (!direct_ranges && !launch->gather.scratch) ||
      !launch->gather.execution_control ||
      !launch->gather.worker_count ||
      launch->gather.worker_count > kGatherMaxWorkers)
    return 1U;
  auto args = launch->gather;
  auto& control = *reinterpret_cast<GatherExecutionControl*>(args.execution_control);
  if (__atomic_load_n(&control.failed, __ATOMIC_ACQUIRE)) return ranges ? 0U : 1U;
  BatchGetWorkerProfile measured{};
  auto* profile = args.profile ? &measured : nullptr;
  if (profile) profile->enter_ns = BatchGetProfileNowNs();
  const auto ticket = ClaimBatchGetTicket(&control.claimed, args.worker_count);
  args.sequence = ticket.sequence;
  const auto worker = ticket.worker;
  args.worker_index = worker;
  args.core_status += worker * sizeof(GatherReadStatus);
  if constexpr (!direct_ranges) {
    args.scratch += worker * 64U;
    args.source_descriptor += worker * GatherLaneDescriptorBytes(args.worker_count);
    args.remote_staging += worker * lane_staging_bytes;
    args.remote_descriptor += worker * GatherLaneDescriptorBytes(args.worker_count);
    args.remote_notify += worker * sizeof(kvaf::peer::GatherControl);
    args.remote_ack += worker * sizeof(kvaf::peer::GatherControl);
    args.remote_command += worker * sizeof(kvaf::peer::GatherControl);
  }
  auto& status = *reinterpret_cast<GatherReadStatus*>(args.core_status);
  status = {};
  status.magic = kGatherStatusMagic;
  status.sequence = args.sequence;
  if constexpr (ranges) status.failed_request = UINT64_MAX;
  const auto active = *reinterpret_cast<const volatile std::int32_t*>(request_count);
  // Retain GatherRead's wide wire sequence. Leave enough ticket headroom for
  // every instance of the failed launch, so the counter cannot wrap first.
  if (args.sequence > (peer::kGatherErrorBit - 1U) / args.worker_count) {
    status.result = kGatherSequenceExhausted;
    __atomic_store_n(&control.failed, std::uint64_t{1}, __ATOMIC_RELEASE);
    return ranges ? 0U : 1U;
  }
  if (active < 0 || static_cast<std::uint32_t>(active) > launch->request.request_capacity) {
    status.result = kInvalidGatherRequest;
    if constexpr (ranges) return 0U;
    __atomic_store_n(&control.failed, std::uint64_t{1}, __ATOMIC_RELEASE);
    return 1U;
  }
  const auto count = static_cast<std::uint32_t>(active);
  const auto first = static_cast<std::uint64_t>(count) * worker / args.worker_count;
  const auto last = static_cast<std::uint64_t>(count) * (worker + 1U) / args.worker_count;
  bool built;
  std::uint64_t bytes = 0;
  {
    BatchGetProfileScope timer(profile ? &profile->request_ns : nullptr);
    if constexpr (ranges) {
      built = BuildRangeRequest<direct_ranges>(*launch, args, first, last, status, bytes);
    } else {
      built = BuildCurrentRequest(*launch, args, first, last, status, profile);
      bytes = args.bytes;
    }
  }
  if (!built) {
    if (!status.result) status.result = kInvalidGatherRequest;
  } else if (!bytes) {
    status.ack_seen = args.sequence;
  } else if constexpr (direct_ranges) {
    BatchGetProfileScope timer(profile ? &profile->read_ns : nullptr);
    status.phase = kReadDirect;
    status.result = ReadPayload(ReadSpans(launch->request), args, status, first, last, bytes, profile);
  } else if (StartGather(args, status, profile)) {
    {
      BatchGetProfileScope timer(profile ? &profile->read_ns : nullptr);
      status.phase = kReadStaging;
      status.result = ReadPayload(ReadSpans(launch->request), args, status, first, last, bytes, profile);
    }
    if (!status.result && args.pipeline_chunk_bytes) {
      if constexpr (ranges) status.phase = kWaitCpuAck;
      BatchGetProfileScope timer(profile ? &profile->ack_ns : nullptr);
      WaitAck(args, status);
    }
  }
  // Status/profile are consumed by CANN D2H after kernel completion on this stream.
  if (profile) {
    profile->bytes = bytes;
    profile->spans = args.source_span_count;
    profile->exit_ns = BatchGetProfileNowNs();
    auto* destination = reinterpret_cast<BatchGetWorkerProfile*>(args.profile) + worker;
    *destination = *profile;
  }
  if (status.result && !(ranges && IsGatherRangeArgumentError(status.result)))
    __atomic_store_n(&control.failed, std::uint64_t{1}, __ATOMIC_RELEASE);
  // Range errors are reported through the status buffer. A completed stream
  // lets the Host inspect status and release resources after an error.
  if constexpr (ranges) return 0U;
  return status.result ? 1U : 0U;
}
}  // namespace

std::uint32_t ExecuteGatherRead(UmdkBatchGetArgs* launch) {
  if (!launch || !launch->gather.worker_count || launch->gather.worker_count > kGatherMaxWorkers)
    return 1U;
  return ExecuteRead<FixedReadSpans>(launch, launch->request.miss_count,
      GatherLaneStagingBytes(launch->request.token_bytes, launch->gather.worker_count));
}

std::uint32_t ExecuteGatherReadRanges(UmdkBatchGetRangesArgs* launch) {
  if (!launch) return 1U;
  return ExecuteRead<RangeReadSpans>(launch, launch->request.request_count, launch->lane_staging_bytes);
}

std::uint32_t ExecuteDirectReadRanges(UmdkBatchGetRangesArgs* launch) {
  if (!launch) return 1U;
  return ExecuteRead<DirectRangeReadSpans>(launch, launch->request.request_count, 0U);
}

}  // namespace kvaf::aicpu_urma
