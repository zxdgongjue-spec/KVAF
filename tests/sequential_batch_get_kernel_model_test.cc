// Executes the production .asc against decoded SQ/CQ and a real CPU gather executor.
// DMA cache visibility and CANN code generation still require hardware tests.
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>
#ifdef _WIN32
#include <malloc.h>
#endif
#include "kernel_operator.h"
#include "cpu_gather_executor.h"
#include "cpu_push_get_abi.h"
#include "cpu_push_get_layout.h"
#include "cpu_push_gather_schedule.h"
#include "cpu_push_gather_executor.h"
#include "sequential_batch_get_abi.h"
// The CPU model exercises the kernel body, without Ascend ELF section placement.
#define __attribute__(...)
#include "../access_operator/algorithms/get/scatter/urma_aiv/kernel/execute_scatter_batch_get_aiv.asc"
// The production Ascend metadata section is not a valid native Mach-O section.
// Keep the metadata object/value in this model, as in the direct kernel model.
#define __attribute__(...)
#include "../access_operator/algorithms/get/gather/urma_aiv/kernel/execute_gather_batch_get_aiv.asc"
#undef __attribute__
#include "scatter_mailbox_templates.h"

namespace {
using namespace kvaf_scatter;
using kvaf_gather::kRead;
using kvaf_gather::kWrite;
using kvaf_gather::kErrorBit;
// Test fixture only; production launch ABIs are independent.
struct ModelArgs {
  KvafExecuteBatchGetKernelArgs request;
  uint64_t workspace;
  uint64_t workspace_bytes;
  uint64_t workspace_entity;
  uint64_t descriptor_offset;
  uint64_t staging_offset;
  uint64_t lane_descriptor_bytes;
  uint64_t lane_staging_bytes;
  uint64_t remote_staging;
  uint64_t remote_descriptor;
  uint64_t remote_control;
  uint64_t source_base;
  uint64_t source_bytes;
  uint64_t sequence;
  uint32_t mode;
  uint32_t sgl_size;
  uint32_t max_polls;
  uint32_t reserved;
  uint64_t profile{};
  uint32_t gather_probe{};
  uint32_t coalesce_sges{};
  uint32_t pipeline_chunk_bytes{};
  uint32_t prepare_ahead{}, cooperative_chunks{}, first_chunk_divisor{};
  uint32_t head_start{};
};
KvafScatterBatchGetArgs ScatterLaunchArgs(const ModelArgs& a) {
  return {a.request, a.workspace, a.workspace_bytes, a.descriptor_offset,
          a.staging_offset, a.source_base, a.source_bytes, a.sequence, a.max_polls, a.reserved};
}
void Launch(const ModelArgs& a) {
  if (a.mode == KVAF_SEQ_SCATTER) {
    KvafScatterBatchGetAivKernelV2(ScatterLaunchArgs(a));
  } else {
    KvafGatherBatchGetAivKernelV13({a.request, a.workspace, a.workspace_bytes,
      a.workspace_entity, a.descriptor_offset, a.lane_descriptor_bytes,
      a.lane_staging_bytes, a.remote_staging, a.remote_descriptor, a.remote_control,
      a.source_base, a.source_bytes, a.sequence, a.sgl_size, a.max_polls, a.profile,
      a.gather_probe, a.coalesce_sges, a.pipeline_chunk_bytes, a.prepare_ahead,
      a.cooperative_chunks, a.first_chunk_divisor, a.head_start});
  }
}
uint64_t Address(const void* p) { return reinterpret_cast<uint64_t>(p); }
uint64_t Align(uint64_t n) { return (n + 63) & ~uint64_t(63); }
template<class T> struct AlignedAllocator {
  using value_type = T;
  AlignedAllocator() = default;
  template<class U> AlignedAllocator(const AlignedAllocator<U>&) {}
  T* allocate(std::size_t n) {
#ifdef _WIN32
    void* p = _aligned_malloc(n * sizeof(T), 64);
    if (!p) throw std::bad_alloc();
#else
    void* p = nullptr;
    if (posix_memalign(&p, 64, n * sizeof(T))) throw std::bad_alloc();
#endif
    return static_cast<T*>(p);
  }
  void deallocate(T* p, std::size_t) {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
  }
  template<class U> bool operator==(const AlignedAllocator<U>&) const { return true; }
  template<class U> bool operator!=(const AlignedAllocator<U>&) const { return false; }
};
struct ModelQueue {
  struct PostedWqe {
    uint64_t pi;
    uint32_t blocks;
    std::array<uint32_t, 64> words{};
  };
  std::vector<uint32_t, AlignedAllocator<uint32_t>> sq =
      std::vector<uint32_t, AlignedAllocator<uint32_t>>(16 * 16);
  std::vector<PostedWqe> posted;
  std::vector<std::vector<uint64_t>> write_batches;
  alignas(64) uint32_t cq[2][16]{};
  uint32_t db{}, cq_db{};
  uint64_t pi{}, completed{}, cq_pi{}, cq_completed{}, doorbells{}, first_db_vfs{};
  uint64_t fail_cq_at{UINT64_MAX};
  uint64_t drop_cq_at{UINT64_MAX};
  uint64_t release_vf{}, sq_cache_lines{};
  uint32_t deferred_word{};
  bool deferred_cq{};
};
struct Fixture;
Fixture* fixture;
struct Fixture {
  uint32_t count, token, workers;
  int32_t active;
  ModelArgs args{};
  std::vector<uint8_t, AlignedAllocator<uint8_t>> remote, workspace;
  std::vector<uint8_t, AlignedAllocator<uint8_t>> mailbox_memory;
  KvafScatterMailboxContext mailbox{};
  std::vector<uint8_t> output, expected;
  std::vector<uint8_t, AlignedAllocator<uint8_t>> valid;
  std::vector<uint64_t, AlignedAllocator<uint64_t>> addresses;
  std::vector<int32_t, AlignedAllocator<int32_t>> indices, offsets, rows;
  std::vector<KvafSequentialStatus> status;
  std::vector<KvafGatherBatchGetCoreProfile> profiles;
  std::vector<KvafBatchGetQueueState> states;
  std::vector<KvafBatchGetDirectUrmaEntity> control_entities, data_entities;
  std::vector<std::unique_ptr<ModelQueue>> queues;
  std::vector<uint64_t> notified;
  std::vector<uint64_t> read_vf_begin, read_overlap_begin;
  std::vector<uint64_t> scratch_cache_lines;
  std::vector<uint32_t> ack_reads;
  std::vector<uint32_t> ready_reads;
  std::vector<uint64_t> first_read_ready;
  std::vector<bool> cpu_done;
  bool push_done{}, timeout{}, remote_error{}, cq_error{}, data_cq_error{}, future_done{};
  bool hold_done_until_scatter{}, copied_before_done{};
  bool jetty_lookahead{}, copied_across_chunk{};
  struct PushPart { uint32_t worker, chunk; kvaf::cpu_push::Range range; };
  std::vector<PushPart> push_parts;
  struct HeadPart { uint32_t worker, chunk, queue; kvaf::cpu_push::Range range; bool suffix, ready; };
  std::vector<HeadPart> head_parts;
  bool head_started_early{};
  bool check_head_cq_overlap{}, saw_head_cq{}, built_suffix_before_head_cq{};
  std::vector<bool> payload_read;
  uint32_t push_step{}, read_rows{};
  uint32_t payload_jettys{kvaf::cpu_push::kJettyCount};
  uint32_t lookahead_polls{};
  uint32_t push_polls{}, push_requests{}, data_reads{}, max_sges{}, completions{};
  std::mutex poll_mutex;
  bool data_timeout{};
  uint64_t launch_vf_begin{};
  uint64_t descriptor_cache_lines{}, valid_table_cache_lines{};
  uint64_t simt_input_cache_lines{}, row_cache_lines{};
  // Deterministic CPU producer: progress queries advance one copy chunk, while
  // the CPU's final ACK is deliberately withheld until three ACK queries.
  uint32_t ready_fault{}, ready_step{1}, ready_idle{2};
  bool ack_timeout{}, ack_error{}, queried_with_data_inflight{};
  bool hold_data_cq_for_ack{}, delay_progress_cq{}, ack_with_data_inflight{}, prefetched_during_vf{};
  bool delay_first_control_cq{};

  Fixture(uint32_t n, uint32_t bytes, uint32_t cores, uint32_t mode, uint32_t sgl,
          uint32_t jettys = kvaf::cpu_push::kJettyCount)
      : count(n), token(bytes), workers(cores), active(n), valid(n, 1), addresses(n),
        indices(n), offsets(n), rows(n), status(cores), profiles(cores), states(cores * 2),
        control_entities(cores * 2), data_entities(cores * 2), notified(cores),
        read_vf_begin(cores), read_overlap_begin(cores),
        scratch_cache_lines(cores), ack_reads(cores), ready_reads(cores),
        first_read_ready(cores), cpu_done(cores), payload_jettys(jettys) {
    fixture = this;
    aiv_model::payload_observer = [](const void* p, uint64_t bytes) { fixture->PayloadRead(p, bytes); };
    payload_read.resize(n);
    const uint64_t source_bytes = uint64_t(n) * bytes * 2;
    const uint64_t lane_staging = Align(uint64_t((n + cores - 1) / cores) * bytes);
    const uint64_t lane_descriptor = Align(64 + uint64_t((n + cores - 1) / cores) * 16);
    const auto staging_offset = Align(source_bytes);
    const auto descriptor_offset = staging_offset + cores * lane_staging;
    const auto control_offset = descriptor_offset + cores * lane_descriptor;
    remote.resize(control_offset + cores * 64 + 128);
    for (uint64_t i = 0; i < source_bytes; ++i) remote[i] = (i * 31 + i / 7) % 251;
    output.assign(uint64_t(n * 2 + 2) * bytes, 0xad);
    for (uint32_t i = 0; i < n; ++i) {
      addresses[i] = Address(remote.data()) + uint64_t(i) * bytes * 2;
      indices[i] = (n - i - 1) / 2; // Repeated sources, shuffled relative to output.
      offsets[i] = (i & 1) ? bytes : 0;
      rows[i] = 2 * (n - i - 1) + 1;
    }
    auto& r = args.request;
    r.address_table = Address(addresses.data()); r.valid_table = Address(valid.data());
    r.indices = Address(indices.data()); r.offsets = Address(offsets.data());
    r.output_indices = Address(rows.data()); r.miss_count = Address(&active);
    r.output = Address(output.data()); r.table_capacity = n; r.request_capacity = n;
    r.output_rows = n * 2 + 2; r.token_bytes = bytes; r.tokens_per_block = 2;
    r.block_count = cores; r.core_status = Address(status.data());
    r.queue_state = Address(states.data());
    args.mode = mode; args.sequence = 1; args.sgl_size = sgl;
    args.max_polls = mode == KVAF_SEQ_SCATTER && cores > 1 ? 100000 : 64;
    if (mode == KVAF_SEQ_SCATTER) args.reserved = kvaf::kScatterOptionsV1;
    args.source_base = Address(remote.data()); args.source_bytes = source_bytes;
    args.lane_descriptor_bytes = lane_descriptor; args.lane_staging_bytes = lane_staging;
    args.remote_staging = Address(remote.data()) + staging_offset;
    args.remote_descriptor = Address(remote.data()) + descriptor_offset;
    args.remote_control = Address(remote.data()) + control_offset;
    args.descriptor_offset = mode == KVAF_SEQ_SCATTER
        ? 192 + cores * kvaf::cpu_push::ReadyStride(jettys) : cores * kvaf::kGatherScratchBytes;
    args.staging_offset = Align(args.descriptor_offset + n * 8ULL);
    args.workspace_bytes = mode == KVAF_SEQ_SCATTER ?
        Align(args.staging_offset + n * uint64_t(bytes)) + sizeof(mailbox) + uint64_t(cores + 1) * 64 :
        args.descriptor_offset + cores * lane_descriptor + kGatherFailureLineBytes;
    // Match the cache-line alignment of real registered DDR/HBM allocations.
    workspace.resize(args.workspace_bytes);
    args.workspace = Address(workspace.data());
    for (uint32_t q = 0; q < cores * 2; ++q) {
      queues.push_back(std::make_unique<ModelQueue>());
      auto& m = *queues.back();
      auto& e = control_entities[q];
      e.magic = 0x4b564155;
      e.version = mode == KVAF_SEQ_GATHER ? KVAF_AIV_DIRECT_URMA_ENTITY_VERSION : 1;
      e.local_token_id = 1 + q;
      e.sq_va = Address(m.sq.data()); e.sq_db_va = Address(&m.db); e.sq_depth = 16; e.wqe_size = 64;
      e.cq_va = Address(m.cq); e.cq_db_va = Address(&m.cq_db); e.cq_depth = 2; e.cqe_size = 64;
      e.remote_token_id = 0xab100002 + q; e.remote_token_value = 0xabcd0003 + q;
      e.tp_id = 0x12ab0004 + q;
      for (uint32_t i = 0; i < 16; ++i) e.remote_eid[i] = q * 17 + i + 1;
      data_entities[q] = e;
    }
    args.workspace_entity = Address(control_entities.data());
    r.channel_entity = Address(data_entities.data());
    if (mode == KVAF_SEQ_SCATTER) {
      mailbox_memory.resize(args.staging_offset);
      mailbox.entity = control_entities[0];
      mailbox.entity.remote_host_ddr_address = Address(mailbox_memory.data());
      mailbox.entity.remote_host_ddr_size = mailbox_memory.size();
      mailbox.max_write_bytes = 65536;
      kvaf::PrepareScatterMailboxTemplates(&mailbox);
      r.channel_entity = Address(&mailbox);
      r.queue_state = Address(&mailbox.queue);
    }
  }
  uint64_t ReadyWord(uint32_t worker, uint32_t queue) const {
    return args.workspace + 192 + worker * kvaf::cpu_push::ReadyStride(payload_jettys) + queue * 8;
  }
  void CheckGuard() { assert(std::all_of(output.begin(), output.end(), [](uint8_t b) { return b == 0xad; })); }
  void ConsecutiveReadRows(bool segmented) {
    for (uint32_t i = 0; i < count; ++i) rows[i] = i + 1;
    if (!segmented) return;
    std::vector<uint32_t> starts;
    for (uint32_t core = 0; core < workers; ++core) {
      const uint32_t first = uint64_t(active) * core / workers;
      const uint32_t last = uint64_t(active) * (core + 1) / workers;
      for (uint32_t begin = first; begin + args.sgl_size <= last; begin += args.sgl_size)
        starts.push_back(begin);
    }
    for (std::size_t i = 0; i < starts.size(); ++i)
      for (uint32_t j = 0; j < args.sgl_size; ++j)
        rows[starts[i] + j] = starts[starts.size() - i - 1] + j + 1;
  }
  void DataQueueDepth(uint32_t depth) {
    for (uint32_t core = 0; core < workers; ++core) {
      auto& m = *queues[core * 2];
      m.sq.resize(depth * 16);
      data_entities[core * 2].sq_va = Address(m.sq.data());
      data_entities[core * 2].sq_depth = depth;
    }
  }
  void Poll(void* p) {
    std::lock_guard<std::mutex> lock(poll_mutex);
    for (uint32_t q = 0; q < workers * 2; ++q) {
      auto& m = *queues[q];
      if (Address(p) >= Address(m.sq.data()) && Address(p) < Address(m.sq.data()) + m.sq.size() * 4)
        ++m.sq_cache_lines;
      if (m.deferred_cq && m.release_vf != UINT64_MAX &&
          aiv_model::vf_calls >= m.release_vf && Address(p) == Address(m.cq[m.cq_pi % 2])) {
        m.cq[m.cq_pi % 2][0] = m.deferred_word;
        ++m.cq_pi; ++completions;
        m.deferred_cq = false;
        prefetched_during_vf = true;
      }
    }
    if (args.mode == KVAF_SEQ_GATHER) {
      const auto address = Address(p);
      if (address >= args.workspace && address < args.workspace + workers * uint64_t(kvaf::kGatherScratchBytes) &&
          (address - args.workspace) % kvaf::kGatherScratchBytes < 64)
        ++scratch_cache_lines[(address - args.workspace) / kvaf::kGatherScratchBytes];
      if (address >= args.workspace + args.descriptor_offset &&
          address < args.workspace + args.workspace_bytes) ++descriptor_cache_lines;
      // Ignore partial boundary lines which unrelated allocations can share.
      if (address >= Address(valid.data()) && address + 64 <= Address(valid.data()) + valid.size())
        ++valid_table_cache_lines;
      if ((address >= Address(addresses.data()) && address < Address(addresses.data()) + addresses.size() * 8) ||
          (address >= Address(indices.data()) && address < Address(indices.data()) + indices.size() * 4) ||
          (address >= Address(offsets.data()) && address < Address(offsets.data()) + offsets.size() * 4))
        ++simt_input_cache_lines;
      if (address >= Address(rows.data()) && address < Address(rows.data()) + rows.size() * 4)
        ++row_cache_lines;
    }
    const auto address = Address(p);
    const bool control_cq = address >= Address(queues[0]->cq) &&
                            address < Address(queues[0]->cq) + sizeof(queues[0]->cq);
    if (args.mode != KVAF_SEQ_SCATTER || push_done ||
        (!control_cq && (address < (args.workspace & ~uint64_t(63)) ||
                        address >= args.workspace + args.workspace_bytes))) return;
    auto* request = reinterpret_cast<kvaf::cpu_push::Request*>(mailbox_memory.data());
    const auto notify = aiv_model::AtomicLoadWord(Address(mailbox_memory.data()) + 64);
    if ((notify & ~kvaf::cpu_push::kProfileNotify) != args.sequence) return;
    const bool pipeline = kvaf::ScatterOptionEnabled(args.reserved, kvaf::kScatterPipeline);
    const bool head = (request->reserved & kvaf::cpu_push::kHeadStart) != 0;
    if (!pipeline) CheckGuard();
    if (timeout || (++push_polls < 4 && !head)) return;
    assert(request->magic == kvaf::cpu_push::kMagic && request->sequence == args.sequence);
    assert(request->count == uint32_t(active));
    if (!head) {
      const auto base = args.workspace + args.workspace_bytes - uint64_t(workers + 1) * 64;
      for (uint32_t core = 0; core < workers; ++core)
        assert(aiv_model::AtomicLoadWord(base + core * 64) == args.sequence);
    }
    const auto* src = reinterpret_cast<const uint64_t*>(mailbox_memory.data() + args.descriptor_offset);
    if (check_head_cq_overlap && control_cq && head && !saw_head_cq) {
      const auto row = uint32_t(request->reserved_words[0]);
      const auto* local = reinterpret_cast<const uint64_t*>(workspace.data() + args.descriptor_offset);
      saw_head_cq = true;
      built_suffix_before_head_cq = local[row] == addresses[indices[row]] + offsets[row];
    }
    if (head) {
      const auto cut = uint32_t(request->reserved_words[0]);
      if (head_parts.empty()) {
        for (uint32_t phase = 0; phase < 2; ++phase)
          kvaf::cpu_push::ForEachPipelineChunk(active, token, workers,
            [&](uint32_t worker, uint32_t chunk, kvaf::cpu_push::Range range) {
              for (uint32_t q = 0; q < payload_jettys; ++q) {
                const auto shard = kvaf::cpu_push::JettyRange(range, q, payload_jettys);
                const auto first = std::max(shard.begin, phase ? cut : 0U);
                const auto last = std::min(shard.end, phase ? uint32_t(active) : cut);
                if (first < last) head_parts.push_back({worker, chunk, q, {first, last},
                                                       phase != 0, last == shard.end});
              }
            });
      }
      const bool suffix = aiv_model::AtomicLoadWord(Address(mailbox_memory.data()) +
                            kvaf::cpu_push::kSuffixNotifyOffset) == args.sequence;
      if (push_step < head_parts.size()) {
        const auto& part = head_parts[push_step];
        if (part.suffix && !suffix) return;
        if (!part.suffix) head_started_early |= aiv_model::AtomicLoadWord(
            args.workspace + args.workspace_bytes - uint64_t(workers + 1) * 64) != args.sequence;
        for (auto row = part.range.begin; row < part.range.end; ++row)
          std::memcpy(workspace.data() + args.staging_offset + uint64_t(row) * token,
                      reinterpret_cast<void*>(src[row]), token);
        if (pipeline && part.ready) aiv_model::AtomicStoreWord(
            ReadyWord(part.worker, part.queue),
            kvaf::cpu_push::Progress(args.sequence, part.chunk + 1));
        ++push_step;
        return;
      }
      assert(suffix); // A complete prefix alone must never publish done.
      if (hold_done_until_scatter && read_rows < uint32_t(active)) return;
    } else if (pipeline && !remote_error && !future_done) {
      if (push_parts.empty()) kvaf::cpu_push::ForEachPipelineChunk(active, token, workers,
          [&](uint32_t worker, uint32_t chunk, kvaf::cpu_push::Range range) {
            push_parts.push_back({worker, chunk, range});
          });
      if (push_step < push_parts.size() * payload_jettys) {
        const auto jetty_count = payload_jettys;
        auto step = push_step;
        if (jetty_lookahead && step == jetty_count - 1) {
          // Jetty 0 delivers chunk 1 before Jetty 3 delivers chunk 0.
          step = jetty_count;
        } else if (jetty_lookahead && step == jetty_count) {
          copied_across_chunk = payload_read[kvaf::cpu_push::kChunkRows];
          if (!copied_across_chunk && ++lookahead_polls < 8) return;
          step = jetty_count - 1;
        }
        const auto& part = push_parts[step / jetty_count];
        const auto q = step % jetty_count;
        const auto shard = kvaf::cpu_push::JettyRange(part.range, q, jetty_count);
        for (auto row = shard.begin; row < shard.end; ++row)
          std::memcpy(workspace.data() + args.staging_offset + uint64_t(row) * token,
                      reinterpret_cast<void*>(src[row]), token);
        if (shard.begin < shard.end)
          aiv_model::AtomicStoreWord(ReadyWord(part.worker, q),
                                     kvaf::cpu_push::Progress(args.sequence, part.chunk + 1));
        ++push_step;
        return; // Delay other queues/chunks and final done until later polls.
      }
      if (hold_done_until_scatter && read_rows < uint32_t(active)) return;
    } else {
      for (uint32_t i = 0; i < uint32_t(active); ++i)
        std::memcpy(workspace.data() + args.staging_offset + uint64_t(i) * token,
                    reinterpret_cast<void*>(src[i]), token);
    }
    const uint64_t done = ((args.sequence + (future_done ? 1 : 0)) << 32) |
        (remote_error ? 5 : 1);
    push_done = true; ++push_requests;
    aiv_model::AtomicStoreWord(args.workspace + 128, done);
  }
  void PayloadRead(const void* p, uint64_t bytes) {
    if (!kvaf::ScatterOptionEnabled(args.reserved, kvaf::kScatterPipeline)) return;
    std::lock_guard<std::mutex> lock(poll_mutex);
    const auto offset = Address(p) - args.workspace - args.staging_offset;
    const auto begin = offset / token, end = (offset + bytes + token - 1) / token;
    assert(end <= uint32_t(active));
    for (uint32_t i = begin; i < end; ++i) {
      for (uint32_t worker = 0; worker < workers; ++worker) {
        const auto range = kvaf::cpu_push::WorkerRange(active, token, worker, workers);
        if (i < range.begin || i >= range.end) continue;
        const auto chunk = (i - range.begin) / kvaf::cpu_push::kChunkRows + 1;
        const auto part = kvaf::cpu_push::ChunkRange(range, chunk - 1);
        for (uint32_t q = 0; q < payload_jettys; ++q) {
          const auto progress = aiv_model::AtomicLoadWord(ReadyWord(worker, q));
          const bool ready = progress >> 32 == args.sequence && uint32_t(progress) >= chunk;
          const auto shard = kvaf::cpu_push::JettyRange(part, q, payload_jettys);
          if (i >= shard.begin && i < shard.end) assert(ready);
        }
      }
      if (jetty_lookahead) assert(!payload_read[i]);
      if (!payload_read[i]) { payload_read[i] = true; ++read_rows; }
    }
    copied_before_done |= !push_done;
  }
  uint32_t ChunkBytes(uint32_t worker) const {
    const auto rows = uint64_t(active) * (worker + 1) / workers - uint64_t(active) * worker / workers;
    return args.cooperative_chunks ? kvaf::GatherCooperativeChunkBytes(
        rows * token, args.cooperative_chunks, args.first_chunk_divisor) : args.pipeline_chunk_bytes;
  }
  void CheckDescriptor(uint32_t worker, uint32_t offset, uint32_t length) {
    assert(aiv_model::raw_copies.empty());  // Ready before the NIC reads HBM.
    const uint32_t first = uint64_t(active) * worker / workers;
    const uint32_t last = uint64_t(active) * (worker + 1) / workers;
    const auto* local = workspace.data() + args.descriptor_offset + worker * args.lane_descriptor_bytes;
    const auto* h = reinterpret_cast<const kvaf::peer::GatherDescriptorHeader*>(local);
    const bool head = args.head_start && !args.gather_probe && last - first > kvaf::kGatherHeadRows;
    assert(h->magic == ((args.first_chunk_divisor ? kvaf::kGatherConfiguredMagic :
        args.cooperative_chunks ? kvaf::kGatherCooperativeMagic : kvaf::peer::kGatherDescriptorMagic) |
        (head ? kvaf::kGatherHeadStartFlag : 0)) && h->sequence == args.sequence);
    assert(h->staging_address == args.remote_staging + worker * args.lane_staging_bytes);
    assert(h->span_count == last - first && h->total_bytes == (last - first) * token);
    assert(h->pipeline_chunk_bytes == ChunkBytes(worker) && h->span_bytes == token && h->ready_bytes == 0);
    const auto header_bytes = kvaf::GatherPrefixHeaderBytes(args.first_chunk_divisor != 0);
    if (args.first_chunk_divisor) {
      const auto* config = reinterpret_cast<const kvaf::AivGatherChunkConfig*>(local + sizeof(*h));
      assert(config->first_chunk_divisor == args.first_chunk_divisor &&
             config->tail_chunks == args.cooperative_chunks && !config->reserved);
    }
    const auto* spans = reinterpret_cast<const kvaf::peer::GatherSpan*>(local + header_bytes);
    const auto span_begin = offset ? (offset - header_bytes) / sizeof(*spans) : 0;
    const auto span_end = (offset + length - header_bytes) / sizeof(*spans);
    for (uint32_t i = first + span_begin; i < first + span_end; ++i) {
      const auto& span = spans[i - first];
      assert(span.address == addresses[indices[i]] + offsets[i]);
      assert(span.length == token && !span.reserved);
    }
    const auto bytes = header_bytes + (last - first) * sizeof(*spans);
    if (offset + length != bytes) return;
    const auto padded = Align(bytes);
    for (uint64_t i = bytes; i < padded; ++i) assert(local[i] == 0);
    for (uint64_t i = padded; i < args.lane_descriptor_bytes; ++i) assert(local[i] == 0xa7);
  }
  void AdvanceGather(uint32_t worker) {
    ++ready_reads[worker];
    auto* h = reinterpret_cast<kvaf::peer::GatherDescriptorHeader*>(
        args.remote_descriptor + worker * args.lane_descriptor_bytes);
    assert(h->sequence == args.sequence && h->pipeline_chunk_bytes == ChunkBytes(worker));
    if (!queues[worker * 2]->posted.empty()) queried_with_data_inflight = true;
    if (timeout || ready_reads[worker] <= ready_idle) return;
    const auto begin = h->ready_bytes;
    uint64_t end = begin;
    if (args.first_chunk_divisor) {
      for (uint32_t i = 0; i < kvaf::GatherProgressChunkCount(
           h->total_bytes, h->pipeline_chunk_bytes, args.first_chunk_divisor) && end == begin; ++i) {
        const auto boundary = kvaf::GatherProgressChunkEnd(
            h->total_bytes, h->pipeline_chunk_bytes, args.first_chunk_divisor, i);
        if (boundary > begin) end = boundary;
      }
    } else end = std::min<uint64_t>(h->total_bytes,
        begin + uint64_t(h->pipeline_chunk_bytes) * ready_step);
    const auto* spans = reinterpret_cast<const kvaf::peer::GatherSpan*>(
        reinterpret_cast<const uint8_t*>(h) + kvaf::GatherPrefixHeaderBytes(args.first_chunk_divisor != 0));
    for (auto offset = begin; offset < end;) {
      const auto index = offset / token, in_span = offset % token;
      const auto bytes = std::min<uint64_t>(token - in_span, end - offset);
      std::memcpy(reinterpret_cast<void*>(h->staging_address + offset),
                  reinterpret_cast<const void*>(spans[index].address + in_span), bytes);
      offset += bytes;
    }
    h->ready_bytes = end;
    // Faults 3/5 follow a real partial submission, exercising an unsignaled
    // data wave. Other malformed responses fail before any payload submission.
    if (ready_fault && ((ready_fault != 3 && ready_fault != 5) || first_read_ready[worker])) {
      if (ready_fault == 1) --h->sequence;
      if (ready_fault == 2) ++h->sequence;
      if (ready_fault == 3) h->ready_bytes = 0;
      if (ready_fault == 4) h->ready_bytes = uint64_t(h->total_bytes) + 64;
      if (ready_fault == 5) h->ready_bytes = kErrorBit;
      if (ready_fault == 6) h->ready_bytes = 1;
    }
  }
  void Doorbell(uint32_t value, uint32_t* p) {
    std::lock_guard<std::mutex> lock(poll_mutex);
    for (uint32_t q = 0; q < workers * 2; ++q) {
      auto& m = *queues[q];
      if (p == &m.cq_db) {
        assert(m.cq_completed < m.cq_pi);
        ++m.cq_completed;
        assert(value == (m.cq_completed & 0x003fffffU));
        m.cq_db = value; m.completed = m.pi; m.posted.clear();
        return;
      }
      if (p != &m.db) continue;
      const bool scatter = args.mode == KVAF_SEQ_SCATTER;
      if (scatter) assert(q == 0 && aiv_model::mte3.empty() && m.cq_pi == m.cq_db);
      const uint32_t worker = q / 2;
      const uint32_t depth = m.sq.size() / 16;
      // Already published headers/data must never be patched or overwritten
      // before the ordered tail CQ has retired their physical SQ wave.
      for (const auto& previous : m.posted)
        for (uint32_t i = 0; i < previous.blocks * 16; ++i)
          assert(m.sq[(previous.pi * 16 + i) % m.sq.size()] == previous.words[i]);
      if (!m.doorbells)
        m.first_db_vfs = aiv_model::vf_calls - (q % 2 ? launch_vf_begin : read_vf_begin[worker]);
      ++m.doorbells;
      const uint64_t end = m.pi + uint32_t(value - uint32_t(m.pi));
      std::vector<uint64_t> writes;
      auto word = [&](uint64_t base, uint32_t index) {
        return m.sq[((base * 16) + index) % m.sq.size()];
      };
      while (m.pi < end) {
        const auto header = word(m.pi, 0);
        assert((header >> 31) == (1U - ((m.pi / depth) & 1)));
        const auto op = (word(m.pi, 1) >> 8) & 255;
        const auto sges = word(m.pi, 2) >> 24;
        assert(sges >= 1 && sges <= KVAF_SEQ_MAX_SGES);
        const auto& entity = q % 2 ? control_entities[q] : data_entities[q];
        assert((word(m.pi, 2) & 0xffffffU) == (entity.tp_id & 0xffffffU));
        assert(word(m.pi, 3) == (entity.remote_token_id & 0xfffffU));
        assert(word(m.pi, 8) == entity.remote_token_value && word(m.pi, 9) == 0);
        for (uint32_t i = 0; i < 4; ++i) {
          uint32_t eid_word;
          std::memcpy(&eid_word, entity.remote_eid + i * 4, 4);
          assert(word(m.pi, 4 + i) == eid_word);
        }
        const uint32_t blocks = (48 + 16 * sges + 63) / 64;
        assert(m.pi + blocks - m.completed <= depth);
        assert(m.posted.size() < depth / 4);
        ModelQueue::PostedWqe snapshot{m.pi, blocks};
        for (uint32_t i = 0; i < blocks * 16; ++i) snapshot.words[i] = word(m.pi, i);
        m.posted.push_back(snapshot);
        if (args.profile) {
          // Observe the production record while nested Gather/Queue calls are
          // still active. Early stamps must already live in this core's GM
          // record, not in a local aggregate copied back only at kernel exit.
          const auto& p = profiles[worker];
          const uint64_t reached = op == kWrite ?
              0x3 | (p.descriptor_done_cycle ? 0x4 : 0) | (p.notify_done_cycle ? 0x8 : 0) : args.pipeline_chunk_bytes ?
              (p.read_done_cycle ? 0x2f : 0xf) : !(q % 2) ? 0x1f : 0xf;
          assert(p.magic == 0 && p.sequence == args.sequence);
          assert(p.valid_mask == reached);
          assert(p.kernel_start_cycle && p.input_done_cycle);
          assert(p.kernel_start_cycle <= p.input_done_cycle);
          if (p.descriptor_done_cycle) assert(p.input_done_cycle <= p.descriptor_done_cycle);
          if (p.notify_done_cycle) assert(p.input_done_cycle <= p.notify_done_cycle);
          if (reached == 0x1f) assert(p.ack_done_cycle >= p.notify_done_cycle);
        }
        uint64_t remote_address = uint64_t(word(m.pi, 10)) | (uint64_t(word(m.pi, 11)) << 32);
        if (q % 2 && op == kWrite) writes.push_back(remote_address);
        const auto descriptor = args.remote_descriptor + worker * args.lane_descriptor_bytes;
        if (q % 2 && op == kWrite && remote_address >= descriptor &&
            remote_address < descriptor + args.lane_descriptor_bytes)
          CheckDescriptor(worker, remote_address - descriptor, word(m.pi, 12));
        if (q % 2 && op == kRead && args.pipeline_chunk_bytes &&
            remote_address == args.remote_descriptor + worker * args.lane_descriptor_bytes + 8) {
          assert(sges == 1 && word(m.pi, 12) == 40);
          AdvanceGather(worker);
        }
        if (q % 2 && op == kRead && remote_address == args.remote_control + worker * 64 + 8) {
          ++ack_reads[worker];
          if (!queues[worker * 2]->posted.empty()) ack_with_data_inflight = true;
          const bool complete = ack_reads[worker] == 3;
          if (!timeout && !ack_timeout && complete) {
            auto* c = reinterpret_cast<kvaf::peer::GatherControl*>(args.remote_control) + worker;
            assert(c->notify == args.sequence);
            const auto* h = reinterpret_cast<const kvaf::peer::GatherDescriptorHeader*>(c->command);
            assert(h->pipeline_chunk_bytes == ChunkBytes(worker) && h->sequence == args.sequence);
            if (!args.pipeline_chunk_bytes) {
              kvaf::peer::CpuGatherExecutor cpu(remote.data(), Address(remote.data()), 2,
                  256U * 1024U, kvaf::peer::GatherWaitMode::kPassive, nullptr, 0U, false, 0U,
                  kvaf::peer::GatherReadMode::kAiv);
              assert(cpu.PrepareDirect(remote.size(), c->command, args.sequence, count, c));
              cpu.Copy();
              if (!args.prepare_ahead) {
                read_vf_begin[worker] = aiv_model::vf_calls;
                read_overlap_begin[worker] = aiv_model::vf_with_pending_mte3;
              }
            } else {
              assert(h->ready_bytes == h->total_bytes);
              assert(!queues[worker * 2]->posted.empty());
              auto& data = *queues[worker * 2];
              if (data.deferred_cq && data.release_vf == UINT64_MAX) {
                data.cq[data.cq_pi % 2][0] = data.deferred_word;
                ++data.cq_pi; ++completions;
                data.deferred_cq = false;
              }
            }
            c->ack = args.sequence | ((remote_error || ack_error) ? kErrorBit : 0);
            cpu_done[worker] = true;
          }
        }
        if (!scatter && !(q % 2)) {
          assert(op == kRead);
          if (args.pipeline_chunk_bytes) {
            const auto* h = reinterpret_cast<const kvaf::peer::GatherDescriptorHeader*>(
                args.remote_descriptor + worker * args.lane_descriptor_bytes);
            uint64_t bytes = 0;
            for (uint32_t i = 0; i < sges; ++i) bytes += word(m.pi, 12 + i * 4);
            assert(remote_address >= h->staging_address);
            assert(remote_address + bytes <= h->staging_address + h->ready_bytes);
            if (!first_read_ready[worker]) first_read_ready[worker] = h->ready_bytes;
            assert(!cpu_done[worker] && !ack_reads[worker]);
          } else {
            assert(cpu_done[worker] && ack_reads[worker] >= 3);
          }
          if (args.coalesce_sges) assert(sges == 1);
          ++data_reads; max_sges = std::max(max_sges, sges);
        }
        for (uint32_t i = 0; i < sges; ++i) {
          const auto bytes = word(m.pi, 12 + i * 4);
          assert(word(m.pi, 13 + i * 4) == entity.local_token_id);
          const auto local = uint64_t(word(m.pi, 14 + i * 4)) | (uint64_t(word(m.pi, 15 + i * 4)) << 32);
          if (scatter) {
            assert(op == kWrite && sges == 1 && bytes <= mailbox.max_write_bytes);
            assert(word(m.pi, 3) == (mailbox.entity.remote_token_id & 0xfffffU));
            assert(word(m.pi, 13) == mailbox.entity.local_token_id);
            const auto offset = remote_address - Address(mailbox_memory.data());
            assert(offset + bytes <= mailbox_memory.size());
            assert(local == args.workspace + offset);
            assert((offset < 64 && offset + bytes <= 64) ||
                   (offset >= args.descriptor_offset && offset + bytes <= args.descriptor_offset + active * 8) ||
                   ((offset == 64 || offset == kvaf::cpu_push::kSuffixNotifyOffset) && bytes == 8));
            if (offset == 64 || offset == kvaf::cpu_push::kSuffixNotifyOffset) {
              // Commit cannot precede any header/list placement. Verify exact
              // fresh contents, including on same-sized consecutive calls.
              assert(((header >> 16) & 3) == 2);
              assert(!std::memcmp(mailbox_memory.data(), workspace.data(), 64));
              const auto* request = reinterpret_cast<const kvaf::cpu_push::Request*>(mailbox_memory.data());
              const auto rows = offset == 64 && (request->reserved & kvaf::cpu_push::kHeadStart) ?
                                  request->reserved_words[0] : uint64_t(active);
              assert(!std::memcmp(mailbox_memory.data() + args.descriptor_offset,
                                  workspace.data() + args.descriptor_offset, rows * 8));
              aiv_model::AtomicStoreWord(remote_address, aiv_model::AtomicLoadWord(local));
            } else {
              const auto* request = reinterpret_cast<const kvaf::cpu_push::Request*>(mailbox_memory.data());
              const bool suffix = (request->reserved & kvaf::cpu_push::kHeadStart) &&
                  offset >= args.descriptor_offset + request->reserved_words[0] * 8;
              if (suffix) assert(aiv_model::AtomicLoadWord(Address(mailbox_memory.data()) + 72) != args.sequence);
              else assert((aiv_model::AtomicLoadWord(Address(mailbox_memory.data()) + 64) &
                            ~kvaf::cpu_push::kProfileNotify) != args.sequence);
              std::memcpy(reinterpret_cast<void*>(remote_address), reinterpret_cast<void*>(local), bytes);
            }
          }
          else if (op == kWrite) std::memcpy(reinterpret_cast<void*>(remote_address), reinterpret_cast<void*>(local), bytes);
          else std::memcpy(reinterpret_cast<void*>(local), reinterpret_cast<void*>(remote_address), bytes);
          remote_address += bytes;
        }
        if (!scatter && q % 2 && op == kWrite) {
          auto* c = reinterpret_cast<kvaf::peer::GatherControl*>(args.remote_control) + worker;
          if (c->notify == args.sequence && notified[worker] != args.sequence) {
            notified[worker] = args.sequence;
            c->ack = ~args.sequence;
            // Even a tempting ready prefix must not bypass the final ACK.
            reinterpret_cast<kvaf::peer::GatherDescriptorHeader*>(c->command)->ready_bytes = 0;
            read_vf_begin[worker] = aiv_model::vf_calls;
            read_overlap_begin[worker] = aiv_model::vf_with_pending_mte3;
          }
        }
        if (header & (1U << 21)) {
          assert(((header >> 16) & 3) == 2);
          assert(m.pi + blocks == end);
          if (!(data_timeout && !(q % 2)) && m.cq_pi != m.drop_cq_at) {
            const auto completion_word = ((1U - ((m.cq_pi / 2) & 1)) << 2) |
                ((cq_error || m.cq_pi == m.fail_cq_at || (data_cq_error && !(q % 2))) ? 1U << 24 : 0);
            const auto* descriptor = reinterpret_cast<const kvaf::peer::GatherDescriptorHeader*>(
                args.remote_descriptor + worker * args.lane_descriptor_bytes);
            const auto progress_end = Address(descriptor) + 48;
            const bool defer_progress = delay_progress_cq && q % 2 && op == kRead &&
                first_read_ready[worker] && remote_address == progress_end;
            const bool defer_initial = delay_first_control_cq && q % 2 && op == kRead &&
                (args.pipeline_chunk_bytes ? ready_reads[worker] : ack_reads[worker]) == 1 &&
                (remote_address == progress_end || remote_address == args.remote_control + worker * 64 + 16);
            if ((hold_data_cq_for_ack && !(q % 2) && !cpu_done[worker]) || defer_progress || defer_initial) {
              assert(!m.deferred_cq);
              m.deferred_cq = true;
              m.deferred_word = completion_word;
              m.release_vf = defer_progress || defer_initial ? aiv_model::vf_calls + 1 : UINT64_MAX;
            } else {
              m.cq[m.cq_pi % 2][0] = completion_word;
              ++m.cq_pi; ++completions;
            }
          }
        } else {
          assert(((header >> 16) & 3) == 1);
        }
        m.pi += blocks;
      }
      assert(m.pi == end); m.db = value;
      if (!writes.empty()) m.write_batches.push_back(std::move(writes));
      return;
    }
    assert(false && "unknown doorbell");
  }
  void SetModelInputs() {
    aiv_model::mte2_source_begin = args.workspace + args.staging_offset;
    aiv_model::mte2_source_end = aiv_model::mte2_source_begin +
        uint64_t(std::max(active, 0)) * token;
    // Exact active prefixes: invalid capacity suffixes cannot be DMA-read.
    const auto prefix = uint64_t(std::max(active, 0)) * 4;
    aiv_model::metadata_sources = {
        {args.request.indices, args.request.indices + prefix},
        {args.request.offsets, args.request.offsets + prefix},
        {args.request.output_indices, args.request.output_indices + prefix},
        {args.request.address_table, args.request.address_table + uint64_t(args.request.table_capacity) * 8},
        {args.request.valid_table, args.request.valid_table + args.request.table_capacity}};
    aiv_model::metadata_sources.push_back({Address(mailbox.write_templates),
        Address(mailbox.write_templates) + sizeof(mailbox.write_templates)});
    aiv_model::descriptor_begin = args.workspace + args.descriptor_offset;
    aiv_model::descriptor_end = aiv_model::descriptor_begin + prefix * 2;
  }
  void ClearModelInputs() {
    aiv_model::metadata_sources.clear();
    aiv_model::descriptor_begin = aiv_model::descriptor_end = 0;
    aiv_model::mte2_source_begin = aiv_model::mte2_source_end = 0;
  }
  void Run(bool success = true, bool allow_partial = false, bool graph_replay = false) {
    auto launch = args;
    if (graph_replay) launch.sequence = 0;
    const auto cycles = aiv_model::cycle;
    const auto reads = aiv_model::mte2_copies, writes = aiv_model::mte3_copies;
    const auto payload_cache_lines = aiv_model::payload_cache_lines;
    const auto old_row_cache_lines = row_cache_lines;
    if (args.mode == KVAF_SEQ_GATHER)
      std::fill(workspace.begin() + args.descriptor_offset,
                workspace.end() - kGatherFailureLineBytes, 0xa7);
    expected = output;
    if (success && active >= 0) {
      for (uint32_t core = 0; core < workers; ++core) {
        const uint32_t first = uint64_t(active) * core / workers;
        uint32_t last = uint64_t(active) * (core + 1) / workers;
        if (args.gather_probe == KVAF_GATHER_PROBE_FIRST_READ)
          last = std::min(last, first + 128 * args.sgl_size);
        else if (args.gather_probe) last = first;
        for (uint32_t i = first; i < last; ++i)
          std::memcpy(expected.data() + uint64_t(rows[i]) * token,
                      reinterpret_cast<void*>(addresses[indices[i]] + offsets[i]), token);
      }
    }
    auto run_core = [&](uint32_t core) {
      aiv_model::core = core;
      if (args.mode == KVAF_SEQ_SCATTER) {
        std::memset(aiv_model::ub, 0xe9, sizeof(aiv_model::ub));
        SetModelInputs();
      } else {
        launch_vf_begin = aiv_model::vf_calls;
      }
      Launch(launch);
      assert(status[core].magic == KVAF_SEQ_STATUS_MAGIC);
      assert(status[core].sequence == args.sequence);
      if (success) {
        if (status[core].result != (args.gather_probe ? KVAF_SEQ_PROBE_COMPLETE : KVAF_SEQ_OK))
          std::cerr << "kernel failure mode=" << args.mode
              << " requests=" << active << " token=" << token << " sgl=" << args.sgl_size
              << " core=" << core << " result=" << status[core].result
              << " ready_queries=" << ready_reads[core] << " ack_queries=" << ack_reads[core]
              << " delayed_progress=" << delay_progress_cq << '\n';
        assert(status[core].result == (args.gather_probe ? KVAF_SEQ_PROBE_COMPLETE : KVAF_SEQ_OK));
        if (args.gather_probe)
          assert(status[core].phase == KVAF_GATHER_AFTER_ACK + args.gather_probe - 1);
      } else assert(status[core].result != KVAF_SEQ_OK);
      assert(aiv_model::raw_copies.empty());
      for (const auto& source : model_events)
        for (const auto& direction : source)
          for (bool pending : direction) assert(!pending);
      assert(aiv_model::mte2.empty() && aiv_model::mte3.empty());
      if (args.mode == KVAF_SEQ_SCATTER) {
        assert(std::all_of(aiv_model::ub + kTileBufferBytes, aiv_model::ub + sizeof(aiv_model::ub),
                           [](uint8_t byte) { return byte == 0xe9; }));
        ClearModelInputs();
      }
    };
    if (args.mode == KVAF_SEQ_SCATTER && workers > 1) {
      // Actual concurrent builders: core 0 may only notify after every worker
      // has completed its disjoint descriptor DMA and published this sequence.
      std::vector<std::thread> threads;
      for (uint32_t core = 0; core < workers; ++core) threads.emplace_back(run_core, core);
      for (auto& thread : threads) thread.join();
    } else {
      for (uint32_t core = 0; core < workers; ++core) run_core(core);
    }
    if (args.mode == KVAF_SEQ_GATHER) {
      // Gather DMAs WQE banks through the raw MTE3 primitive, never payload
      // through the public GM/UB copy helpers used by scatter.
      assert(aiv_model::mte2_copies == reads && aiv_model::mte3_copies == writes);
      assert(!push_requests);
      assert(!descriptor_cache_lines && !valid_table_cache_lines);
      assert(!simt_input_cache_lines);
      if (uint64_t(token) * args.sgl_size <= 65536)
        assert(row_cache_lines == old_row_cache_lines);
    } else assert(aiv_model::payload_cache_lines == payload_cache_lines);
    if (success) {
      assert(output == expected);
    }
    else if (!allow_partial) CheckGuard();
    if (!args.profile) assert(aiv_model::cycle == cycles);
  }
  void EnableProfile() { args.profile = Address(profiles.data()); }
  void CheckProfiles() {
    for (uint32_t core = 0; core < workers; ++core) {
      const auto& p = profiles[core];
      assert(p.magic == KVAF_GATHER_PROFILE_MAGIC && p.sequence == args.sequence);
      assert(p.result == KVAF_SEQ_OK && p.valid_mask == KVAF_GATHER_PROFILE_ALL_EVENTS);
      const uint64_t boundaries[] = {p.kernel_start_cycle, p.input_done_cycle,
          std::min(p.descriptor_done_cycle, p.notify_done_cycle),
          std::max(p.descriptor_done_cycle, p.notify_done_cycle),
          p.pipeline_chunk_bytes ? std::max(p.descriptor_done_cycle, p.notify_done_cycle) : p.ack_done_cycle,
          p.read_done_cycle, p.kernel_finish_cycle};
      assert(boundaries[0] && std::is_sorted(std::begin(boundaries), std::end(boundaries)));
      const auto rows = uint64_t(active) * (core + 1) / workers - uint64_t(active) * core / workers;
      assert(p.requests == rows && p.data_wrs == status[core].data_wrs);
      assert(p.prepare_ahead == (rows ? args.prepare_ahead : 0));
      assert(p.cooperative_chunks == (rows ? args.cooperative_chunks : 0));
      if (!rows) {
        assert(p.input_done_cycle == p.read_done_cycle);
        assert(!p.data_wrs && !p.ack_queries && !p.data_wqebbs && !p.data_doorbells);
        assert(!p.data_cq_wait_cycles && !p.read_build_cycles);
      } else {
        assert(p.ack_queries == 3 && p.data_wqebbs >= p.data_wrs);
        assert(p.data_doorbells && p.data_cq_wait_cycles && p.read_build_cycles);
        if (args.pipeline_chunk_bytes) {
          assert(p.pipeline_chunk_bytes == ChunkBytes(core));
          assert(p.ready_queries == ready_reads[core] && p.ready_wait_cycles);
          assert(p.notify_done_cycle < p.first_ready_cycle && p.first_ready_cycle < p.first_read_submit_cycle);
          assert(p.first_read_ready_bytes == first_read_ready[core]);
          assert(p.first_read_submit_cycle < p.ack_done_cycle && p.ack_done_cycle < p.read_done_cycle);
          assert(p.ack_done_cycle < p.kernel_finish_cycle);
        } else if (!args.prepare_ahead) {
          assert(p.data_cq_wait_cycles + p.read_build_cycles <= p.read_done_cycle - p.ack_done_cycle);
        }
      }
    }
  }
  void Next(uint32_t n) {
    ++args.sequence; active = n;
    std::fill(output.begin(), output.end(), 0xad);
    std::fill(cpu_done.begin(), cpu_done.end(), false);
    std::fill(ack_reads.begin(), ack_reads.end(), 0);
    std::fill(ready_reads.begin(), ready_reads.end(), 0);
    std::fill(first_read_ready.begin(), first_read_ready.end(), 0);
    push_done = false; push_polls = 0;
    push_parts.clear(); head_parts.clear(); push_step = read_rows = 0; copied_before_done = false;
    lookahead_polls = 0; copied_across_chunk = false;
    head_started_early = false;
    saw_head_cq = built_suffix_before_head_cq = false;
    std::fill(payload_read.begin(), payload_read.end(), false);
    // Keep old notify/done/ACK and persistent PI/CI to exercise sequence isolation.
    for (uint64_t i = 0; i < args.source_bytes; ++i) remote[i] ^= 0x35;
    std::reverse(indices.begin(), indices.end());
  }
};
}
namespace aiv_model {
void Poll(void* p) {
  // Check completion at status publication, before the entry's final PIPE_ALL
  // barrier could hide an early-success bug in the scatter drain.
  if (fixture->args.mode == KVAF_SEQ_SCATTER) {
    const auto& status = fixture->status[core];
    const auto line = Address(&status) & ~uint64_t(63);
    if (Address(p) == line && status.phase == KVAF_SEQ_COMPLETE)
      assert(mte2.empty() && mte3.empty());
  }
  fixture->Poll(p);
}
void Doorbell(uint32_t value, uint32_t* p) { fixture->Doorbell(value, p); }
}
int main() {
  {
    using namespace kvaf::cpu_push;
    const auto waves = InterleavedGatherWaves(8192, 656, 4, 1024);
    assert(!waves.empty());
    // Each Jetty starts with a shard from a different AIV core.
    const std::array<uint32_t, 4> first{1024, 2304, 4608, 6912};
    for (std::size_t q = 0; q < first.size(); ++q) {
      assert(waves.front()[q].begin == first[q]);
      assert(waves.front()[q].end == first[q] + 256);
    }
    std::vector<bool> covered(8192, false);
    std::fill_n(covered.begin(), 1024, true);
    std::array<std::array<uint32_t, kJettyCount>, 4> next_chunk{};
    next_chunk[0].fill(1);  // Lane 0's first chunk was sent in the head.
    for (const auto& wave : waves) {
      for (std::size_t q = 0; q < wave.size(); ++q) {
        const auto rows = wave[q];
        if (rows.begin == rows.end) continue;
        const auto lane = rows.begin / 2048U;
        const auto chunk = ChunkRange(WorkerRange(8192, 656, lane, 4), next_chunk[lane][q]++);
        const auto shard = JettyRange(chunk, q);
        assert(rows.begin == shard.begin && rows.end == shard.end);
        for (auto row = rows.begin; row < rows.end; ++row) {
          assert(!covered[row]);
          covered[row] = true;
        }
      }
    }
    assert(std::all_of(covered.begin(), covered.end(), [](bool seen) { return seen; }));
    assert(InterleavedGatherWaves(8200, 656, 4, 1024).empty());
  }
  {
    // Scatter gathers packed rows into a separate MR. In a short batch,
    // cache-line rounding must leave the bytes past its tail untouched.
    alignas(64) uint8_t staging[256];
    uint8_t source[16];
    for (uint32_t i = 0; i < sizeof(source); ++i) source[i] = i;
    std::memset(staging, 0xad, sizeof(staging));
    uint64_t addresses[] = {Address(source + 3), Address(source + 6), Address(source + 3)};
    kvaf::peer::CpuPushGatherExecutor executor(source, Address(source), 4, 1,
                                           kvaf::peer::GatherWaitMode::kActive);
    assert(executor.PrepareFixed(staging, addresses, 3, 3, sizeof(source)) == 4);
    executor.Copy();
    const uint8_t expected[] = {3, 4, 5, 6, 7, 8, 3, 4, 5};
    assert(!std::memcmp(staging, expected, sizeof(expected)));
    assert(std::all_of(staging + sizeof(expected), staging + sizeof(staging),
                       [](uint8_t byte) { return byte == 0xad; }));

    // Reuse the pool with fewer participants, then include all helpers again.
    std::memset(staging, 0xad, sizeof(staging));
    assert(executor.PrepareFixed(staging, addresses, 1, 2, sizeof(source)) == 2);
    executor.Copy();
    assert(!std::memcmp(staging, source + 3, 2));
    assert(staging[2] == 0xad);

    // Place the invalid source in a helper's cache-line slice.
    uint64_t repeated[13];
    std::fill_n(repeated, 13, Address(source));
    repeated[4] = Address(source + 1);
    assert(executor.PrepareFixed(staging, repeated, 8, sizeof(source), sizeof(source)) == 4);
    try {
      executor.Copy();
      assert(false && "invalid fixed source was accepted");
    } catch (const std::invalid_argument&) {
      assert(std::all_of(staging + 64, staging + sizeof(staging),
                         [](uint8_t byte) { return byte == 0xad; }));
    }
    repeated[4] = Address(source);
    assert(executor.PrepareFixed(staging, repeated, 8, sizeof(source), sizeof(source)) == 4);
    executor.Copy();
    for (uint32_t i = 0; i < 8; ++i)
      assert(!std::memcmp(staging + i * sizeof(source), source, sizeof(source)));

    // A prefix callback may submit DMA while helpers are copying the tail.
    std::memset(staging, 0xad, sizeof(staging));
    using kvaf::cpu_push::GatherWave;
    using kvaf::cpu_push::Range;
    const std::vector<GatherWave> waves{
        GatherWave{Range{0, 4}}, GatherWave{Range{4, 8}},
        GatherWave{Range{12, 13}, Range{8, 12}}};
    std::vector<std::size_t> ready;
    alignas(8) uint64_t suffix_sequence = 0;
    const kvaf::peer::CpuPushGatherExecutor::FixedSuffix suffix{
        &suffix_sequence, 1, nullptr, std::chrono::seconds(1), 2};
    std::fill(repeated + 8, repeated + 13, Address(source + 1));
    assert(executor.PrepareFixed(staging, repeated, 13, sizeof(source), sizeof(source), waves,
                                 &suffix) == 4);
    executor.Copy([&](std::size_t completed) {
      ready.push_back(completed);
      const auto rows = completed == 3U ? 13U : completed * 4U;
      for (uint32_t i = 0; i < rows; ++i)
        assert(!std::memcmp(staging + i * sizeof(source), source, sizeof(source)));
      if (completed == 2U) {
        // No worker may consume these descriptors until their sequence is visible.
        std::fill(repeated + 8, repeated + 13, Address(source));
        __atomic_store_n(&suffix_sequence, suffix.sequence, __ATOMIC_RELEASE);
      }
      return true;
    });
    assert((ready == std::vector<std::size_t>{1, 2, 3}));
    assert(std::all_of(staging + 13 * sizeof(source), staging + sizeof(staging),
                       [](uint8_t byte) { return byte == 0xad; }));

    // The coordinator can publish one shard from a wave before another
    // shard from that same wave is copied. With one worker this is deterministic.
    kvaf::peer::CpuPushGatherExecutor shard_executor(source, Address(source), 1, 1);
    const std::vector<GatherWave> one_wave{GatherWave{Range{4, 8}, Range{0, 4}}};
    std::memset(staging, 0xad, sizeof(staging));
    assert(shard_executor.PrepareFixed(staging, repeated, 8, sizeof(source), sizeof(source),
                                       one_wave, nullptr, 0) == 1);
    bool first_shard_seen = false;
    shard_executor.Copy({}, [&] {
      if (!first_shard_seen && shard_executor.ShardReady(0, 0)) {
        assert(!shard_executor.ShardReady(0, 1));
        assert(staging[0] == 0xad);
        assert(!std::memcmp(staging + 4 * sizeof(source), source, sizeof(source)));
        first_shard_seen = true;
      }
      return true;
    });
    assert(first_shard_seen && shard_executor.ShardReady(0, 1));

    // Fixed Jetty groups must handle an empty shard and a short last slice.
    using kvaf::cpu_push::kJettyCount;
    const std::vector<GatherWave> jetty_waves{
        GatherWave{Range{0, 4}, Range{4, 8}},
        GatherWave{Range{8, 12}, Range{}, Range{12, 13}}};
    kvaf::peer::CpuPushGatherExecutor jetty_executor(source, Address(source), 9, 1);
    std::memset(staging, 0xad, sizeof(staging));
    assert(jetty_executor.PrepareFixed(staging, repeated, 13, sizeof(source), sizeof(source),
                                      jetty_waves, nullptr, 0, true) == 9);
    assert(jetty_executor.UsesJettySupply());
    jetty_executor.Copy({}, [] { return true; });
    for (std::size_t w = 0; w < jetty_waves.size(); ++w)
      for (std::size_t q = 0; q < kJettyCount; ++q)
        assert(jetty_executor.ShardReady(w, q) == (jetty_waves[w][q].begin < jetty_waves[w][q].end));
    for (uint32_t i = 0; i < 13; ++i)
      assert(!std::memcmp(staging + i * sizeof(source), source, sizeof(source)));
    assert(staging[13 * sizeof(source)] == 0xad);

    kvaf::peer::CpuPushGatherExecutor small_pool(source, Address(source), 3, 1);
    std::memset(staging, 0xad, sizeof(staging));
    assert(small_pool.PrepareFixed(staging, repeated, 13, sizeof(source), sizeof(source),
                                   jetty_waves, nullptr, 0, true) == 3);
    assert(!small_pool.UsesJettySupply());
    small_pool.Copy({}, [] { return true; });
    for (uint32_t i = 0; i < 13; ++i)
      assert(!std::memcmp(staging + i * sizeof(source), source, sizeof(source)));
    assert(staging[13 * sizeof(source)] == 0xad);

    // Reuse the pool with a wider schedule and exercise the last progress
    // word in more than one wave.
    auto wide_waves = jetty_waves;
    const auto jettys = kvaf::cpu_push::kMaxJettyCount;
    wide_waves[0].back() = std::exchange(wide_waves[0][1], Range{});
    wide_waves[1].back() = std::exchange(wide_waves[1][2], Range{});
    std::memset(staging, 0xad, sizeof(staging));
    assert(small_pool.PrepareFixed(staging, repeated, 13, sizeof(source), sizeof(source),
                                   wide_waves, nullptr, 0, true, jettys) == 3);
    small_pool.Copy({}, [] { return true; });
    assert(small_pool.ShardReady(0, jettys - 1) && small_pool.ShardReady(1, jettys - 1));
    for (uint32_t i = 0; i < 13; ++i)
      assert(!std::memcmp(staging + i * sizeof(source), source, sizeof(source)));

    // In multi-worker mode an invalid contributor must keep its shard from
    // being submitted even after all the other contributors complete.
    repeated[4] = Address(source + 1);
    assert(executor.PrepareFixed(staging, repeated, 8, sizeof(source), sizeof(source),
                                 one_wave, nullptr, 0) == 4);
    try {
      executor.Copy({}, [&] { assert(!executor.ShardReady(0, 0)); return true; });
      assert(false && "invalid gather shard was accepted");
    } catch (const std::invalid_argument&) {
      assert(!executor.ShardReady(0, 0));
    }
    repeated[4] = Address(source);

    repeated[12] = Address(source + 1);
    const std::vector<GatherWave> contiguous{GatherWave{Range{0, 8}}, GatherWave{Range{8, 13}}};
    assert(executor.PrepareFixed(staging, repeated, 13, sizeof(source), sizeof(source), contiguous) == 4);
    try {
      executor.Copy([](std::size_t completed) { assert(completed == 1U); return true; });
      assert(false && "invalid fixed chunk was accepted");
    } catch (const std::invalid_argument&) {
    }
  }
  const auto& metadata = KvafGatherBatchGetAivKernelV13_kernel_type_section.value;
  assert(metadata.type == F_TYPE_KTYPE && metadata.bytes == sizeof(unsigned int) && metadata.kind == K_TYPE_AIV);
  // Stage 1: WQEs precede the final ACK, but no payload READ does. Stage 2's
  // prefix gate must also submit a short ready slice of a 128-WR UB bank.
  for (uint32_t chunk : {0U, 64U, 4096U, 131072U})
    for (uint32_t depth : {16U, 32768U}) {
      Fixture f(1541, 656, 3, KVAF_SEQ_GATHER, 6);
      f.args.prepare_ahead = 1; f.args.pipeline_chunk_bytes = chunk;
      f.delay_first_control_cq = true;
      f.args.max_polls = 8192; f.DataQueueDepth(depth); f.EnableProfile();
      f.Run(); f.CheckProfiles(); assert(f.prefetched_during_vf);
      for (uint32_t core = 0; core < f.workers; ++core) {
        const auto& p = f.profiles[core];
        assert(p.prepare_ahead && p.prepare_ahead_wrs && p.prepare_ahead_cycles);
        assert(p.read_vf_calls == (depth == 16 ? (p.data_wrs + 3) / 4 : (p.data_wrs + 127) / 128));
        if (chunk && chunk < 131072) assert(p.first_read_ready_bytes < 128U * 6U * 656U);
      }
      f.Next(137); f.Run(); f.CheckProfiles();
      f.Next(0); f.Run(); f.CheckProfiles();
    }
  for (uint32_t failure = 0; failure < 5; ++failure) {
    Fixture f(1541, 656, 1, KVAF_SEQ_GATHER, 6);
    f.args.prepare_ahead = 1; f.DataQueueDepth(32768);
    f.timeout = failure == 0; f.ack_error = failure == 1;
    f.data_timeout = failure == 2; f.data_cq_error = failure == 3;
    if (failure == 4) f.queues[1]->fail_cq_at = 1;
    f.Run(false, failure == 2 || failure == 3);
    assert(f.states[0].poisoned && f.states[1].poisoned);
  }
  for (uint32_t chunks : {2U, 4U, 8U, 16U, 32U})
    for (uint32_t token : {656U, 4096U})
      for (uint32_t depth : {16U, 32768U}) {
        Fixture f(1541, token, 3, KVAF_SEQ_GATHER, 6);
        f.args.prepare_ahead = 1; f.args.cooperative_chunks = chunks;
        f.args.pipeline_chunk_bytes = 131072; f.DataQueueDepth(depth); f.EnableProfile();
        f.hold_data_cq_for_ack = depth == 32768;
        f.Run(); f.CheckProfiles();
        for (uint32_t core = 0; core < f.workers; ++core) {
          const auto& p = f.profiles[core];
          assert(p.cooperative_chunks == chunks);
          assert(p.first_read_ready_bytes < p.requests * token);
          assert(p.read_vf_calls == (depth == 16 ? (p.data_wrs + 3) / 4 : (p.data_wrs + 127) / 128));
        }
        f.Next(1); f.Run(); f.CheckProfiles();  // Empty lanes and a sub-WR final prefix.
      }
  // Fine cooperative prefixes retain six prepared banks for the benchmark's
  // 683 logical WRs per lane; prefix boundaries do not add data CQ drains.
  for (uint32_t chunks : {16U, 32U})
    for (uint32_t token : {656U, 4096U}) {
      Fixture f(8192, token, 2, KVAF_SEQ_GATHER, 6);
      f.args.head_start = 1;
      f.args.prepare_ahead = 1; f.args.cooperative_chunks = chunks;
      f.args.pipeline_chunk_bytes = 131072; f.DataQueueDepth(32768); f.EnableProfile();
      f.hold_data_cq_for_ack = true;
      f.Run(); f.CheckProfiles();
      for (uint32_t core = 0; core < f.workers; ++core) {
        const auto& p = f.profiles[core];
        assert(p.cooperative_chunks == chunks && p.data_wrs == 683 && p.read_vf_calls == 6);
        assert(p.pipeline_chunk_bytes == kvaf::GatherCooperativeChunkBytes(4096U * token, chunks));
        assert(p.first_read_ready_bytes < 4096U * token);
        assert(f.queues[core * 2]->cq_completed == 1);
      }
    }
  for (const auto [first, tails] : {std::pair{32U, 4U}, std::pair{16U, 4U},
       std::pair{16U, 6U}, std::pair{16U, 8U}, std::pair{16U, 32U}})
  for (uint32_t token : {13U, 656U, 4096U}) {
    Fixture f(8192, token, 2, KVAF_SEQ_GATHER, 6);
    f.args.head_start = 1;
    f.args.prepare_ahead = 1; f.args.cooperative_chunks = tails;
    f.args.first_chunk_divisor = first; f.args.pipeline_chunk_bytes = 131072;
    f.DataQueueDepth(32768); f.EnableProfile(); f.hold_data_cq_for_ack = true;
    f.Run(); f.CheckProfiles();
    for (uint32_t core = 0; core < f.workers; ++core) {
      assert(f.profiles[core].read_vf_calls == 6 && f.queues[core * 2]->cq_completed == 1);
      assert(f.profiles[core].first_read_ready_bytes == kvaf::GatherFirstChunkBytes(4096U * token, first));
    }
    for (uint32_t count : {1U, 19U, 8191U, 0U}) { f.Next(count); f.Run(); f.CheckProfiles(); }
  }
  for (uint32_t fault : {1U, 2U, 3U, 4U, 5U, 6U}) {
    Fixture f(1541, 656, 1, KVAF_SEQ_GATHER, 6);
    f.args.prepare_ahead = 1; f.args.cooperative_chunks = 4;
    f.args.first_chunk_divisor = 32; f.args.pipeline_chunk_bytes = 131072;
    f.ready_fault = fault; f.DataQueueDepth(32768); f.Run(false, fault == 3 || fault == 5);
    assert(f.states[0].poisoned && f.states[1].poisoned);
  }
  for (const auto [first, chunks] : {std::pair{1U, 4U}, std::pair{0U, 6U},
       std::pair{32U, 0U}, std::pair{16U, 33U}, std::pair{32U, 64U}}) {
    Fixture f(19, 656, 1, KVAF_SEQ_GATHER, 6);
    f.args.prepare_ahead = 1; f.args.cooperative_chunks = chunks;
    f.args.first_chunk_divisor = first; f.args.pipeline_chunk_bytes = 131072;
    f.EnableProfile(); f.Run(false);
    assert(f.status[0].result == KVAF_SEQ_INVALID && !f.states[0].initialized);
  }
  for (uint32_t chunks : {1U, 3U, 33U, 64U}) {
    Fixture f(19, 656, 1, KVAF_SEQ_GATHER, 6);
    f.args.prepare_ahead = 1; f.args.cooperative_chunks = chunks;
    f.args.pipeline_chunk_bytes = 131072; f.EnableProfile(); f.Run(false);
    assert(f.status[0].result == KVAF_SEQ_INVALID && f.profiles[0].valid_mask == 0x41);
    assert(!f.data_reads && !f.states[0].initialized && !f.notified[0]);
  }
  for (bool coalesce : {false, true})
    for (uint32_t sgl : {1U, 6U}) {
      Fixture f(1541, 656, 1, KVAF_SEQ_GATHER, sgl);
      f.args.prepare_ahead = 1; f.args.cooperative_chunks = 4;
      f.args.pipeline_chunk_bytes = 131072; f.args.coalesce_sges = coalesce;
      if (coalesce) f.ConsecutiveReadRows(true);
      f.DataQueueDepth(32768); f.EnableProfile(); f.Run(); f.CheckProfiles();
    }
  for (uint32_t fault : {1U, 2U, 3U, 4U, 5U, 6U}) {
    Fixture f(1541, 656, 1, KVAF_SEQ_GATHER, 6);
    f.args.prepare_ahead = 1; f.args.cooperative_chunks = 4;
    f.args.pipeline_chunk_bytes = 131072; f.ready_fault = fault; f.DataQueueDepth(32768);
    f.Run(false, fault == 3 || fault == 5);
    assert(f.states[0].poisoned && f.states[1].poisoned);
  }
  for (uint32_t chunks : {0U, 4U, 16U, 32U}) {
    Fixture f(1541, 656, 3, KVAF_SEQ_GATHER, 6);
    f.args.prepare_ahead = 1; f.args.cooperative_chunks = chunks;
    f.args.pipeline_chunk_bytes = chunks ? 131072 : 0;
    f.DataQueueDepth(16); f.Run();  // Production profile=off reads no clock.
  }
  for (uint32_t failure = 0; failure < 5; ++failure) {
    Fixture f(1541, 656, 1, KVAF_SEQ_GATHER, 6);
    f.args.prepare_ahead = 1; f.args.cooperative_chunks = 4;
    f.args.pipeline_chunk_bytes = 131072; f.DataQueueDepth(32768);
    f.timeout = failure == 0; f.ack_timeout = failure == 1;
    f.ack_error = failure == 2; f.data_timeout = failure == 3;
    if (failure == 4) f.queues[1]->fail_cq_at = 1;
    f.Run(false, failure > 0 && failure < 4);
    assert(f.states[0].poisoned && f.states[1].poisoned);
  }
  for (uint32_t chunk : {0U, 4096U}) {
    Fixture f(19, 656, 1, KVAF_SEQ_GATHER, 6);
    f.args.pipeline_chunk_bytes = chunk;
    f.Run();
    // Three publication WRs plus one SQ clean per control query. Ready fields
    // share one scratch-line invalidate, rather than one per field.
    assert(f.queues[1]->sq_cache_lines == 3 + f.ready_reads[0] + f.ack_reads[0]);
    assert(f.scratch_cache_lines[0] == 2 + f.ready_reads[0] + f.ack_reads[0]);
  }
  {
    Fixture f(8193, 656, 1, KVAF_SEQ_GATHER, 6);
    f.args.pipeline_chunk_bytes = 131072; f.ready_idle = 0; f.ready_step = 4;
    f.delay_progress_cq = true; f.hold_data_cq_for_ack = true;
    f.DataQueueDepth(32768); f.EnableProfile(); f.Run(); f.CheckProfiles();
    assert(f.queues[0]->first_db_vfs == 1); // No three-VF startup bubble.
    assert(f.prefetched_during_vf && f.ack_with_data_inflight);
    assert(!f.queues[0]->deferred_cq && !f.queues[1]->deferred_cq);
    assert(f.queues[0]->cq_completed == 1); // No per-frontier data CQ drain.
    assert(aiv_model::vf_with_pending_mte3 > f.read_overlap_begin[0]);
  }
  for (uint32_t fault : {3U, 5U}) {
    Fixture f(8193, 656, 1, KVAF_SEQ_GATHER, 6);
    f.args.pipeline_chunk_bytes = 131072; f.ready_idle = 0; f.ready_step = 4;
    f.ready_fault = fault; f.DataQueueDepth(32768); f.EnableProfile();
    f.Run(false, true);
    assert(f.status[0].result == KVAF_SEQ_REMOTE_ERROR);
    assert(f.states[0].poisoned && f.states[1].poisoned);
    assert(f.status[0].data_wrs == 128); // Built next VF is discarded, never doorbelled.
  }
  for (bool timeout : {false, true}) {
    Fixture f(8193, 656, 1, KVAF_SEQ_GATHER, 6);
    f.args.pipeline_chunk_bytes = 131072; f.ready_idle = 0; f.ready_step = 16;
    f.DataQueueDepth(32768); f.EnableProfile();
    if (timeout) f.queues[1]->drop_cq_at = 3; // Two publication CQs + initial ready; lookahead is lost.
    else f.ready_fault = 5; // Error while a VF and an MTE3 post are still live.
    f.Run(false, true);
    assert(f.status[0].result == (timeout ? KVAF_SEQ_TIMEOUT : KVAF_SEQ_REMOTE_ERROR));
    assert(f.states[0].poisoned && f.states[1].poisoned && f.data_reads);
    assert(!f.queues[0]->posted.empty() && !f.queues[0]->cq_completed);
    assert(f.status[0].data_wrs < (8193 + 5) / 6);
  }
  // CPU chunks and NIC READs overlap without per-chunk data CQ waits. The
  // producer only copies the next chunk when queried: an early data doorbell
  // therefore proves that later staging bytes have not been gathered yet.
  for (uint32_t cores : {1U, 3U, 8U})
    for (uint32_t sgl : {1U, 5U, 6U})
      for (uint32_t chunk : {64U, 4096U, 131072U}) {
        Fixture f(8193, 656, cores, KVAF_SEQ_GATHER, sgl);
        f.args.pipeline_chunk_bytes = chunk;
        f.args.max_polls = 256; // 64-byte chunks can bisect a multi-SGE READ.
        f.DataQueueDepth(32768); f.EnableProfile();
        for (uint32_t count : {8193U, 1U, 0U, 8193U}) {
          f.Next(count); f.Run(); f.CheckProfiles();
          if (count == 8193) {
            assert(f.queried_with_data_inflight);
            for (uint32_t core = 0; core < cores; ++core) {
              const auto bytes = (uint64_t(count) * (core + 1) / cores - uint64_t(count) * core / cores) * f.token;
              assert(f.first_read_ready[core] && f.first_read_ready[core] < bytes);
            }
          }
        }
        for (uint32_t core = 0; core < cores; ++core) {
          const auto rows = 8193ULL * (core + 1) / cores - 8193ULL * core / cores;
          const auto wrs = (rows + sgl - 1) / sgl;
          assert(f.queues[core * 2]->cq_completed == 2 * ((wrs + 8191) / 8192) + (core + 1 == cores));
        }
      }
  // 128 KiB makes 32 x 4 KiB READs ready: publish that short post immediately.
  // Both encodings retain lane-wide SGL grouping and partial final WRs.
  for (uint32_t coalesce : {0U, 1U}) {
    Fixture f(8192, 4096, 2, KVAF_SEQ_GATHER, coalesce ? 6 : 1);
    f.args.pipeline_chunk_bytes = 131072; f.args.coalesce_sges = coalesce;
    if (coalesce) f.ConsecutiveReadRows(true);
    f.DataQueueDepth(32768); f.EnableProfile(); f.Run(); f.CheckProfiles();
    for (uint32_t core = 0; core < 2; ++core) {
      assert(f.profiles[core].first_read_ready_bytes == 131072);
      assert(f.queues[core * 2]->cq_completed == 1);
      assert(f.profiles[core].data_doorbells > 1);
    }
  }
  {
    Fixture f(1024, 656, 1, KVAF_SEQ_GATHER, 6);
    f.args.pipeline_chunk_bytes = 4096; f.DataQueueDepth(32768);
    f.Run(); // Profiling disabled: the production path must read no clocks.
    f.Next(1); f.Run();
  }
  // A captured argument buffer is reused across changing sizes, including empty lanes.
  {
    Fixture f(2051, 656, 2, KVAF_SEQ_GATHER, 5);
    f.args.pipeline_chunk_bytes = 131072;
    f.args.prepare_ahead = 1;
    f.args.cooperative_chunks = 4;
    f.args.first_chunk_divisor = 32;
    f.args.head_start = 1;
    f.DataQueueDepth(32768);
    f.Run();  // Eager seeds the sequence used at capture.
    for (uint32_t count : {2051U, 0U, 1U, 2051U}) {
      f.Next(count);
      f.Run(true, false, true);
    }
    f.Next(2051);
    f.Run();
  }
  // Small SQ/CQ rings and readiness jumps still respect physical wave limits.
  for (uint32_t depth : {4U, 16U, 520U}) {
    Fixture f(8193, 13, 3, KVAF_SEQ_GATHER, 6);
    f.args.pipeline_chunk_bytes = 4096; f.ready_step = 3;
    f.DataQueueDepth(depth); f.EnableProfile();
    f.Run(); f.CheckProfiles(); f.Next(8193); f.Run(); f.CheckProfiles();
  }
  for (uint32_t fault : {1U, 2U, 3U, 4U, 5U, 6U}) {
    Fixture f(1024, 656, 1, KVAF_SEQ_GATHER, 6);
    f.args.pipeline_chunk_bytes = 4096; f.ready_fault = fault;
    f.DataQueueDepth(32768); f.EnableProfile(); f.Run(false, true);
    assert(f.status[0].result == KVAF_SEQ_REMOTE_ERROR && f.states[0].poisoned && f.states[1].poisoned);
    if (fault == 3 || fault == 5) {
      assert(f.data_reads && !f.queues[0]->cq_completed);
      assert(!f.queues[0]->posted.empty()); // Unsignaled partial wave is retained.
    } else assert(!f.data_reads);
    f.ready_fault = 0; f.Next(1024); f.Run(false, true);
    assert(f.status[0].result == KVAF_SEQ_QUEUE_ERROR);
  }
  for (uint32_t failure : {0U, 1U, 2U, 3U, 4U, 5U}) {
    Fixture f(1024, 656, 1, KVAF_SEQ_GATHER, 6);
    f.args.pipeline_chunk_bytes = 4096; f.DataQueueDepth(32768); f.EnableProfile();
    f.timeout = failure == 0; f.ack_timeout = failure == 1;
    f.ack_error = failure == 2; f.data_timeout = failure == 3; f.data_cq_error = failure == 4;
    if (failure == 5) f.queues[1]->fail_cq_at = 4; // Progress CQ error after a partial READ post.
    f.Run(false, true);
    const auto expected = failure == 2 ? KVAF_SEQ_REMOTE_ERROR : failure >= 4 ? KVAF_SEQ_CQ_ERROR : KVAF_SEQ_TIMEOUT;
    assert(f.status[0].result == expected && f.states[0].poisoned && f.states[1].poisoned);
    if (failure == 0) assert(!f.data_reads);
    else assert(f.data_reads);
  }
  for (uint32_t chunk : {1U, 63U, 65U}) {
    Fixture f(19, 656, 1, KVAF_SEQ_GATHER, 6);
    f.args.pipeline_chunk_bytes = chunk; f.Run(false);
    assert(f.status[0].result == KVAF_SEQ_INVALID && !f.data_reads);
  }
  // Descriptor/command/notify share one ordered tail CQ when capacity permits.
  // Repeated calls wrap SQ/CQ and leave stale ACK/mailbox contents.
  for (uint32_t cores : {1U, 3U, 8U}) {
    Fixture f(8193, 13, cores, KVAF_SEQ_GATHER, 6);
    for (uint32_t core = 0; core < cores; ++core) {
      // The descriptor leaves command at the last SQ slot and notify at slot 0.
      const auto rows = 8193ULL * (core + 1) / cores - 8193ULL * core / cores;
      const auto descriptor_wrs = (48 + rows * 16 + 24575) / 24576;
      auto& q = *f.queues[core * 2 + 1];
      q.sq.resize(64 * 16);
      f.control_entities[core * 2 + 1].sq_va = Address(q.sq.data());
      f.control_entities[core * 2 + 1].sq_depth = 64;
      auto& s = f.states[core * 2 + 1];
      s.magic = 0x4b564151; s.initialized = 1;
      s.sq_producer_index = q.pi = q.completed = 64 - descriptor_wrs - 1;
      q.db = uint32_t(q.pi);
    }
    f.EnableProfile();
    for (uint32_t count : {8193U, 1U, 0U, 8193U}) {
      f.Next(count);
      const auto old_flushes = f.scratch_cache_lines;
      std::vector<uint64_t> old_batches(cores), old_cqs(cores);
      for (uint32_t core = 0; core < cores; ++core) {
        old_batches[core] = f.queues[core * 2 + 1]->write_batches.size();
        old_cqs[core] = f.queues[core * 2 + 1]->cq_completed;
      }
      f.Run(); f.CheckProfiles();
      for (uint32_t core = 0; core < cores; ++core) {
        const auto rows = uint64_t(count) * (core + 1) / cores - uint64_t(count) * core / cores;
        const auto& q = *f.queues[core * 2 + 1];
        if (!rows) {
          assert(q.write_batches.size() == old_batches[core]);
          assert(q.cq_completed == old_cqs[core]);
          assert(f.scratch_cache_lines[core] == old_flushes[core]);
          continue;
        }
        const auto descriptor_wrs = (48 + rows * 16 + 24575) / 24576;
        assert(q.write_batches.size() == old_batches[core] + descriptor_wrs + 1);
        const auto descriptor = f.args.remote_descriptor + core * f.args.lane_descriptor_bytes;
        std::vector<uint64_t> descriptor_writes;
        for (uint64_t offset = 0; offset < 48 + rows * 16; offset += 24576)
          descriptor_writes.push_back(descriptor + offset);
        const auto control = f.args.remote_control + core * 64;
        descriptor_writes.push_back(control + 16);
        descriptor_writes.push_back(control);
        std::vector<uint64_t> actual_writes;
        for (auto batch = old_batches[core]; batch < q.write_batches.size(); ++batch)
          actual_writes.insert(actual_writes.end(), q.write_batches[batch].begin(), q.write_batches[batch].end());
        assert(actual_writes == descriptor_writes);
        assert(q.cq_completed - old_cqs[core] == 1 + f.ack_reads[core]);
        // One clean for both source words; ACK READs still invalidate after CQ.
        assert(f.scratch_cache_lines[core] - old_flushes[core] == 2 + f.ack_reads[core]);
      }
    }
  }
  // Combined publication still drains at the transport's physical WR limit.
  // A head notify commits 1024 rows; the suffix must survive the same limits.
  for (uint32_t depth : {4U, 8U, 16U, 64U}) {
    Fixture f(8193, 13, 1, KVAF_SEQ_GATHER, 1);
    f.args.head_start = 1;
    auto& q = *f.queues[1];
    q.sq.resize(depth * 16);
    f.control_entities[1].sq_va = Address(q.sq.data());
    f.control_entities[1].sq_depth = depth;
    f.EnableProfile();
    for (uint32_t rows : {8193U, 1U, 8193U}) {
      f.Next(rows);
      const auto batches = q.write_batches.size();
      const auto cq = q.cq_completed;
      f.Run(); f.CheckProfiles();
      const bool head = rows > kvaf::kGatherHeadRows;
      const uint32_t first_bytes = head ? 16448 : 24576;
      const uint32_t descriptor_wrs = rows * 16 + 48 <= first_bytes ? 1 :
          1 + (rows * 16 + 48 - first_bytes + 24575) / 24576;
      const uint32_t limit = depth / 4;
      const uint32_t waves = head ? (3 + limit - 1) / limit + (descriptor_wrs + limit - 1) / limit :
          (descriptor_wrs + 2 + limit - 1) / limit;
      assert(q.write_batches.size() - batches == descriptor_wrs + (head ? 2 : 1) +
          (head ? limit <= 2 : (descriptor_wrs + 1) % limit == 0));
      assert(q.cq_completed - cq == waves + f.ack_reads[0]);
    }
  }
  {
    Fixture f(19, 656, 1, KVAF_SEQ_GATHER, 6);
    f.EnableProfile();
    f.queues[1]->fail_cq_at = 0;  // Combined descriptor/notify tail CQ fails.
    f.Run(false);
    assert(f.status[0].result == KVAF_SEQ_CQ_ERROR && f.status[0].phase == KVAF_SEQ_NOTIFY);
    assert(f.states[1].poisoned && !f.ack_reads[0] && !f.data_reads);
    assert(f.profiles[0].valid_mask == 0x47 && f.queues[1]->write_batches.size() == 2);
    f.queues[1]->fail_cq_at = UINT64_MAX;
    f.Next(19); f.Run(false);  // A failed control queue cannot be reused.
    assert(f.status[0].result == KVAF_SEQ_QUEUE_ERROR);
  }
  // Header/span/tail contents are checked before the descriptor's first NIC
  // WRITE. Stress 128-thread tails, both 24-KiB banks, lane boundaries, and a
  // smaller launch after a larger one without relying on zeroed HBM/UB.
  for (uint32_t cores : {1U, 3U, 8U}) {
    Fixture f(65536, 13, cores, KVAF_SEQ_GATHER, 6);
    f.args.gather_probe = KVAF_GATHER_PROBE_ACK; f.EnableProfile();
    for (uint32_t count : {0U, 1U, 127U, 128U, 129U, 1532U * cores,
                           1533U * cores, 1533U * cores + 1U, 3069U * cores,
                           3070U * cores, 65536U, 1U, 65536U}) {
      f.Next(count);
      f.args.gather_probe = count ? KVAF_GATHER_PROBE_ACK : KVAF_GATHER_PROBE_NONE;
      const auto overlap = aiv_model::vf_with_pending_mte3;
      f.Run();
      for (uint32_t core = 0; core < cores; ++core) {
        const auto rows = uint64_t(count) * (core + 1) / cores - uint64_t(count) * core / cores;
        assert(f.profiles[core].valid_mask == (rows ? 0x5f : 0x7f));
        if (!rows) {
          const auto* lane = f.workspace.data() + f.args.descriptor_offset + core * f.args.lane_descriptor_bytes;
          for (uint64_t i = 0; i < f.args.lane_descriptor_bytes; ++i) assert(lane[i] == 0xa7);
        }
      }
      if (cores == 1 && count > 1533) assert(aiv_model::vf_with_pending_mte3 > overlap);
      assert(!f.data_reads);
    }
  }
  for (uint32_t probe = KVAF_GATHER_PROBE_ACK; probe <= KVAF_GATHER_PROBE_FIRST_READ; ++probe)
    for (uint32_t cores : {1U, 3U, 8U})
      for (uint32_t sgl : {1U, 5U, 6U}) {
        Fixture f(8193, 656, cores, KVAF_SEQ_GATHER, sgl);
        f.DataQueueDepth(4096); f.args.gather_probe = probe;
        for (uint32_t count : {8193U, 1U, 8193U}) {
          f.Next(count);
          const auto config_writes = aiv_model::ub_to_out_config_writes;
          std::vector<uint64_t> before(cores);
          for (uint32_t c = 0; c < cores; ++c) before[c] = f.queues[c * 2]->doorbells;
          f.Run();
          // All nonempty lanes now configure descriptor MTE3. ACK/WQE probes
          // must still avoid configuring the subsequent data-SQ MTE3 path.
          const auto descriptor_config = 4 * std::min(count, cores);
          if (probe <= KVAF_GATHER_PROBE_WQE)
            assert(aiv_model::ub_to_out_config_writes == config_writes + descriptor_config);
          else assert(aiv_model::ub_to_out_config_writes > config_writes + descriptor_config);
          for (uint32_t c = 0; c < cores; ++c) {
            const auto rows = uint64_t(count) * (c + 1) / cores - uint64_t(count) * c / cores;
            const auto added = f.queues[c * 2]->doorbells - before[c];
            assert(added == uint64_t(probe == KVAF_GATHER_PROBE_FIRST_READ && rows));
            assert(f.status[c].data_wrs == (added ? std::min<uint64_t>(128, (rows + sgl - 1) / sgl) : 0));
          }
        }
      }
  {
    Fixture f(8193, 656, 1, KVAF_SEQ_GATHER, 6);
    f.DataQueueDepth(4096); f.args.gather_probe = KVAF_GATHER_PROBE_FIRST_READ;
    f.data_cq_error = true; f.Run(false, true);
    assert(f.status[0].result == KVAF_SEQ_CQ_ERROR && f.states[0].poisoned);
  }
  // Real queue depth: early doorbells do not introduce per-post CQ waits.
  // VF(next bank) executes while the deferred MTE3(previous bank) is pending.
  for (uint32_t sgl : {5U, 6U}) {
    Fixture f(8193, 656, 1, KVAF_SEQ_GATHER, sgl);
    f.DataQueueDepth(32768); f.EnableProfile();
    f.Run(); f.CheckProfiles();
    const auto& q = *f.queues[0];
    const uint64_t doorbells = sgl == 6 ? 11 : 13;
    assert(q.doorbells == doorbells && q.cq_completed == 1 && q.first_db_vfs == 3);
    assert(f.profiles[0].data_wrs == (sgl == 6 ? 1366 : 1639));
    assert(f.profiles[0].data_wqebbs == (sgl == 6 ? 4097 : 3278));
    assert(f.profiles[0].data_doorbells == doorbells);
    assert(aiv_model::vf_with_pending_mte3 > f.read_overlap_begin[0]);
    f.Next(8193); f.Run(); f.CheckProfiles();
  }
  // Bank/tail boundaries for every SGL, including a partially populated last
  // WR and an SQ ring wrap inside one multi-SGE WQE/MTE3 post.
  for (uint32_t sgl = 1; sgl <= KVAF_SEQ_MAX_SGES; ++sgl)
    for (uint32_t coalesce : {0U, 1U}) {
      Fixture f(257 * sgl, 13, 1, KVAF_SEQ_GATHER, sgl);
      f.args.coalesce_sges = coalesce;
      f.DataQueueDepth(4096); f.EnableProfile();
      auto& q = *f.queues[0];
      auto& s = f.states[0];
      s.magic = 0x4b564151; s.initialized = 1;
      s.sq_producer_index = q.pi = q.completed = (1ULL << 32) - 1;
      q.db = uint32_t(q.pi);
      s.cq_consumer_index = q.cq_pi = q.cq_completed = (1ULL << 22) - 1;
      for (auto& entry : q.cq) entry[0] = 0; // expected owner is 1 at this CI
      for (uint32_t wrs : {1U, 127U, 128U, 129U, 255U, 256U, 257U}) {
        f.Next(wrs * sgl - (sgl - 1));
        if (coalesce) f.ConsecutiveReadRows(false);
        const auto cq = q.cq_completed, db = q.doorbells;
        f.Run(); f.CheckProfiles();
        assert(q.cq_completed - cq == 1);
        assert(q.doorbells - db == (wrs + 127) / 128);
        if (coalesce) assert(f.profiles[0].data_wqebbs == wrs);
      }
      for (uint32_t tail = 1; tail <= sgl; ++tail) {
        f.Next(128 * sgl + tail);
        if (coalesce) f.ConsecutiveReadRows(false);
        const auto cq = q.cq_completed, db = q.doorbells;
        f.Run(); f.CheckProfiles();
        assert(q.cq_completed - cq == 1 && q.doorbells - db == 2);
        if (coalesce) assert(f.profiles[0].data_wqebbs == 129);
      }
    }
  // Same logical 24-KiB READs in both layouts and encodings, including 16-KiB
  // tails. Coalescing changes SQ occupancy, not WR/doorbell/completion counts.
  for (bool segmented : {false, true})
    for (uint32_t coalesce : {0U, 1U}) {
      Fixture f(8192, 4096, 2, KVAF_SEQ_GATHER, 6);
      f.args.coalesce_sges = coalesce;
      f.ConsecutiveReadRows(segmented);
      f.DataQueueDepth(32768); f.EnableProfile(); f.Run(); f.CheckProfiles();
      assert(f.max_sges == (coalesce ? 1U : 6U));
      for (uint32_t core = 0; core < 2; ++core) {
        const auto& p = f.profiles[core];
        assert(p.data_wrs == 683 && p.data_doorbells == 6);
        assert(p.data_wqebbs == (coalesce ? 683 : 2048));
        assert(f.queues[core * 2]->cq_completed == 1);
      }
    }
  {
    Fixture f(19, 10922, 3, KVAF_SEQ_GATHER, 6);
    f.args.coalesce_sges = 1; f.ConsecutiveReadRows(true); f.Run();
    Fixture exact(19, 16384, 2, KVAF_SEQ_GATHER, 4);
    exact.args.coalesce_sges = 1; exact.ConsecutiveReadRows(false); exact.Run();
    Fixture too_large(19, 10923, 3, KVAF_SEQ_GATHER, 6);
    too_large.args.coalesce_sges = 1; too_large.Run(false);
    assert(!too_large.data_reads && !too_large.ack_reads[0]);
    Fixture invalid(1, 656, 1, KVAF_SEQ_GATHER, 6);
    invalid.args.coalesce_sges = 2; invalid.Run(false);
    assert(!invalid.data_reads);
  }
  // Physical WR capacity drains and CQ owner wrap, rather than a 128-WR
  // outstanding budget. Multi-core lanes keep independent banks and queues.
  for (uint32_t sgl : {1U, 5U, 6U}) {
    Fixture f(65536, 13, 1, KVAF_SEQ_GATHER, sgl);
    f.DataQueueDepth(32768); f.EnableProfile();
    f.Run(); f.CheckProfiles();
    const uint32_t wrs = (65536 + sgl - 1) / sgl;
    assert(f.queues[0]->cq_completed == (wrs + 8191) / 8192);
    assert(f.queues[0]->doorbells == (wrs + 127) / 128);
  }
  for (uint32_t cores : {3U, 8U})
    for (uint32_t sgl : {5U, 6U}) {
      Fixture f(8193, 656, cores, KVAF_SEQ_GATHER, sgl);
      f.DataQueueDepth(4096); f.Run(); f.Next(1024); f.Run();
    }
  const std::pair<uint32_t, uint32_t> read_shapes[] = {
      {10922, 6}, {10923, 6}, {65536, 1}, {65537, 1},
      {13107, 5}, {13108, 5}, {65535, 6}};
  for (const auto& [token, sgl] : read_shapes) {
    Fixture f(19, token, 1, KVAF_SEQ_GATHER, sgl);
    f.DataQueueDepth(520); f.EnableProfile();
    f.Run(); f.CheckProfiles();
    assert((aiv_model::vf_calls > f.read_vf_begin[0]) == (uint64_t(token) * sgl <= 65536));
    f.Next(7); f.Run(); f.CheckProfiles();
  }
  {
    Fixture f(257, 12000, 3, KVAF_SEQ_GATHER, 6);
    f.EnableProfile(); f.Next(7);
    const auto before = f.row_cache_lines;
    f.Run(); f.CheckProfiles();
    uint64_t expected = 0;
    for (uint32_t core = 0; core < f.workers; ++core) {
      const auto first = 7 * core / f.workers, last = 7 * (core + 1) / f.workers;
      expected += (last * 4 - 1) / 64 - first * 4 / 64 + 1;
    }
    assert(f.row_cache_lines - before == expected); // Active lane, not capacity.
  }
  {
    Fixture f(1800, 13, 1, KVAF_SEQ_GATHER, 6);
    f.DataQueueDepth(520); f.EnableProfile(); f.Run(); f.CheckProfiles();
    assert(f.queues[0]->cq_completed == 3 && f.queues[0]->doorbells == 5);
  }
  {
    Fixture f(257 * 6, 13, 1, KVAF_SEQ_GATHER, 6);
    f.DataQueueDepth(520); f.EnableProfile();
    for (uint32_t count : {257U * 6, 256U * 6 + 1, 257U * 6}) {
      f.Next(count);
      const auto cq = f.queues[0]->cq_completed, db = f.queues[0]->doorbells;
      f.Run(); f.CheckProfiles();
      assert(f.queues[0]->cq_completed - cq == 2 && f.queues[0]->doorbells - db == 3);
    }
  }
  for (uint32_t sgl : {0U, 7U}) {
    Fixture f(19, 656, 1, KVAF_SEQ_GATHER, sgl);
    f.EnableProfile(); f.Run(false);
    assert(f.status[0].result == KVAF_SEQ_INVALID && f.profiles[0].valid_mask == 0x41);
    assert(!f.data_reads && !f.states[0].initialized);
  }
  {
    Fixture f(8193, 656, 1, KVAF_SEQ_GATHER, 6);
    f.DataQueueDepth(32768); f.EnableProfile(); f.data_timeout = true;
    f.Run(false, true);
    assert(f.status[0].result == KVAF_SEQ_TIMEOUT && f.states[0].poisoned);
    assert(f.profiles[0].data_doorbells == 11 && f.profiles[0].valid_mask == 0x5f);
    f.Next(8193); f.data_timeout = false; f.Run(false);
  }
  // Profile every lane, including empty lanes and repeated queue wraps. The
  // disabled executions throughout this fixture assert zero timer reads.
  for (uint32_t workers : {1U, 3U, 8U})
    for (uint32_t sgl : {1U, 5U, 6U}) {
      Fixture f(127, 656, workers, KVAF_SEQ_GATHER, sgl);
      f.EnableProfile();
      for (uint32_t count : {0U, 1U, 127U, 7U, 0U, 127U}) {
        f.Next(count);
        std::vector<uint64_t> old_pi(workers), old_ci(workers);
        for (uint32_t core = 0; core < workers; ++core) {
          old_pi[core] = f.states[core * 2].sq_producer_index;
          old_ci[core] = f.states[core * 2].cq_consumer_index;
        }
        f.Run(); f.CheckProfiles();
        for (uint32_t core = 0; core < workers; ++core) {
          assert(f.profiles[core].data_wqebbs == f.states[core * 2].sq_producer_index - old_pi[core]);
          assert(f.profiles[core].data_doorbells >= f.states[core * 2].cq_consumer_index - old_ci[core]);
        }
      }
      const auto before = f.profiles;
      f.args.profile = 0; f.Next(7); f.Run();
      for (uint32_t core = 0; core < workers; ++core)
        assert(f.profiles[core].sequence == before[core].sequence);
    }
  {
    Fixture large_token(19, 65535, 3, KVAF_SEQ_GATHER, 6);
    large_token.EnableProfile(); large_token.Run(); large_token.CheckProfiles();
    // Exercise the unchecked gather path with safe addresses and rows.
    Fixture unchecked(7, 656, 1, KVAF_SEQ_GATHER, 6);
    std::fill(unchecked.valid.begin(), unchecked.valid.end(), 0);
    unchecked.EnableProfile(); unchecked.Run(); unchecked.CheckProfiles();
    Fixture invalid(7, 656, 1, KVAF_SEQ_GATHER, 6);
    invalid.EnableProfile(); invalid.active = -1; invalid.Run(false);
    assert(invalid.profiles[0].result == KVAF_SEQ_INVALID);
    assert(invalid.profiles[0].valid_mask == 0x41);
    Fixture timeout(7, 656, 1, KVAF_SEQ_GATHER, 6);
    timeout.EnableProfile(); timeout.timeout = true; timeout.Run(false);
    assert(timeout.profiles[0].result == KVAF_SEQ_TIMEOUT);
    assert(timeout.profiles[0].valid_mask == 0x4f && timeout.profiles[0].ack_queries == timeout.args.max_polls);
    Fixture cq(19, 656, 1, KVAF_SEQ_GATHER, 6);
    cq.EnableProfile(); cq.data_cq_error = true; cq.Run(false, true);
    assert(cq.profiles[0].result == KVAF_SEQ_CQ_ERROR);
    assert(cq.profiles[0].valid_mask == 0x5f && cq.profiles[0].data_doorbells);
  }
  // Match the hardware smoke test: the first launch is empty, followed by
  // nonempty launches on the same queues. Empty work must finish all worker
  // statuses without notifying the CPU or advancing any SQ/CQ state.
  for (uint32_t workers : {1U, 3U, 8U})
    for (uint32_t sgl : {1U, 5U, 6U}) {
      Fixture gather(19, 656, workers, KVAF_SEQ_GATHER, sgl);
      gather.active = 0;
      gather.Run();
      assert(!gather.completions && !gather.data_reads && !gather.push_requests);
      for (const auto& s : gather.status) {
        assert(s.phase == KVAF_SEQ_COMPLETE && s.sequence == 1);
        assert(!s.requests && !s.data_wrs && !s.sq_pi && !s.cq_ci);
      }
      for (const auto& s : gather.states)
        assert(!s.initialized && !s.sq_producer_index && !s.cq_consumer_index);
      for (const auto& q : gather.queues)
        assert(!q->pi && !q->cq_pi && !q->db && !q->cq_db);
      for (const auto notify : gather.notified) assert(!notify);
      gather.Next(1); gather.Run();
      gather.Next(19); gather.Run();
      assert(gather.completions && gather.data_reads);
    }
  // Exercise the benchmark's Scatter path with and without payload overlap.
  for (uint32_t pipeline : {0U, kvaf::kScatterPipeline,
                            kvaf::kScatterPipeline | kvaf::kScatterJettyCursors}) {
    Fixture scatter(8193, 656, 4, KVAF_SEQ_SCATTER, 6);
    scatter.args.reserved = kvaf::kScatterOptionsV1 | kvaf::kScatterTrustedInputs | pipeline;
    scatter.args.max_polls = 1000000;
    scatter.hold_done_until_scatter = pipeline != 0;
    for (uint32_t count : {0U, 19U, 1024U, 8193U, 8193U}) {
      scatter.Next(count);
      scatter.Run();
      assert(scatter.head_started_early == (count > kvaf::cpu_push::kChunkRows));
      if (pipeline && count)
        assert(scatter.copied_before_done && scatter.push_done && scatter.read_rows == count);
    }
  }
  for (uint32_t cursors : {0U, kvaf::kScatterJettyCursors}) {
    // Three chunks with a one-row tail. Keep the full mailbox path so the
    // producer can deliberately deliver a later chunk ahead of a lagging Jetty.
    Fixture scatter(2 * kvaf::cpu_push::kChunkRows + 1, 656, 1, KVAF_SEQ_SCATTER, 6);
    scatter.args.reserved = kvaf::kScatterOptionsV1 | kvaf::kScatterPipeline | cursors;
    scatter.args.max_polls = 1000;
    scatter.jetty_lookahead = scatter.hold_done_until_scatter = true;
    scatter.Run();
    assert(scatter.copied_across_chunk == (cursors != 0));
    assert(scatter.copied_before_done && scatter.push_done && scatter.read_rows == scatter.count);
  }
  for (uint32_t pipeline : {0U, kvaf::kScatterPipeline,
                            kvaf::kScatterPipeline | kvaf::kScatterJettyCursors}) {
    Fixture scatter(8193, 656, 4, KVAF_SEQ_SCATTER, 6, 32);
    scatter.args.request.jettys_per_core = 8;
    scatter.args.reserved = kvaf::kScatterOptionsV1 | kvaf::kScatterTrustedInputs |
        kvaf::kScatterConfiguredJettys | pipeline;
    assert(kvaf::ScatterPayloadJettys(ScatterLaunchArgs(scatter.args)) == scatter.payload_jettys);
    scatter.args.max_polls = 1000000;
    scatter.hold_done_until_scatter = pipeline != 0;
    for (uint32_t count : {7U, 8193U, 8193U}) {
      scatter.Next(count);
      scatter.Run();
      assert(scatter.push_done);
      if (pipeline) assert(scatter.copied_before_done && scatter.read_rows == count);
    }
  }
  for (uint32_t overlap : {0U, kvaf::kScatterOverlapHeadCq}) {
    for (bool head_cq_error : {false, true}) {
      Fixture scatter(kvaf::cpu_push::kChunkRows + 1, 656, 1, KVAF_SEQ_SCATTER, 6);
      scatter.args.reserved = kvaf::kScatterOptionsV1 | kvaf::kScatterTrustedInputs |
          kvaf::kScatterPipeline | kvaf::kScatterJettyCursors | overlap;
      scatter.args.max_polls = 1000;
      scatter.check_head_cq_overlap = true;
      scatter.cq_error = head_cq_error;
      scatter.Run(!head_cq_error);
      assert(scatter.saw_head_cq && scatter.built_suffix_before_head_cq == (overlap != 0));
      assert(scatter.mailbox.queue.poisoned == uint64_t(head_cq_error));
      assert(scatter.mailbox.queue.cq_consumer_index == (head_cq_error ? 1U : 2U));
      assert(scatter.mailbox.queue.completed_batch_count == (head_cq_error ? 0U : 2U));
      const auto suffix = Address(scatter.mailbox_memory.data()) + kvaf::cpu_push::kSuffixNotifyOffset;
      assert(aiv_model::AtomicLoadWord(suffix) == (head_cq_error ? 0 : scatter.args.sequence));
    }
  }
  {
    // Isolate the real payload helper from URMA: all GM alignment residues,
    // nonaligned byte counts, UB chunk boundaries, and repeated staging writes.
    // Bound every MTE2 read to this token; vector allocation slack must not
    // conceal a rounded-up read of the final tail.
    Fixture f(1, 656, 1, KVAF_SEQ_SCATTER, 1);
    for (uint32_t bytes : {1U, 13U, 31U, 32U, 33U, 63U, 64U, 65U, 656U,
                           16383U, 16384U, 16385U, 32769U, 65535U}) {
      std::vector<uint8_t> source(bytes + 128), output(bytes + 128), expected;
      for (uint32_t offset = 0; offset < 64; ++offset) {
        const auto destination_offset = (offset * 17 + 3) % 64;
        for (uint32_t epoch = 0; epoch < 2; ++epoch) {
          for (uint32_t i = 0; i < source.size(); ++i)
            source[i] = (i * 13 + offset * 7 + epoch * 31) % 251;
          std::fill(output.begin(), output.end(), 0xad);
          std::memset(aiv_model::ub, 0xe9, sizeof(aiv_model::ub));
          expected = output;
          std::copy_n(source.data() + offset, bytes, expected.data() + destination_offset);
          aiv_model::mte2_source_begin = Address(source.data() + offset);
          aiv_model::mte2_source_end = aiv_model::mte2_source_begin + bytes;
          CopyPayload(Address(source.data() + offset), Address(output.data() + destination_offset), bytes);
          aiv_model::mte2_source_begin = aiv_model::mte2_source_end = 0;
          assert(output == expected);
          assert(aiv_model::mte2.empty() && aiv_model::mte3.empty());
          assert(std::all_of(aiv_model::ub + kCopyBytes, aiv_model::ub + sizeof(aiv_model::ub),
                             [](uint8_t byte) { return byte == 0xe9; }));
          for (const auto& pipeline : model_events)
            for (const auto& direction : pipeline)
              for (bool pending : direction) assert(!pending);
        }
      }
    }
  }
  for (auto mode : {KVAF_SEQ_SCATTER, KVAF_SEQ_GATHER})
    for (uint32_t workers : {1U, 3U, 8U})
      for (uint32_t bytes : {1U, 13U, 656U, 4096U, 16385U, 65535U}) {
        Fixture f(19, bytes, workers, mode, 6);
        f.Run(); f.Next(7); f.Run(); f.Next(0); f.Run(); f.Next(19); f.Run();
        if (mode == KVAF_SEQ_GATHER && bytes == 656 && workers == 1) assert(f.max_sges == 6);
      }
  for (auto mode : {KVAF_SEQ_SCATTER, KVAF_SEQ_GATHER}) {
    Fixture f(1, 656, 1, mode, 1); f.Run();
    Fixture large(65536, 1, 1, mode, 6); large.Run();
    Fixture negative(7, 656, 1, mode, 6); negative.active = -1; negative.Run(false);
    Fixture excessive(7, 656, 1, mode, 6); excessive.active = 8; excessive.Run(false);
    if (mode == KVAF_SEQ_SCATTER) {
      Fixture invalid(7, 656, 1, mode, 6); invalid.rows[0] = -1; invalid.Run(false);
      Fixture bad_source(7, 656, 1, mode, 6); bad_source.addresses[bad_source.indices[0]] = 1; bad_source.Run(false);
    }
    Fixture timeout(7, 656, 1, mode, 6); timeout.timeout = true; timeout.Run(false);
    Fixture error(7, 656, 1, mode, 6); error.remote_error = true; error.Run(false);
  }
  Fixture future(7, 656, 1, KVAF_SEQ_SCATTER, 6); future.future_done = true; future.Run(false);
  Fixture cq(7, 656, 1, KVAF_SEQ_GATHER, 6); cq.cq_error = true; cq.Run(false);
  assert(cq.states[1].poisoned);
  for (uint32_t sgl = 1; sgl <= KVAF_SEQ_MAX_SGES; ++sgl) {
    Fixture sges(19, 656, 1, KVAF_SEQ_GATHER, sgl); sges.Run();
    assert(sges.max_sges == sgl);
  }
  Fixture data_error(19, 656, 1, KVAF_SEQ_GATHER, 6);
  data_error.data_cq_error = true; data_error.Run(false, true);
  assert(data_error.states[0].poisoned && data_error.data_reads);
  data_error.Next(19); data_error.data_cq_error = false; data_error.Run(false);
  std::cout << "sequential kernel model: PASS\n";
}
