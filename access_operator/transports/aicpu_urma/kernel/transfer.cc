#include "transport_internal.h"

#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>

namespace kvaf::aicpu_urma::detail {


std::uint64_t NowNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

bool PostBatch(Queue& worker, urma_jfs_wr_t* first, urma_jfs_wr_t* tail,
               UmdkControlStatus& status) {
  auto* saved_next = tail->next;
  tail->next = nullptr;
  urma_jfs_wr_t* bad = nullptr;
  errno = 0;
  const int result = CurrentState().api.urma_post_jetty_send_wr(worker.jetty, first, &bad);
  tail->next = saved_next;
  if (result == 0) return true;
  worker.poisoned = true;

  return Fail(status, "urma_post_jetty_send_wr", result);
}

bool WaitCompletion(Queue& worker, std::uint64_t context, std::uint64_t start,
                    std::uint32_t timeout_ms, UmdkControlStatus& status) {
  const auto deadline = start + static_cast<std::uint64_t>(timeout_ms) * 1000000;
  const auto poll_jfc = CurrentState().api.urma_poll_jfc;
  std::uint32_t polls = 0;
  auto now = start;
  while (now < deadline) {
    urma_cr_t completion{};
    const int count = poll_jfc(worker.jfc, 1, &completion);
    if (count < 0) {
      Fail(status, "urma_poll_jfc", count);
      break;
    }
    if (count) {
      status.cq_status = completion.status;
      status.cq_context = completion.user_ctx;
      if (completion.status == URMA_CR_SUCCESS && completion.user_ctx == context) return true;
      Fail(status, "READ/WRITE CQE status or user_ctx mismatch");
      break;
    }
    if (++polls % 64U == 0U) now = NowNs();
  }
  worker.poisoned = true;
  if (!status.result) {
    errno = ETIMEDOUT;
    Fail(status, "waiting for CQE timed out", ETIMEDOUT);
  }
  return false;
}

bool SubmitQueue(Queue& worker, std::vector<urma_jfs_wr_t>& requests, std::uint32_t batch,
                 std::uint32_t timeout_ms, UmdkControlStatus& status) {
  const auto start = NowNs();
  for (std::size_t first = 0; first < requests.size(); first += batch) {
    const auto end = std::min(first + batch, requests.size());
    if (!PostBatch(worker, &requests[first], &requests[end - 1U], status)) return false;
  }
  return WaitCompletion(worker, requests.back().user_ctx, start, timeout_ms, status);
}

bool BuildTransfers(Queue& worker, bool write, const UmdkTransfer* transfers, std::uint32_t count,
                    std::uint32_t& transfer_index, std::uint64_t& offset,
                    UmdkControlStatus& status, RequestBuffer* output = nullptr) {
  auto& requests = output ? *output : worker.requests;
  requests.local_sges.clear();
  requests.remote_sges.clear();
  requests.wrs.clear();
  const auto& binding = CurrentState().remote;
  auto* remote_segment = binding.handle();
  const auto canonical_base = binding.canonical();
  while (transfer_index < count && requests.wrs.size() < 4096) {
    const auto& transfer = transfers[transfer_index];
    if (transfer.bytes == 0 || offset >= transfer.bytes ||
        !UmdkRange(canonical_base, remote_segment->seg.len, transfer.remote,
                   transfer.bytes))
      return Fail(status, "UMDK transfer outside remote region");
    auto* segment = LocalSegment(transfer.local, transfer.bytes);
    if (segment == nullptr) return Fail(status, "UMDK transfer outside registered HBM");
    const auto remote = remote_segment->seg.ubva.va + (transfer.remote - canonical_base);
    // Validate and resolve each span once per wave, then emit its 64 KiB fragments.
    do {
      const auto bytes =
          static_cast<std::uint32_t>(std::min<std::uint64_t>(65536, transfer.bytes - offset));
      requests.local_sges.push_back({transfer.local + offset, bytes, segment, nullptr});
      requests.remote_sges.push_back({remote + offset, bytes, remote_segment, nullptr});
      urma_jfs_wr_t wr{};
      wr.opcode = write ? URMA_OPC_WRITE : URMA_OPC_READ;
      wr.flag.bs.comp_order = 1;
      wr.tjetty = worker.target;
      wr.user_ctx = ++worker.sequence;
      requests.wrs.push_back(wr);
      offset += bytes;
    } while (offset < transfer.bytes && requests.wrs.size() < 4096);
    if (offset == transfer.bytes) {
      ++transfer_index;
      offset = 0;
    }
  }
  for (std::size_t index = 0; index < requests.wrs.size(); ++index) {
    auto& wr = requests.wrs[index];
    const bool last = index + 1 == requests.wrs.size();
    wr.flag.bs.place_order = last ? URMA_STRONG_ORDER : URMA_RELAX_ORDER;
    wr.flag.bs.complete_enable = last;
    urma_sg_t local{reinterpret_cast<urma_sge_t*>(&requests.local_sges[index]), 1};
    urma_sg_t remote{reinterpret_cast<urma_sge_t*>(&requests.remote_sges[index]), 1};
    wr.rw.src = write ? local : remote;
    wr.rw.dst = write ? remote : local;
    wr.next = last ? nullptr : &requests.wrs[index + 1];
  }
  return true;
}

// Head spans are small and share a registration. Validate their enclosing
// workspace/mailbox once per call, then reuse an immutable five-WR template
// in this free flight slot. Registrations are resolved again under the session
// lock on every call; cached pointers never extend a registration's lifetime.
bool BuildHead(Queue& worker, Queue::HeadBuffer& head, const UmdkTransfer* spans,
               UmdkControlStatus& status) {
  auto local_first = UINT64_MAX, remote_first = UINT64_MAX;
  std::uint64_t local_last = 0, remote_last = 0;
  for (std::uint32_t i = 0; i < head.wrs.size(); ++i) {
    const auto& s = spans[i];
    if (!s.bytes || s.bytes > 65536 || s.local > UINT64_MAX - s.bytes || s.remote > UINT64_MAX - s.bytes)
      return Fail(status, "invalid UMDK Head span");
    local_first = std::min(local_first, s.local); local_last = std::max(local_last, s.local + s.bytes);
    remote_first = std::min(remote_first, s.remote); remote_last = std::max(remote_last, s.remote + s.bytes);
  }
  const auto& binding = CurrentState().remote;
  auto* remote_segment = binding.handle();
  const auto canonical = binding.canonical();
  auto* local_segment = LocalSegment(local_first, local_last - local_first);
  if (!local_segment || !UmdkRange(canonical, remote_segment->seg.len, remote_first, remote_last - remote_first) ||
      remote_segment->seg.ubva.va > UINT64_MAX - (remote_last - canonical))
    return Fail(status, "UMDK Head outside registered workspace/mailbox");
  bool reused = head.prepared && head.local_sges[0].tseg == local_segment &&
      head.remote_sges[0].tseg == remote_segment && head.wrs[0].tjetty == worker.target &&
      head.remote_sges[0].addr == remote_segment->seg.ubva.va + (spans[0].remote - canonical);
  for (std::uint32_t i = 0; reused && i < head.wrs.size(); ++i)
    reused = head.spans[i].local == spans[i].local && head.spans[i].remote == spans[i].remote && head.spans[i].bytes == spans[i].bytes;
  if (!reused) {
    for (std::uint32_t i = 0; i < head.wrs.size(); ++i) {
      const auto& s = spans[i];
      head.spans[i] = s;
      head.local_sges[i] = {s.local, static_cast<std::uint32_t>(s.bytes), local_segment, nullptr};
      head.remote_sges[i] = {remote_segment->seg.ubva.va + (s.remote - canonical),
                             static_cast<std::uint32_t>(s.bytes), remote_segment, nullptr};
      auto& wr = head.wrs[i];
      wr = {};
      const bool last = i + 1 == head.wrs.size();
      wr.opcode = URMA_OPC_WRITE; wr.flag.bs.comp_order = 1;
      wr.flag.bs.place_order = last ? URMA_STRONG_ORDER : URMA_RELAX_ORDER;
      wr.flag.bs.complete_enable = last; wr.tjetty = worker.target;
      wr.rw.src = {reinterpret_cast<urma_sge_t*>(&head.local_sges[i]), 1};
      wr.rw.dst = {reinterpret_cast<urma_sge_t*>(&head.remote_sges[i]), 1};
      wr.next = last ? nullptr : &head.wrs[i + 1];
    }
    head.prepared = true;
  }
  for (auto& wr : head.wrs) wr.user_ctx = ++worker.sequence;
  return true;
}

// Mailbox queries and short writes need one WR, not the segmented transfer builder.
// The caller holds the control lock and waits for the CQE before reusing these slots.
bool TransferOne(Queue& worker, bool write, const UmdkTransfer& transfer,
                 UmdkControlStatus& status) {
  const auto& binding = CurrentState().remote;
  auto* remote_segment = binding.handle();
  const auto canonical_base = binding.canonical();
  if (!UmdkRange(canonical_base, remote_segment->seg.len, transfer.remote,
                 transfer.bytes))
    return Fail(status, "UMDK transfer outside remote region");
  auto* segment = LocalSegment(transfer.local, transfer.bytes);
  if (!segment) return Fail(status, "UMDK transfer outside registered HBM");
  const auto bytes = static_cast<std::uint32_t>(transfer.bytes);
  worker.single_local = {transfer.local, bytes, segment, nullptr};
  worker.single_remote = {
      remote_segment->seg.ubva.va + (transfer.remote - canonical_base), bytes,
      remote_segment, nullptr};
  urma_sg_t local{reinterpret_cast<urma_sge_t*>(&worker.single_local), 1};
  urma_sg_t remote{reinterpret_cast<urma_sge_t*>(&worker.single_remote), 1};
  auto& wr = worker.single_wr;
  wr = {};
  wr.opcode = write ? URMA_OPC_WRITE : URMA_OPC_READ;
  wr.flag.bs.comp_order = 1;
  wr.flag.bs.place_order = URMA_STRONG_ORDER;
  wr.flag.bs.complete_enable = 1;
  wr.tjetty = worker.target;
  wr.user_ctx = ++worker.sequence;
  wr.rw.src = write ? local : remote;
  wr.rw.dst = write ? remote : local;
  const auto start = NowNs();
  return PostBatch(worker, &wr, &wr, status) &&
         WaitCompletion(worker, wr.user_ctx, start, 1000, status);
}

bool TransferQueue(Queue& worker, bool write, const UmdkTransfer* transfers, std::uint32_t count,
                   UmdkControlStatus& status) {
  if (worker.poisoned || worker.control_pending || worker.target == nullptr || CurrentState().remote.handle() == nullptr ||
      transfers == nullptr || count == 0 || count > kUmdkMaxTransfers)
    return Fail(status, "invalid UMDK transfer queue");
  if (count == 1 && transfers[0].bytes > 0 && transfers[0].bytes <= 65536)
    return TransferOne(worker, write, transfers[0], status);
  std::uint32_t index = 0;
  std::uint64_t offset = 0;
  while (index < count) {
    if (!BuildTransfers(worker, write, transfers, count, index, offset, status)) return false;
    UmdkControlStatus submitted{};
    const bool success = SubmitQueue(worker, worker.requests.wrs, 8, 1000, submitted);
    if (!success) {
      status.cq_status = submitted.cq_status;
      status.cq_context = submitted.cq_context;
      errno = submitted.error_number;
      return Fail(status, submitted.stage, submitted.result);
    }
  }
  return true;
}

// The control Jetty has its own lock and never polls a data CQ.
bool TransferControl(bool write, const UmdkTransfer* transfers, std::uint32_t count,
                     UmdkControlStatus& status, std::uint32_t worker_index) {
  auto* control = FindQueue(kUmdkControlQueueIndex + worker_index);
  if (!control) return Fail(status, "control queue is unavailable");
  std::lock_guard<std::mutex> control_lock(active_session->control_mutexes[worker_index]);
  return TransferQueue(*control, write, transfers, count, status);
}

std::uint32_t TransferControlSync(bool write, const UmdkTransfer* transfers,
                                  std::uint32_t count, std::uint32_t worker_index) {
  UmdkControlStatus status{};
  const bool success = TransferControl(write, transfers, count, status, worker_index);
  if (!success)
    std::fprintf(stderr,
                 "UMDK_CONTROL_ERROR worker=%u write=%u stage=%s result=%d errno=%d cq_status=%d\n",
                 worker_index, write ? 1U : 0U, status.stage, status.result, status.error_number,
                 status.cq_status);
  return success ? 0 : 16;
}

}  // namespace kvaf::aicpu_urma::detail

namespace kvaf::aicpu_urma {
using namespace detail;
// Post and wait separately so the kernel can build the suffix while the
// immutable head chain and its descriptor source are still in flight.
std::uint32_t UmdkTransferPost(const UmdkContext* args, const UmdkTransfer* transfers,
                               std::uint32_t count, std::uint32_t worker_index) {
  if (!args || !transfers || !count || count > 8) return 16;
  auto session = FindSession(args->session); if (!session) return 16;
  std::shared_lock<std::shared_mutex> lock(session->mutex);
  SessionScope scope(*session);
  if (args->owner_pid != static_cast<std::uint64_t>(getpid()) || worker_index >= CurrentState().worker_count) return 16;
  std::lock_guard<std::mutex> control_lock(session->control_mutexes[worker_index]);
  auto* q = FindQueue(kUmdkControlQueueIndex + worker_index);
  if (!q || q->poisoned || q->control_count == q->control_flights.size() || !q->target || !CurrentState().remote.handle()) return 16;
  for (std::uint32_t i = 0; i < count; ++i) if (!transfers[i].bytes || transfers[i].bytes > 1024 * 1024) return 16;
  UmdkControlStatus status{};
  std::uint32_t index = 0; std::uint64_t offset = 0;
  auto& flight = q->control_flights[(q->control_head + q->control_count) % q->control_flights.size()];
  if (!BuildTransfers(*q, true, transfers, count, index, offset, status, &flight.requests) || index != count || offset) return 16;
  flight.context = flight.requests.wrs.back().user_ctx;
  flight.started = NowNs();
  // Even a partial post failure owns the WR/SGE arrays until queue destruction.
  q->control_pending = true;
  ++q->control_count;
  if (!PostBatch(*q, flight.requests.wrs.data(), &flight.requests.wrs.back(), status)) return 16;
  return 0;
}
std::uint32_t UmdkTransferPostHead(const UmdkContext* args, const UmdkTransfer* transfers,
                                std::uint32_t count, std::uint32_t worker_index) {
  if (!args || !transfers || count != 5) return 16;
  auto session = FindSession(args->session); if (!session) return 16;
  std::shared_lock<std::shared_mutex> lock(session->mutex);
  SessionScope scope(*session);
  if (args->owner_pid != static_cast<std::uint64_t>(getpid()) || worker_index >= CurrentState().worker_count) return 16;
  std::lock_guard<std::mutex> control_lock(session->control_mutexes[worker_index]);
  auto* q = FindQueue(kUmdkControlQueueIndex + worker_index);
  if (!q || q->poisoned || q->control_count == q->control_flights.size() || !q->target || !CurrentState().remote.handle()) return 16;
  auto& flight = q->control_flights[(q->control_head + q->control_count) % q->control_flights.size()];
  UmdkControlStatus status{};
  if (!BuildHead(*q, flight.head, transfers, status)) return 16;
  flight.context = flight.head.wrs.back().user_ctx;
  flight.started = NowNs();
  // Keep these arrays until CQ retirement, including a partially accepted post.
  q->control_pending = true;
  ++q->control_count;
  return PostBatch(*q, flight.head.wrs.data(), &flight.head.wrs.back(), status) ? 0 : 16;
}
std::uint32_t UmdkTransferWait(const UmdkContext* args, std::uint32_t worker_index) {
  if (!args) return 16;
  auto session = FindSession(args->session); if (!session) return 16;
  std::shared_lock<std::shared_mutex> lock(session->mutex);
  SessionScope scope(*session);
  if (args->owner_pid != static_cast<std::uint64_t>(getpid()) || worker_index >= CurrentState().worker_count) return 16;
  std::lock_guard<std::mutex> control_lock(session->control_mutexes[worker_index]);
  auto* q = FindQueue(kUmdkControlQueueIndex + worker_index);
  if (!q || q->poisoned || !q->control_pending) return 16;
  UmdkControlStatus status{};
  auto& flight = q->control_flights[q->control_head];
  if (!WaitCompletion(*q, flight.context, flight.started, 30000, status)) return 16;
  q->control_head = (q->control_head + 1) % q->control_flights.size();
  q->control_pending = --q->control_count != 0;
  return 0;
}

std::uint32_t UmdkTransferSync(const UmdkContext* args, bool write, const UmdkTransfer* transfers,
                               std::uint32_t count, std::uint32_t worker_index) {
  if (!args) return 16;
  auto session = FindSession(args->session);
  if (!session) return 16;
  std::shared_lock<std::shared_mutex> lock(session->mutex);
  SessionScope scope(*session);
  if (args->session != CurrentState().session ||
      args->owner_pid != static_cast<std::uint64_t>(getpid()) || worker_index >= CurrentState().worker_count)
    return 16;
  return TransferControlSync(write, transfers, count, worker_index);
}

}  // namespace kvaf::aicpu_urma
