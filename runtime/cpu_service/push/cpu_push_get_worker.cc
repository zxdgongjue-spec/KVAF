#include "cpu_service/push/cpu_push_get_worker.h"
#include "cpu_service/push/cpu_push_mailbox.h"

#include <cstdio>
#include <stdexcept>

namespace kvaf::cpu_push {
Worker::~Worker() {
  if (!Stop().ok()) {
    // Keep registered buffers and WR/SGL storage alive when queue destruction fails.
    (void)transport_.release();
  }
}
Status Worker::Start() {
  if (thread_.joinable() || stop_.load()) return Status::InvalidState("CPU push worker cannot restart");
  if (transport_->MailboxSequence() != 0)
    return Status::InvalidState("CPU push mailbox is not idle at startup");
  // Probe the payload connection before starting the worker.
  auto linked = transport_->Complete(0, Result::kPending);
  if (!linked.ok()) return linked;
  try { thread_ = std::thread(&Worker::Run, this); }
  catch (const std::exception& e) { return Status::Internal(e.what()); }
  return Status::OK();
}
Status Worker::Stop() {
  stop_.store(true, std::memory_order_release);
  if (thread_.joinable()) thread_.join();
  return transport_ ? transport_->Shutdown() : Status::OK();
}
void Worker::Run() {
  std::uint64_t last = 0;
  while (!stop_.load(std::memory_order_acquire)) {
    const auto sequence = transport_->MailboxSequence();
    if (!sequence || sequence == last) continue;
    if (!ValidMailboxSequence(sequence, last)) {
      (void)transport_->Complete(sequence, Result::kSequenceError);
      return;
    }
    last = sequence;
    Status status;
    try {
      status = transport_->ValidateRequest(sequence);
      if (!status.ok()) {
        // Header errors occur before data WRITE. Complete itself refuses any
        // poisoned/in-flight queue, so an unsafe transport cannot reuse slots.
        (void)transport_->Complete(sequence, Result::kInvalidRequest);
        std::fprintf(stderr, "CPU_PUSH: %s\n", status.message().c_str());
        return;
      }
      status = transport_->WriteBatch(&stop_);
      if (status.ok()) status = transport_->Complete(sequence, Result::kOk);
      else (void)transport_->Complete(sequence, Result::kTransportError);
    } catch (const std::exception& error) {
      // Larger user windows may exhaust CPU descriptor/SGE allocation. Keep
      // one failed execution from terminating the entire CPU service process.
      try { (void)transport_->Complete(sequence, Result::kTransportError); } catch (...) {}
      std::fprintf(stderr, "CPU_PUSH: window failed: %s\n", error.what());
      return;
    }
    if (!status.ok()) { std::fprintf(stderr, "CPU_PUSH: %s\n", status.message().c_str()); return; }
    transport_->PrintProfile();
  }
}
}  // namespace kvaf::cpu_push
