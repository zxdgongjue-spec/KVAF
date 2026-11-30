#include "aiv_cpu_push_get_worker.h"
#include "cpu_push_mailbox.h"

#include <cstdio>
#include <exception>

namespace kvaf::cpu_push::aiv {
Worker::~Worker() {
  if (!Stop().ok()) {
    // Keep registered buffers and WR/SGL storage alive when queue destruction fails.
    (void)transport_.release();
  }
}
Status Worker::Start() {
  if (thread_.joinable() || stop_.load()) return Status::InvalidState("CPU push worker cannot restart");
  try { thread_ = std::thread(&Worker::Run, this); }
  catch (const std::exception& e) { return Status::Internal(e.what()); }
  return Status::OK();
}
Status Worker::Stop() {
  stop_.store(true, std::memory_order_release);
  if (thread_.joinable()) thread_.join();
  return transport_ ? transport_->Shutdown() : Status::OK();
}
void Worker::Run() noexcept {
  std::uint64_t last = 0, sequence = 0;
  const char* phase = "bind_worker";
  bool request_needs_completion = false;
  const auto report = [&](const char* operation, const char* reason) {
    std::fprintf(stderr,
        "[KVAF_CPU] CPU_PUSH_WORKER_FAILED session=%llu phase=%s last_sequence=%llu sequence=%llu reason=%s\n",
        static_cast<unsigned long long>(transport_->session()), operation,
        static_cast<unsigned long long>(last), static_cast<unsigned long long>(sequence), reason);
  };
  const auto complete_error = [&](Result result) noexcept {
    try {
      const auto status = transport_->Complete(sequence, result);
      if (!status.ok()) report("write_error_completion", status.message().c_str());
    } catch (const std::exception& error) {
      report("write_error_completion", error.what());
    } catch (...) {
      report("write_error_completion", "unknown exception");
    }
  };
  try {
    transport_->BindWorker();
    while (!stop_.load(std::memory_order_acquire)) {
      phase = "read_notify";
      sequence = transport_->MailboxSequence();
      if (!sequence || sequence == last) continue;
      if (!ValidMailboxSequence(sequence, last)) {
        report("validate_sequence", "invalid notify sequence");
        complete_error(Result::kSequenceError);
        return;
      }
      last = sequence;
      request_needs_completion = true;
      phase = "read_descriptor";
      auto status = transport_->ReadDescriptor(sequence);
      if (!status.ok()) {
        report(phase, status.message().c_str());
        complete_error(Result::kInvalidRequest);
        return;
      }
      phase = "write_payload";
      status = transport_->WriteBatch(&stop_);
      if (!status.ok()) { report(phase, status.message().c_str()); return; }
      // A failed or throwing completion may already have posted its Done WR.
      request_needs_completion = false;
      phase = "write_completion";
      status = transport_->Complete(sequence, Result::kOk);
      if (!status.ok()) { report(phase, status.message().c_str()); return; }
      phase = "print_profile";
      transport_->PrintProfile();
    }
    return;
  } catch (const std::exception& error) {
    report(phase, error.what());
  } catch (...) {
    report(phase, "unknown exception");
  }
  if (request_needs_completion) complete_error(Result::kTransportError);
  // STOP owns teardown and keeps registered buffers alive until the queues retire.
}
}  // namespace kvaf::cpu_push::aiv
