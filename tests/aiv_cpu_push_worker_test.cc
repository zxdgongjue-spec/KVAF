#include "cpu_service/push/aiv_cpu_push_get_worker.h"

#include <array>
#include <chrono>
#include <new>
#include <stdexcept>

namespace {
enum class Fault { kNone, kAllocate, kInFlight, kErrorCompletion, kNormalCompletion };
struct Session {
  Fault fault{};
  std::atomic<uint64_t> notify{}, done{}, error_done{};
  std::atomic<unsigned> completion_attempts{}, shutdowns{};
};
constexpr std::size_t kSessions = 5;
std::array<Session, kSessions> sessions;

void Check(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}
template <typename Predicate>
void WaitFor(Predicate ready, const char* message) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (!ready()) {
    Check(std::chrono::steady_clock::now() < deadline, message);
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
}
}  // namespace

// Link the production worker against scripted transports. No URMA contexts or
// queues are opened by this test.
namespace kvaf::cpu_push::aiv {
struct TransportTest {
  static std::unique_ptr<Transport> Create(std::size_t session) {
    auto transport = std::make_unique<Transport>();
    transport->session_ = session;
    return transport;
  }
};

Transport::~Transport() = default;
std::uint64_t Transport::MailboxSequence() { return sessions[session_].notify.load(); }
Status Transport::ReadDescriptor(std::uint64_t) { return Status::OK(); }
Status Transport::WriteBatch(const std::atomic<bool>*) {
  switch (sessions[session_].fault) {
    case Fault::kAllocate:
    case Fault::kErrorCompletion:
      throw std::bad_alloc();
    case Fault::kInFlight:
      throw 1;  // Exercise the catch-all after a partial submission.
    default:
      return Status::OK();
  }
}
Status Transport::Complete(std::uint64_t sequence, Result result) {
  auto& session = sessions[session_];
  ++session.completion_attempts;
  if (result == Result::kOk) {
    if (session.fault == Fault::kNormalCompletion) throw std::bad_alloc();
    session.done.store(sequence);
    return Status::OK();
  }
  Check(result == Result::kTransportError, "unexpected error completion result");
  if (session.fault == Fault::kInFlight) return Status::InvalidState("WRITE remains in flight");
  if (session.fault == Fault::kErrorCompletion) throw std::bad_alloc();
  session.error_done.store(sequence);
  return Status::OK();
}
void Transport::PrintProfile() const {}
Status Transport::Shutdown() {
  ++sessions[session_].shutdowns;
  return Status::OK();
}
}  // namespace kvaf::cpu_push::aiv

int main() {
  using kvaf::cpu_push::aiv::TransportTest;
  using kvaf::cpu_push::aiv::Worker;
  sessions[1].fault = Fault::kAllocate;
  sessions[2].fault = Fault::kInFlight;
  sessions[3].fault = Fault::kErrorCompletion;
  sessions[4].fault = Fault::kNormalCompletion;
  std::array<std::unique_ptr<Worker>, kSessions> workers;
  for (std::size_t i = 0; i < workers.size(); ++i) {
    workers[i] = std::make_unique<Worker>(TransportTest::Create(i));
    Check(workers[i]->Start().ok(), "start AIV CPU Push worker");
  }

  sessions[0].notify = 1;
  WaitFor([] { return sessions[0].done == 1; }, "healthy session did not complete its first request");
  for (std::size_t i = 1; i < sessions.size(); ++i) sessions[i].notify = 10 + i;
  WaitFor([] {
    return sessions[1].error_done == 11 && sessions[2].completion_attempts &&
           sessions[3].completion_attempts && sessions[4].completion_attempts;
  }, "failed sessions did not reach their completion paths");
  for (const auto& session : sessions) Check(!session.shutdowns, "worker released transport before STOP");

  sessions[0].notify = 2;
  WaitFor([] { return sessions[0].done == 2; }, "failed worker interfered with another session");
  for (auto& worker : workers) Check(worker->Stop().ok(), "stop and retire worker");
  for (std::size_t i = 1; i < sessions.size(); ++i) {
    const auto& session = sessions[i];
    Check(session.completion_attempts == 1 && session.shutdowns == 1, "failed session retried Done or skipped STOP");
    Check(session.done == 0 && session.error_done == (i == 1 ? 11 : 0), "unsafe or missing completion");
  }
}
