#pragma once

#include <atomic>
#include <memory>
#include <thread>

#include "aiv_cpu_push_get_transport.h"

namespace kvaf::cpu_push::aiv {
class Worker {
 public:
  explicit Worker(std::unique_ptr<Transport> transport) : transport_(std::move(transport)) {}
  ~Worker();
  Status Start();
  Status Stop();
 private:
  void Run() noexcept;
  std::unique_ptr<Transport> transport_;
  std::thread thread_;
  std::atomic<bool> stop_{false};
};
}  // namespace kvaf::cpu_push::aiv
