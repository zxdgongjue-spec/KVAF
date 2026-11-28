#include "batch_put_submit.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>
#include <unistd.h>

namespace {
constexpr aclError kInjectedError = 7;
struct Faults {
  bool reset{}, accept_failed_reset{}, launch{}, accept_failed_launch{}, copy{}, sync{}, report{};
} faults;
std::vector<std::function<void()>> tasks;
std::vector<std::string> calls;
uint32_t* attempted_observer{};

void Check(bool condition, const char* message) {
  if (!condition) { std::fprintf(stderr, "FAIL: %s\n", message); std::exit(1); }
}
void WriteSuccess(const KvafExecuteBatchPutKernelArgs& args) {
  auto* reports = reinterpret_cast<KvafBatchPutCoreStatus*>(args.core_status);
  for (uint32_t core = 0; core < args.aiv_core_count; ++core) {
    reports[core] = {};
    reports[core].magic = KVAF_AIV_BATCH_PUT_STATUS_MAGIC;
    reports[core].processed_request_count =
        uint64_t(args.row_count) * (core + 1) / args.aiv_core_count -
        uint64_t(args.row_count) * core / args.aiv_core_count;
    reports[core].failed_request_index = UINT64_MAX;
  }
}
struct Invocation {
  std::array<KvafBatchPutCoreStatus, 2> device{}, host{};
  KvafExecuteBatchPutLaunchArgs args{};
  uint32_t attempted{99};
  uint64_t submit_ns{}, completion_ns{};
  aclrtStream stream{reinterpret_cast<aclrtStream>(1)};
  Invocation() {
    Check(tasks.empty(), "previous stream must be drained before reuse");
    faults = {};
    calls.clear();
    args.request = {1, 2, 3, 4, reinterpret_cast<uint64_t>(device.data()), 512, 5, 2};
    args.channel_entity = 1;
    args.queue_state = 2;
    args.jettys_per_core = 2;
    // Deliberately seed a valid *previous* report with exactly the same shape.
    WriteSuccess(args.request);
    attempted_observer = &attempted;
  }
  int Run() {
    return KvafExecuteBatchPutSubmitSync(args, stream, host.data(), host.size(),
                                         &attempted, &submit_ns, &completion_ns);
  }
  void Drain() { Check(aclrtSynchronizeStream(stream) == ACL_SUCCESS, "drain failed"); }
};
}  // namespace

extern "C" aclError aclrtMemsetAsync(void* dst, std::size_t capacity, int value,
                                      std::size_t bytes, aclrtStream) {
  calls.emplace_back("reset");
  Check(bytes <= capacity, "reset bounds");
  if (!faults.reset || faults.accept_failed_reset)
    tasks.emplace_back([=] { std::memset(dst, value, bytes); });
  return faults.reset ? kInjectedError : ACL_SUCCESS;
}
extern "C" aclError aclrtMemcpyAsync(void* dst, std::size_t capacity, const void* src,
                                      std::size_t bytes, int kind, aclrtStream) {
  calls.emplace_back("copy");
  Check(bytes <= capacity && kind == ACL_MEMCPY_DEVICE_TO_HOST, "copy bounds/direction");
  if (faults.copy) return kInjectedError;
  tasks.emplace_back([=] { std::memcpy(dst, src, bytes); });
  return ACL_SUCCESS;
}
extern "C" aclError aclrtSynchronizeStream(aclrtStream) {
  calls.emplace_back("sync");
  if (faults.sync) { faults.sync = false; return kInjectedError; }
  for (auto& task : tasks) task();
  tasks.clear();
  return ACL_SUCCESS;
}
extern "C" aclrtBinary aclrtCreateBinary(const void*, std::size_t) {
  return reinterpret_cast<void*>(1);
}
extern "C" aclError aclrtBinaryLoad(aclrtBinary, aclrtBinHandle* out) {
  *out = reinterpret_cast<void*>(2); return ACL_SUCCESS;
}
extern "C" aclError aclrtDestroyBinary(aclrtBinary) { return ACL_SUCCESS; }
extern "C" aclError aclrtBinaryGetFunction(aclrtBinHandle, const char*, aclrtFuncHandle* out) {
  *out = reinterpret_cast<void*>(3); return ACL_SUCCESS;
}
extern "C" aclError aclrtLaunchKernelWithHostArgs(aclrtFuncHandle, std::uint32_t,
    aclrtStream, const aclrtLaunchKernelCfg*, void* arguments, std::size_t bytes,
    void*, std::size_t) {
  calls.emplace_back("launch");
  Check(attempted_observer && *attempted_observer == 1,
        "launch must be marked before entering ACL, including error returns");
  Check(bytes == sizeof(KvafExecuteBatchPutLaunchArgs), "unchanged launch ABI");
  const auto args = *static_cast<KvafExecuteBatchPutLaunchArgs*>(arguments);
  const bool invalid_report = faults.report;
  if (!faults.launch || faults.accept_failed_launch) {
    tasks.emplace_back([=] {
      auto* report = reinterpret_cast<KvafBatchPutCoreStatus*>(args.request.core_status);
      Check(report[0].magic == 0, "same-stream reset must precede this kernel");
      WriteSuccess(args.request);
      if (invalid_report) report[0].result = KVAF_BATCH_PUT_CORE_CQ_ERROR;
    });
  }
  return faults.launch ? kInjectedError : ACL_SUCCESS;
}

int main() {
  {
    Invocation invocation;
    Check(invocation.Run() == KVAF_BATCH_PUT_RUNTIME_ERROR, "unloaded kernel must fail");
    Check(invocation.attempted == 0, "loader validation is not a launch attempt");
    Check(calls == std::vector<std::string>{"reset"}, "validation must not call launch");
    invocation.Drain();
  }
  const auto binary = std::filesystem::temp_directory_path() /
      ("kvaf-put-submit-" + std::to_string(getpid()) + ".o");
  { std::ofstream file(binary, std::ios::binary); file << "fake kernel"; }
  const auto loaded = KvafExecuteBatchPutLoadKernel(binary.c_str());
  std::filesystem::remove(binary);
  Check(loaded == KVAF_BATCH_PUT_SUCCESS, "fake kernel load");
  {
    Invocation invocation;
    Check(invocation.Run() == KVAF_BATCH_PUT_SUCCESS, "successful Put");
    Check(invocation.attempted == 1, "successful Put is marked");
    Check(calls == std::vector<std::string>{"reset", "launch", "copy", "sync"},
          "success must use one asynchronous reset and one synchronization");
    Check(invocation.host[0].processed_request_count == 2 &&
          invocation.host[1].processed_request_count == 3, "all core reports copied");
  }
  for (bool accepted : {false, true}) {
    Invocation invocation;
    faults.reset = true;
    faults.accept_failed_reset = accepted;
    Check(invocation.Run() == KVAF_BATCH_PUT_RUNTIME_ERROR, "reset failure surfaced");
    Check(invocation.device[0].magic == KVAF_AIV_BATCH_PUT_STATUS_MAGIC,
          "previous successful report is still present before drain");
    Check(invocation.attempted == 0, "old report cannot authorize recovery success");
    Check(calls == std::vector<std::string>{"reset"}, "reset failure must not launch/read");
    invocation.Drain();
  }
  for (bool accepted : {false, true}) {
    Invocation invocation;
    faults.launch = true;
    faults.accept_failed_launch = accepted;
    Check(invocation.Run() == KVAF_BATCH_PUT_RUNTIME_ERROR, "launch failure surfaced");
    Check(invocation.attempted == 1, "ambiguous launch failure retains its attempt");
    invocation.Drain();
    Check(invocation.device[0].magic == (accepted ? KVAF_AIV_BATCH_PUT_STATUS_MAGIC : 0),
          "drained report describes this launch, never the previous one");
  }
  {
    Invocation invocation;
    faults.copy = true;
    Check(invocation.Run() == KVAF_BATCH_PUT_RUNTIME_ERROR, "D2H failure surfaced");
    Check(invocation.attempted == 1 && !tasks.empty(), "D2H failure retains pending work");
    invocation.Drain();
    Check(invocation.device[0].magic == KVAF_AIV_BATCH_PUT_STATUS_MAGIC,
          "device completion remains recoverable after D2H failure");
  }
  {
    Invocation invocation;
    faults.sync = true;
    Check(invocation.Run() == KVAF_BATCH_PUT_RUNTIME_ERROR, "sync failure surfaced");
    Check(invocation.attempted == 1 && !tasks.empty(), "sync failure retains pending work");
    invocation.Drain();
    Check(invocation.host[0].magic == KVAF_AIV_BATCH_PUT_STATUS_MAGIC,
          "pending copy finishes on successful recovery sync");
  }
  {
    Invocation invocation;
    faults.report = true;
    Check(invocation.Run() == KVAF_BATCH_PUT_KERNEL_ERROR, "CQ error is never success");
    Check(invocation.attempted == 1 && tasks.empty(), "stream completion differs from WR success");
  }
  std::puts("AIV Put submission fault checks passed");
}
