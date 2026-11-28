#include "cpu_hbm_write_probe.h"
#include "hbm_exporter.h"

#include <cstdio>
#include <memory>
#include <vector>

namespace {
using namespace kvaf;
using namespace kvaf::write_probe;

struct Hbm {
  std::unique_ptr<detail::Exporter> exporter = std::make_unique<detail::Exporter>();
  void* data{};
  bool sender_can_write{};

  ~Hbm() {
    if (sender_can_write || !exporter->Close().ok()) {
      std::fprintf(stderr, "HBM WRITE probe: completion unknown, skipping explicit HBM release\n");
      (void)exporter.release();
    } else if (data) {
      aclrtFree(data);
    }
  }
};

void Serve(const Socket& socket, const std::string& requested_eid) {
  const auto hello = socket.Read<Hello>();
  const auto layout = LayoutFor(hello);
  const auto payload = uint64_t(hello.rows) * hello.token_bytes;
  // Match AIV Scatter's registered workspace and verify the first byte
  // region after the payload, including requests that fill the window.
  const auto bytes = layout.bytes + 64;
  Hbm hbm;
  Require(aclrtMalloc(&hbm.data, bytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS,
          "allocate HBM WRITE target");
  Require(aclrtMemset(hbm.data, bytes, kGuard, bytes) == ACL_SUCCESS, "initialize HBM guard");
  Check(hbm.exporter->Open({hbm.data, bytes, DeviceKind::kNpu}, requested_eid, hello.cpu,
                          false, hello.jettys));
  socket.Send(Target{hbm.exporter->connection, hbm.exporter->descriptor});
  const auto cpu = socket.Read<offload::ConnectionDesc>();
  Require(std::memcmp(cpu.eid, hello.cpu.eid, sizeof(cpu.eid)) == 0, "CPU EID changed during setup");
  Check(hbm.exporter->Bind(cpu, "scatter_write_probe"));

  hbm.sender_can_write = true;
  socket.Send(Reply::Ready);
  const auto completion = socket.Read<Reply>();
  Require(completion == Reply::Complete || completion == Reply::Failed,
          "missing sender quiescence confirmation");
  hbm.sender_can_write = false;
  Require(completion == Reply::Complete, "CPU WRITE run failed");

  std::vector<uint8_t> actual(payload + 64);
  auto* staging = static_cast<const uint8_t*>(hbm.data) + layout.staging;
  Require(aclrtMemcpy(actual.data(), actual.size(), staging, actual.size(), ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS,
          "read HBM WRITE payload");
  for (uint32_t row = 0; row < hello.rows; ++row) {
    auto* data = actual.data() + uint64_t(row) * hello.token_bytes;
    for (uint32_t byte = 0; byte < hello.token_bytes; ++byte)
      if (data[byte] != PayloadByte(row, byte))
        throw std::runtime_error("HBM WRITE payload mismatch at row " + std::to_string(row));
  }
  Require(std::all_of(actual.begin() + payload, actual.end(), [](auto byte) { return byte == kGuard; }),
          "HBM WRITE guard mismatch");
  Check(hbm.exporter->Close());
  socket.Send(Reply::Verified);
  std::printf("CPU_HBM_WRITE_VERIFIED rows=%u payload_bytes=%llu\n", hello.rows,
              static_cast<unsigned long long>(payload));
}
}  // namespace

int main(int argc, char** argv) {
  using namespace kvaf;
  using namespace kvaf::write_probe;
  if (argc == 2 && std::string_view(argv[1]) == "--help") {
    std::puts("kvaf_hbm_write_probe_target --device-id N --npu-eid HEX [--listen HOST:PORT]");
    return 0;
  }
  try {
    const Args args(argc, argv, {"--device-id", "--npu-eid", "--listen"});
    const auto device = args.UInt("--device-id", "0", 0, INT32_MAX);
    const auto eid = args.Required("--npu-eid");
    uint8_t parsed[16]{};
    Require(detail::ParseEid(eid, parsed), "--npu-eid must be a nonzero 16-byte EID");
    Require(aclInit(nullptr) == ACL_SUCCESS, "initialize ACL");
    Require(aclrtSetDevice(device) == ACL_SUCCESS, "select NPU device");
    int listener_fd = -1;
    uint16_t port = 0;
    Check(hbm_read::Listen(args.Get("--listen", "127.0.0.1:29950"), &listener_fd, &port));
    const Socket listener(listener_fd);
    std::printf("CPU_HBM_WRITE_TARGET_READY device=%u npu_eid=%s port=%u\n",
                device, EidHex(parsed).c_str(), port);
    std::fflush(stdout);
    {
      const Socket peer(accept(listener.fd(), nullptr, nullptr));
      peer.SetTimeout();
      Serve(peer, eid);
    }
    Require(aclrtResetDevice(device) == ACL_SUCCESS && aclFinalize() == ACL_SUCCESS, "release ACL device");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "CPU_HBM_WRITE_TARGET_ERROR %s\n", e.what());
    return 1;
  }
}
