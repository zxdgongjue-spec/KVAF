#include "cpu_hbm_write_probe.h"

#include <array>
#include <cerrno>
#include <cstdio>
#include <dlfcn.h>
#include <fstream>
#include <memory>
#include <numeric>
#include <random>
#include <vector>

#include "batch_get_profile.h"
#include "cpu_service/push/aiv_cpu_push_get_transport.h"
#include "memory/cpu_ddr_allocation.h"

namespace kvaf::cpu_push::aiv {
// Prepare and submit through the production Scatter transport. The timed
// loop submits only prepared payload WRITE requests and polls their CQEs.
struct TransportTest {
  static void Prepare(Transport& t, const std::vector<uint64_t>& offsets, uint32_t rows,
                      uint32_t sgl, uint32_t max_write_bytes) {
    using write_probe::Check;
    using write_probe::Require;
    if (!offsets.empty()) {
      if (sgl) {
        Require(sgl <= t.max_sge_, "--sgl exceeds the selected UB device's SGE limit");
        t.max_sge_ = sgl;
      }
      if (max_write_bytes) t.max_bytes_ = std::min(t.max_bytes_, max_write_bytes);
      auto* request = reinterpret_cast<Request*>(t.memory_);
      request->count = rows;
      request->reserved = kBatchDoneOnly;
      auto* addresses = reinterpret_cast<uint64_t*>(t.memory_ + t.layout_.descriptor);
      for (uint32_t row = 0; row < rows; ++row) addresses[row] = t.source_->seg.ubva.va + offsets[row];
      Check(t.PrepareWrites(rows));
      for (auto& plan : t.prepared_)
        for (auto& queue : plan->queues)
          for (const auto& post : queue.posts) t.RefreshPrepared(queue, post);
      return;
    }

    if (max_write_bytes) t.max_gather_write_bytes_ = std::min(t.max_gather_write_bytes_, max_write_bytes);
    Require(t.max_gather_write_bytes_ > 0, "selected UB device has no contiguous WRITE capability");
    std::array<uint64_t, kMaxJettyCount> current{}, ends{};
    for (uint32_t q = 0; q < t.jetty_count_; ++q) {
      const auto range = JettyRange({0, rows}, q, t.jetty_count_);
      current[q] = uint64_t(range.begin) * t.token_bytes_;
      ends[q] = uint64_t(range.end) * t.token_bytes_;
    }
    while (current != ends) {
      auto plan = std::make_unique<Transport::PreparedWrite>();
      for (uint32_t q = 0; q < t.jetty_count_; ++q) {
        auto& queue = plan->queues[q];
        auto& offset = current[q];
        for (uint32_t wr = 0; offset < ends[q] && wr < 8192; ++wr) {
          const auto bytes = static_cast<uint32_t>(std::min<uint64_t>(ends[q] - offset, t.max_gather_write_bytes_));
          queue.local.push_back({t.source_->seg.ubva.va + offset, bytes, t.source_, nullptr});
          t.AppendPrepared(queue, q, t.hbm_base_ + t.layout_.staging + offset, bytes, 1);
          offset += bytes;
        }
      }
      t.SealPrepared(*plan);
      t.prepared_.push_back(std::move(plan));
    }
  }

  static void Describe(const Transport& t, uint64_t payload, bool scattered) {
    std::size_t wrs = 0, posts = 0;
    uint64_t bytes = 0;
    const auto low = t.hbm_base_ + t.layout_.staging;
    for (const auto& plan : t.prepared_) {
      for (const auto& queue : plan->queues) {
        wrs += queue.wrs.size();
        posts += queue.posts.size();
        for (const auto& dst : queue.remote) {
          write_probe::Require(SourceRange(low, payload, dst.addr, dst.len), "plan contains a non-payload WRITE");
          bytes += dst.len;
        }
      }
    }
    write_probe::Require(wrs && bytes == payload, "plan does not cover the payload");
    std::printf("CPU_HBM_WRITE_PLAN payload_wrs=%zu posts=%zu waves=%zu max_sge=%u max_write_bytes=%u "
                "post_batch_wrs=%u\n", wrs, posts, t.prepared_.size(), scattered ? t.max_sge_ : 1,
                scattered ? t.max_bytes_ : t.max_gather_write_bytes_, t.post_batch_wrs_);
  }

  static uint64_t Measure(Transport& t) {
    uint64_t first_post = 0;
    for (uint64_t wave = 0; wave < t.prepared_.size(); ++wave) {
      auto& plan = *t.prepared_[wave];
      write_probe::Check(t.BeginPrepared(plan, wave + 1));
      write_probe::Check(t.PostPrepared(plan, false, &first_post));
      write_probe::Check(t.DrainPrepared());
    }
    const auto end = BatchGetProfileNowNs();
    write_probe::Require(first_post && end > first_post, "invalid payload WRITE interval");
    return end - first_post;
  }
};
}  // namespace kvaf::cpu_push::aiv

namespace {
using namespace kvaf;
using namespace kvaf::write_probe;
using cpu_push::aiv::Transport;
using cpu_push::aiv::TransportTest;

struct Source {
  bool owns_urma{};
  urma_context_t* context{};
  urma_target_seg_t* segment{};
  urma_token_id_t* token{};
  void* data{};
  std::size_t mapped{};
  std::unique_ptr<Transport> transport = std::make_unique<Transport>();

  ~Source() {
    // If queue deletion fails the process must not free possibly live DMA
    // backing before it exits.
    if (!transport->Shutdown().ok()) {
      std::fprintf(stderr, "HBM WRITE probe: sender DMA resources retained until process exit\n");
      (void)transport.release();
      return;
    }
    if (segment && urma_unregister_seg(segment)) return;
    if (token && urma_free_token_id(token)) return;
    if (!ReleaseCpuDdr(data, mapped).ok()) return;
    if (context && urma_delete_context(context)) return;
    if (owns_urma) urma_uninit();
  }

  void Open(const std::string& device, uint32_t index) {
    urma_init_attr_t init{};
    const auto rc = urma_init(&init);
    Require(rc == URMA_SUCCESS || rc == EEXIST || rc == -EEXIST, "initialize URMA");
    owns_urma = rc == URMA_SUCCESS;
    bool matches = false;
    const auto enumerated = urma::EnumerateEndpoints(urma::NativeApi{}, device.c_str(), index,
        [&](auto* dev, const auto& info) {
          context = urma_create_context(dev, info.eid_index);
          matches = context && std::equal(info.eid.raw, info.eid.raw + 16, context->eid.raw);
          return true;
        });
    Require(enumerated && context && matches, "open exact CPU UB device and EID index");
  }

  void Register(CpuMemoryPageMode pages, uint64_t bytes, uint32_t token_value) {
    Require(bytes <= SIZE_MAX, "DDR source exceeds host address size");
    Check(AllocateCpuDdr(pages, static_cast<std::size_t>(bytes), data, mapped));
    token = urma_alloc_token_id(context);
    Require(token != nullptr, "allocate DDR token");
    urma_seg_cfg_t cfg{};
    cfg.va = reinterpret_cast<uint64_t>(data);
    cfg.len = bytes;
    cfg.token_id = token;
    cfg.token_value.token = token_value;
    cfg.flag.bs.token_policy = URMA_TOKEN_PLAIN_TEXT;
    cfg.flag.bs.access = 1U;
    cfg.flag.bs.token_id_valid = 1;
    segment = urma_register_seg(context, &cfg);
    Require(segment && cpu_push::SourceRange(segment->seg.ubva.va, segment->seg.len, cfg.va, bytes) &&
            segment->seg.ubva.va == cfg.va && !segment->seg.attr.bs.non_pin, "register exact pinned DDR source range");
  }
};

void FillSource(Source& source, const Hello& hello, const std::vector<uint64_t>& offsets) {
  for (uint32_t row = 0; row < hello.rows; ++row) {
    const auto offset = offsets.empty() ? uint64_t(row) * hello.token_bytes : offsets[row];
    auto* dst = static_cast<uint8_t*>(source.data) + offset;
    for (uint32_t byte = 0; byte < hello.token_bytes; ++byte) dst[byte] = PayloadByte(row, byte);
  }
}

offload::ConnectionDesc OpenTransport(Source& source, const Hello& hello, const Target& target,
                                      uint64_t ddr_bytes) {
  const auto& memory = target.memory;
  const auto& npu = target.connection;
  Require(memory.token == hello.cpu.token && npu.token == memory.token &&
          memory.segment_bytes == sizeof(urma_seg_t) && npu.key_bytes == 32 && npu.tp && npu.psn &&
          memory.bytes >= LayoutFor(hello).bytes, "invalid NPU WRITE target");
  peer::OpenAivCpuPushJettyRequest request{};
  auto& setup = request.base;
  request.payload_jettys = hello.jettys;
  setup.token_value = memory.token;
  setup.session_id = 1;
  setup.source_bytes = ddr_bytes;
  setup.hbm_base = memory.base;
  setup.hbm_bytes = memory.bytes;
  setup.npu_tp = npu.tp;
  setup.npu_psn = npu.psn;
  setup.token_bytes = hello.token_bytes;
  setup.workers = 1;
  setup.segment_bytes = memory.segment_bytes;
  std::memcpy(setup.eid, npu.eid, sizeof(setup.eid));
  std::memcpy(setup.segment, memory.segment, memory.segment_bytes);
  for (uint32_t q = 0; q < hello.jettys; ++q) {
    auto& key = request.Channel(q);
    key.bytes = npu.key_bytes;
    std::memcpy(key.key, npu.key[q], key.bytes);
  }
  const auto query = reinterpret_cast<urma::GetTpList>(dlsym(RTLD_DEFAULT, "urma_get_tp_list"));
  const auto import = reinterpret_cast<urma::ImportJettyEx>(dlsym(RTLD_DEFAULT, "urma_import_jetty_ex"));
  peer::OpenAivCpuPushJettyResponse response{};
  Check(source.transport->Initialize(source.context, source.segment, request, query, import, 2, &response));
  auto local = hello.cpu;
  local.tp = response.base.cpu_tp;
  local.psn = response.base.cpu_psn;
  local.key_bytes = response.Channel(0).bytes;
  for (uint32_t q = 0; q < hello.jettys; ++q)
    std::memcpy(local.key[q], response.Channel(q).key, local.key_bytes);
  return local;
}

void PrintResults(std::vector<uint64_t> elapsed, uint64_t payload, const std::string& csv) {
  if (!csv.empty()) {
    std::ofstream output(csv);
    Require(output.good(), "open probe CSV " + csv);
    output << "sample,payload_bytes,first_post_to_last_cqe_ns,payload_GBps\n";
    for (std::size_t i = 0; i < elapsed.size(); ++i)
      output << i << ',' << payload << ',' << elapsed[i] << ',' << double(payload) / elapsed[i] << '\n';
    output.close();
    Require(output.good(), "write probe CSV " + csv);
  }
  const auto total = std::accumulate(elapsed.begin(), elapsed.end(), 0.0);
  std::sort(elapsed.begin(), elapsed.end());
  const auto percentile = [&](unsigned p) { return double(elapsed[(p * elapsed.size() + 99) / 100 - 1]); };
  const auto p50 = percentile(50), p90 = percentile(90), p99 = percentile(99);
  std::printf("CPU_HBM_WRITE_RESULT scope=first_payload_post_to_last_payload_cqe samples=%zu "
              "payload_bytes=%llu mean_GBps=%.3f p50_us=%.3f p90_us=%.3f p99_us=%.3f "
              "p50_GBps=%.3f p99_latency_GBps=%.3f verified=1\n", elapsed.size(),
              static_cast<unsigned long long>(payload), double(payload) * elapsed.size() / total,
              p50 / 1000, p90 / 1000, p99 / 1000, double(payload) / p50, double(payload) / p99);
}

void Run(const Args& args) {
  const auto device = args.Required("--ub-device");
  const auto index = args.UInt("--eid-index", nullptr, 0, UINT32_MAX - 1);
  const auto layout = args.Get("--source-layout", "contiguous");
  Require(layout == "contiguous" || layout == "sgl", "--source-layout must be contiguous or sgl");
  const bool scattered = layout == "sgl";
  const auto warmup = args.UInt("--warmup", "5", 0, 1000000);
  const auto iterations = args.UInt("--iterations", "100", 1, 1000000);
  Hello hello;
  hello.rows = args.UInt("--rows", "8192", 1, kDefaultGetWindow);
  hello.token_bytes = args.UInt("--token-bytes", "656", 1, UINT16_MAX);
  hello.jettys = args.UInt("--jettys", "4", 1, offload::kChannelCount);
  hello.cpu.token = std::random_device{}() | 1U;
  (void)LayoutFor(hello);
  const auto payload = uint64_t(hello.rows) * hello.token_bytes;
  auto pages = CpuMemoryPageMode::kTransparentHugePage;
  const auto page_mode = args.Get("--memory-page-mode", "thp");
  Require(ParseCpuMemoryPageMode(page_mode, pages), "invalid --memory-page-mode");
  const auto sgl = args.UInt("--sgl", "0", 0, 16);
  const auto write_bytes = args.UInt("--write-bytes", "0", 0, UINT32_MAX);
  const auto source_stride = args.UInt("--source-stride", "0", 0, UINT32_MAX);
  const auto source_slots = args.UInt("--source-slots", "0", 0, UINT32_MAX);
  Require(scattered || (!sgl && !source_stride && !source_slots),
          "--sgl, --source-stride and --source-slots require --source-layout sgl");
  const auto stride = scattered ? (source_stride ? source_stride : std::max(4096U, 2 * hello.token_bytes))
                                : hello.token_bytes;
  const auto slots = source_slots ? source_slots : hello.rows;
  const auto ddr_bytes = uint64_t(slots) * stride;
  std::vector<uint64_t> offsets;
  if (scattered) {
    Require(stride > hello.token_bytes && slots >= hello.rows, "SGL needs disjoint source slots for all rows");
    offsets.reserve(hello.rows);
    std::vector<uint32_t> order(slots);
    std::iota(order.begin(), order.end(), 0U);
    std::mt19937 random(20261128);
    std::shuffle(order.begin(), order.end(), random);
    for (uint32_t row = 0; row < hello.rows; ++row) offsets.push_back(uint64_t(order[row]) * stride);
  }
  Source source;
  source.Open(device, index);
  source.Register(pages, ddr_bytes, hello.cpu.token);
  FillSource(source, hello, offsets);
  std::memcpy(hello.cpu.eid, source.context->eid.raw, sizeof(hello.cpu.eid));

  const Socket socket(hbm_read::Connect(args.Get("--peer", "127.0.0.1:29950")));
  socket.SetTimeout();
  socket.Send(hello);
  const auto target = socket.Read<Target>();
  const auto local = OpenTransport(source, hello, target, ddr_bytes);
  TransportTest::Prepare(*source.transport, offsets, hello.rows, sgl, write_bytes);
  std::printf("CPU_HBM_WRITE_CONFIG ub_device=%s eid_index=%u cpu_eid=%s npu_eid=%s "
              "source_layout=%s rows=%u token_bytes=%u jettys=%u source_stride=%u source_slots=%u "
              "ddr_bytes=%llu memory_page_mode=%s warmup=%u\n",
              device.c_str(), index, EidHex(hello.cpu.eid).c_str(), EidHex(target.connection.eid).c_str(),
              layout.c_str(), hello.rows, hello.token_bytes, hello.jettys, stride, slots,
              static_cast<unsigned long long>(ddr_bytes), page_mode.c_str(), warmup);
  TransportTest::Describe(*source.transport, payload, scattered);
  std::vector<uint64_t> samples;
  samples.reserve(iterations);
  socket.Send(local);
  Require(socket.Read<Reply>() == Reply::Ready, "NPU target did not confirm Jetty binding");
  try {
    for (uint32_t i = 0; i < warmup; ++i) (void)TransportTest::Measure(*source.transport);
    for (uint32_t i = 0; i < iterations; ++i) samples.push_back(TransportTest::Measure(*source.transport));
  } catch (...) {
    if (source.transport->Shutdown().ok()) {
      try { socket.Send(Reply::Failed); } catch (...) {}
    }
    throw;
  }
  Check(source.transport->Shutdown());
  socket.Send(Reply::Complete);
  Require(socket.Read<Reply>() == Reply::Verified, "NPU target did not verify WRITE payload");
  PrintResults(std::move(samples), payload, args.Get("--csv"));
}
}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--help") {
    std::puts("kvaf_hbm_write_probe_sender --ub-device NAME --eid-index N [--peer HOST:PORT]\n"
              "  [--source-layout contiguous|sgl] [--rows N] [--token-bytes N] [--jettys 1..4]\n"
              "  [--sgl N] [--source-stride BYTES] [--source-slots N] [--write-bytes BYTES]\n"
              "  [--warmup N] [--iterations N] [--memory-page-mode MODE] [--csv PATH]");
    return 0;
  }
  try {
    Run(kvaf::write_probe::Args(argc, argv,
        {"--ub-device", "--eid-index", "--peer", "--source-layout", "--rows", "--token-bytes",
         "--jettys", "--sgl", "--source-stride", "--source-slots", "--write-bytes", "--warmup",
         "--iterations", "--memory-page-mode", "--csv"}));
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "CPU_HBM_WRITE_SENDER_ERROR %s\n", e.what());
    return 1;
  }
}
