#include "cpu_gather_executor.h"
#include "gather_profile_trace.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <vector>

using namespace kvaf;
using namespace kvaf::peer;

#define CHECK(value) do { if (!(value)) { \
  std::cerr << "line " << __LINE__ << ": " #value "\n"; std::abort(); \
} } while (false)

namespace {

constexpr std::uint32_t kTokenBytes = 64U;
constexpr std::uint32_t kRows = 1024U;
constexpr std::uint32_t kChunkBytes = 4096U;
constexpr std::size_t kThreads = 4U;

struct alignas(64) CacheLine { std::uint8_t bytes[64]; };

struct Fixture {
  std::vector<std::uint8_t> source = std::vector<std::uint8_t>(kRows * kTokenBytes);
  std::vector<CacheLine> workspace = std::vector<CacheLine>(
      (source.size() + GatherDescriptorBytes(kRows, true) + sizeof(GatherControl) + 63U) / 64U);
  GatherControl control{};
  std::atomic<bool> stop{false};

  Fixture() { std::iota(source.begin(), source.end(), std::uint8_t{0}); }

  std::uint64_t Base() const { return reinterpret_cast<std::uint64_t>(workspace.data()); }
  GatherDescriptorHeader* Header() {
    return reinterpret_cast<GatherDescriptorHeader*>(Base() + source.size());
  }
  std::uint64_t Descriptor() { return reinterpret_cast<std::uint64_t>(Header()); }
  std::uint64_t WorkspaceBytes() const { return workspace.size() * sizeof(CacheLine); }

  void Prepare(std::uint64_t magic = kGatherDescriptorMagic, bool reversed = false) {
    auto& header = *Header();
    header = {magic, header.sequence + 1U, Base(), kRows, kRows * kTokenBytes,
              magic == kGatherDescriptorMagic ? 0U : kChunkBytes, kTokenBytes, 0U};
    const bool grouped = magic == kGatherChunkedPullMagic || magic == kGatherPreparedPullMagic;
    if (grouped) {
      const auto plan = GatherPullPlan::MakeChunked(kRows, kTokenBytes, 6U, 32U);
      std::memcpy(reinterpret_cast<void*>(Descriptor() + sizeof(header)), &plan, sizeof(plan));
    }
    auto* spans = reinterpret_cast<GatherSpan*>(Descriptor() + GatherPrefixHeaderBytes(grouped ||
        magic == kGatherHead256Magic));
    for (std::uint32_t row = 0; row < kRows; ++row) {
      const auto index = reversed ? kRows - 1U - row : row;
      spans[row] = {reinterpret_cast<std::uint64_t>(source.data() + index * kTokenBytes), kTokenBytes, 0U};
    }
    control.suffix_sequence = grouped ? kRows : header.sequence;
  }

  void CheckOutput(bool reversed = false) const {
    const auto* output = reinterpret_cast<const std::uint8_t*>(workspace.data());
    for (std::uint32_t row = 0; row < kRows; ++row) {
      const auto index = reversed ? kRows - 1U - row : row;
      CHECK(std::equal(source.begin() + index * kTokenBytes,
                       source.begin() + (index + 1U) * kTokenBytes, output + row * kTokenBytes));
    }
  }
};

void CheckDurations(const CpuGatherThreadProfile& profile) {
  CHECK(profile.start_ns <= profile.copy_done_ns && profile.copy_done_ns <= profile.done_ns);
  CHECK(profile.source_copy_ns + profile.address_wait_ns + profile.group_wait_ns <=
        profile.copy_done_ns - profile.start_ns);
  CHECK(profile.source_copy_ns > 0U && profile.memcpy_calls >= profile.copy_ranges);
}

void TestCopyAndReset() {
  Fixture f;
  CpuGatherExecutor executor(f.source.data(), reinterpret_cast<std::uint64_t>(f.source.data()),
      1U, 1U, GatherWaitMode::kActive, f.workspace.data(), f.Base());
  f.Prepare();
  CHECK(executor.PrepareDirect(f.WorkspaceBytes(), f.Descriptor(), f.Header()->sequence, kRows) == 1U);
  CHECK(executor.Copy() && executor.ThreadProfiles().empty());
  f.CheckOutput();
  executor.EnableProfiling();
  for (const bool reversed : {false, true, false}) {
    f.Prepare(kGatherDescriptorMagic, reversed);
    CHECK(executor.PrepareDirect(f.WorkspaceBytes(), f.Descriptor(), f.Header()->sequence, kRows) == 1U);
    CHECK(executor.Copy());
    f.CheckOutput(reversed);
    const auto& profile = executor.ThreadProfiles()[0];
    CheckDurations(profile);
    CHECK(profile.bytes == f.source.size() && profile.copy_ranges == 1U);
    CHECK(profile.memcpy_calls == (reversed ? kRows : 1U));
    CHECK(profile.address_wait_ns == 0U && profile.address_waits == 0U && profile.group_wait_ns == 0U);
  }
}

void TestGroupedHelpers() {
  Fixture f;
  CpuGatherExecutor executor(f.source.data(), reinterpret_cast<std::uint64_t>(f.source.data()),
      kThreads, 1U, GatherWaitMode::kActive, f.workspace.data(), f.Base());
  executor.EnableProfiling();
  for (unsigned replay = 0; replay < 3U; ++replay) {
    f.Prepare(kGatherChunkedPullMagic, true);
    CHECK(executor.PrepareDirect(f.WorkspaceBytes(), f.Descriptor(), f.Header()->sequence, kRows,
                                &f.control, &f.stop) == kThreads);
    CHECK(executor.Copy());
    f.CheckOutput(true);
    std::uint64_t bytes = 0U;
    for (std::size_t worker = 0; worker < kThreads; ++worker) {
      const auto& profile = executor.ThreadProfiles()[worker];
      CheckDurations(profile);
      bytes += profile.bytes;
      CHECK(profile.address_wait_ns == 0U && profile.address_waits == 0U);
      if (worker) CHECK(profile.group_wait_ns == 0U);
    }
    CHECK(bytes == f.source.size());
    CHECK(executor.ThreadProfiles()[0].group_wait_ns > 0U);
  }
}

void TestMissingAddressesAndRecovery() {
  Fixture f;
  CpuGatherExecutor executor(f.source.data(), reinterpret_cast<std::uint64_t>(f.source.data()),
      1U, 1U, GatherWaitMode::kActive, f.workspace.data(), f.Base());
  executor.EnableProfiling();
  f.Prepare(kGatherHead256Magic);
  f.control.suffix_sequence = 0U;
  // Force the real missing-address path to stop, without a timing-dependent sleep.
  f.stop.store(true);
  CHECK(executor.PrepareDirect(f.WorkspaceBytes(), f.Descriptor(), f.Header()->sequence, kRows,
                              &f.control, &f.stop) == 1U);
  CHECK(!executor.Copy());
  const auto failed = executor.ThreadProfiles()[0];
  CheckDurations(failed);
  CHECK(failed.address_waits == 1U && failed.address_wait_ns > 0U);
  CHECK(failed.bytes == peer::kGatherHeadRows * kTokenBytes);
  f.stop.store(false);
  f.Prepare(kGatherHead256Magic);
  CHECK(executor.PrepareDirect(f.WorkspaceBytes(), f.Descriptor(), f.Header()->sequence, kRows,
                              &f.control, &f.stop) == 1U);
  CHECK(executor.Copy());
  f.CheckOutput();
  const auto& recovered = executor.ThreadProfiles()[0];
  CheckDurations(recovered);
  CHECK(recovered.bytes == f.source.size());
  CHECK(recovered.address_wait_ns == 0U && recovered.address_waits == 0U);
}

void TestDistributedSamplingPolicy() {
  std::vector<std::uint64_t> ascending(kGatherProfileCapacity), descending(kGatherProfileCapacity);
  constexpr auto kCandidates = kGatherProfileStride * kGatherProfileCapacity * 4U;
  const auto keep = [](auto& retained, std::uint64_t sequence) {
    if (!GatherProfileSelected(sequence)) return;
    const auto slot = GatherProfileSlot(sequence);
    CHECK(slot < retained.size());
    if (GatherProfileShouldStore(sequence, retained[slot])) retained[slot] = sequence;
  };
  for (std::uint64_t sequence = 0; sequence <= kCandidates; ++sequence) keep(ascending, sequence);
  for (auto sequence = kCandidates; sequence > 0; --sequence) keep(descending, sequence);
  CHECK(ascending == descending);
  CHECK(std::any_of(ascending.begin(), ascending.end(), [](auto sequence) {
    return sequence && sequence < kCandidates / 4U;
  }));
  CHECK(std::any_of(ascending.begin(), ascending.end(), [](auto sequence) {
    return sequence > kCandidates * 3U / 4U;
  }));
}

void TestPreparedSnapshot(std::size_t threads, bool profiling) {
  Fixture f;
  CpuGatherExecutor executor(f.source.data(), reinterpret_cast<std::uint64_t>(f.source.data()),
      threads, 1U, GatherWaitMode::kActive, f.workspace.data(), f.Base());
  if (profiling) executor.EnableProfiling();
  auto prepare = [&](std::uint64_t magic) {
    f.Prepare(magic, true);
    return executor.PrepareDirect(f.WorkspaceBytes(), f.Descriptor(), f.Header()->sequence, kRows,
                                  &f.control, &f.stop);
  };
  CHECK(prepare(kGatherPreparedPullMagic) == threads);
  CHECK(executor.PreparedData() && !executor.PreparedReuse());
  CHECK(executor.Copy());
  f.CheckOutput(true);
  const auto* staging = reinterpret_cast<const std::uint8_t*>(f.workspace.data());
  const std::vector<std::uint8_t> snapshot(staging, staging + f.source.size());

  std::fill(f.source.begin(), f.source.end(), 0x7b);
  for (unsigned replay = 0; replay < 3U; ++replay) {
    CHECK(prepare(kGatherPreparedPullMagic) == threads);
    CHECK(executor.PreparedReuse());
    f.control.suffix_sequence = 0U;  // Snapshot reuse must not wait for tail addresses.
    CHECK(executor.Copy());
    FinishGatherCopy(f.control, f.Header()->sequence, true, f.Header());
    CHECK(f.control.ack == f.Header()->sequence);
    CHECK(f.Header()->ready_bytes == snapshot.size());
    CHECK(std::equal(snapshot.begin(), snapshot.end(), staging));
    if (profiling) {
      std::uint64_t bytes = 0;
      for (std::size_t worker = 0; worker < threads; ++worker) {
        const auto& profile = executor.ThreadProfiles()[worker];
        CHECK(profile.memcpy_calls == 0 && profile.source_copy_ns == 0 && profile.address_waits == 0);
        bytes += profile.bytes;
      }
      CHECK(bytes == snapshot.size());
    }
  }

  f.Prepare(kGatherPreparedPullMagic);
  f.Header()->span_bytes = kTokenBytes / 2;
  f.Header()->total_bytes = kRows * f.Header()->span_bytes;
  const auto resized = GatherPullPlan::MakeChunked(kRows, f.Header()->span_bytes, 6U, 32U);
  std::memcpy(f.Header() + 1, &resized, sizeof(resized));
  CHECK(executor.PrepareDirect(f.WorkspaceBytes(), f.Descriptor(), f.Header()->sequence, kRows,
                              &f.control, &f.stop) == 0U);

  CHECK(prepare(kGatherPreparedPullMagic) == threads);
  f.stop.store(true);
  CHECK(!executor.Copy());
  f.stop.store(false);
  CHECK(prepare(kGatherPreparedPullMagic) == threads);
  CHECK(!executor.PreparedReuse());  // A failed request invalidates the snapshot.
  CHECK(executor.Copy());
  f.CheckOutput(true);

  std::iota(f.source.begin(), f.source.end(), std::uint8_t{0});
  CHECK(prepare(kGatherChunkedPullMagic) == threads);
  CHECK(!executor.PreparedData() && !executor.PreparedReuse());
  CHECK(executor.Copy());
  f.CheckOutput(true);
  CHECK(prepare(kGatherPreparedPullMagic) == threads);
  CHECK(!executor.PreparedReuse());
  CHECK(executor.Copy());
}

}  // namespace

int main() {
  for (bool profiling : {false, true})
    for (auto threads : {std::size_t{1}, kThreads}) TestPreparedSnapshot(threads, profiling);
  TestCopyAndReset();
  TestGroupedHelpers();
  TestMissingAddressesAndRecovery();
  TestDistributedSamplingPolicy();
  std::cout << "CPU Gather: copy/wait attribution, helpers, disabled profiling and replay reset passed\n";
}
