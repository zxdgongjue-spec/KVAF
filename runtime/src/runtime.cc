#include "runtime.h"
#include "batch_get_profile.h"

#include <atomic>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace kvaf {

namespace {

// Keep stale handles from aliasing a table in a reinitialized Runtime.
std::atomic<std::uint64_t> next_access_table_id{1};
std::atomic<std::uint64_t> next_put_id{1};

Status ValidatePutLayout(const BatchPutRequest& request) {
  if (request.keys.empty() || request.keys.size() != request.input_offsets.size() ||
      request.keys.size() != request.lengths.size()) {
    return Status::InvalidArgument("BatchPut keys, input_offsets, and lengths must be non-empty and equal in size");
  }
  for (std::size_t i = 0; i < request.keys.size(); ++i) {
    if (request.lengths[i] == 0 || request.input_offsets[i] > UINT64_MAX - request.lengths[i])
      return Status::InvalidArgument("BatchPut requires non-empty input ranges without overflow");
  }
  return Status::OK();
}

Status ValidatePutInput(const BatchPutRequest& request, ConstBufferView input) {
  if (input.data == nullptr || input.bytes == 0)
    return Status::InvalidArgument("BatchPut requires a non-empty input");
  for (std::size_t i = 0; i < request.keys.size(); ++i) {
    if (request.input_offsets[i] > input.bytes ||
        request.lengths[i] > input.bytes - request.input_offsets[i])
      return Status::InvalidArgument("BatchPut input_offsets and lengths must describe bytes inside input");
  }
  return Status::OK();
}

class HostDdrMemoryAllocator final : public DdrMemoryAllocator {
 public:
  Status Allocate(const RuntimeInitRequest& request,
                  RemoteRegionDesc* remote_region) override {
    if (remote_region == nullptr) {
      return Status::InvalidArgument("remote_region must not be null");
    }
    if (request.ddr_device != DeviceKind::kCpu) {
      return Status::InvalidArgument(
          "HostDdrMemoryAllocator supports only CPU host DDR");
    }
    if (request.ddr_bytes == 0 || request.slot_size == 0 ||
        request.ddr_bytes % request.slot_size != 0) {
      return Status::InvalidArgument(
          "ddr_bytes must be a non-zero multiple of slot_size");
    }

    auto bytes = std::unique_ptr<std::uint8_t[]>(
        new (std::nothrow) std::uint8_t[request.ddr_bytes]());
    if (!bytes) {
      return Status::OutOfMemory("failed to allocate host DDR");
    }

    const Address base = reinterpret_cast<Address>(bytes.get());
    allocations_.emplace(base, std::move(bytes));
    *remote_region = RemoteRegionDesc{base, request.ddr_bytes,
                                      request.slot_size, request.ddr_device};
    return Status::OK();
  }

  Status Release(const RemoteRegionDesc& remote_region) override {
    const auto it = allocations_.find(remote_region.base);
    if (it == allocations_.end()) {
      return Status::NotFound("host DDR allocation was not found");
    }
    allocations_.erase(it);
    return Status::OK();
  }

 private:
  std::unordered_map<Address, std::unique_ptr<std::uint8_t[]>> allocations_;
};

}  // namespace

std::unique_ptr<DdrMemoryAllocator> CreateHostDdrMemoryAllocator() {
  return std::make_unique<HostDdrMemoryAllocator>();
}

RuntimeCore::RuntimeCore(MetaManager& meta_manager, AccessOperator& access_operator,
                         DdrMemoryAllocator& ddr_allocator)
    : meta_manager_(meta_manager),
      access_operator_(access_operator),
      ddr_allocator_(ddr_allocator) {}

RuntimeCore::~RuntimeCore() {
  if (needs_cleanup_) {
    (void)Shutdown();
  }
}

Status RuntimeCore::Initialize(const RuntimeInitRequest& request) {
  if (initialized_) {
    return Status::InvalidState("Runtime has already been initialized");
  }
  if (needs_cleanup_) {
    return Status::InvalidState("Runtime still has resources to clean up");
  }
  if (!access_tables_.empty()) {
    return Status::InvalidState("Runtime has unreleased AccessTables");
  }

  RemoteRegionDesc remote_region;
  Status status = ddr_allocator_.Allocate(request, &remote_region);
  if (!status.ok()) {
    return status;
  }
  remote_region_ = remote_region;
  needs_cleanup_ = true;
  if (remote_region.length == 0 || remote_region.slot_size == 0 ||
      remote_region.length % remote_region.slot_size != 0) {
    (void)Shutdown();
    return Status::InvalidArgument("DDR allocator returned an invalid remote region");
  }

  status = access_operator_.Initialize(remote_region);
  if (!status.ok()) {
    (void)Shutdown();
    return status;
  }

  status = meta_manager_.RegisterRemoteRegion(remote_region);
  if (!status.ok()) {
    (void)Shutdown();
    return status;
  }

  initialized_ = true;
  return Status::OK();
}

Status RuntimeCore::Shutdown() {
  if (!needs_cleanup_) {
    return Status::NotInitialized("Runtime has not been initialized");
  }
  // Stop accepting work, but keep ownership until cleanup has succeeded.
  initialized_ = false;

  // Pending transfers may still reference the region and access tables.
  // Keep ownership intact if the operator cannot drain or close its session.
  const Status operator_status = access_operator_.Shutdown();
  if (!operator_status.ok()) return operator_status;

  submitted_put_ = 0;
  for (auto it = pending_puts_.begin(); it != pending_puts_.end();) {
    const auto status = meta_manager_.AbortPut(it->second.context);
    if (!status.ok()) return status;
    it = pending_puts_.erase(it);
  }

  Status first_error = Status::OK();
  for (const auto& entry : access_tables_) {
    const Status status = meta_manager_.UnlockKeys(entry.second->lock_context);
    if (!status.ok() && first_error.ok()) {
      first_error = status;
    }
  }
  access_tables_.clear();

  const Status release_status = ddr_allocator_.Release(remote_region_);
  if (!release_status.ok()) {
    return first_error.ok() ? release_status : first_error;
  }

  needs_cleanup_ = false;
  remote_region_ = RemoteRegionDesc{};
  return first_error;
}

Status RuntimeCore::PrepareAccessTable(const AccessTablePrepareRequest& request,
                                       AccessTableHandle* handle) {
  if (!initialized_) {
    return Status::NotInitialized("Runtime has not been initialized");
  }
  if (handle == nullptr) {
    return Status::InvalidArgument("handle must not be null");
  }
  if (request.flat_keys.empty()) {
    return Status::InvalidArgument("PrepareAccessTable requires at least one key");
  }

  LockContext lock_context;
  Status status = meta_manager_.LockKeys(
      request.flat_keys, MetaManagerLockMode::kStableReadAllowAppend,
      &lock_context);
  if (!status.ok()) {
    return status;
  }

  FlatAccessDesc lookup;
  status = meta_manager_.BatchLookup(request.flat_keys, lock_context, &lookup);
  if (!status.ok()) {
    (void)meta_manager_.UnlockKeys(lock_context);
    return status;
  }
  if (lookup.addresses.size() != request.flat_keys.size() ||
      lookup.lengths.size() != request.flat_keys.size() ||
      lookup.valid.size() != request.flat_keys.size()) {
    (void)meta_manager_.UnlockKeys(lock_context);
    return Status::InvalidState("MetaManager returned an invalid AccessTable lookup");
  }

  bool has_valid_entries = false;
  bool has_uniform_valid_length = true;
  std::uint64_t uniform_valid_length = 0;
  for (std::size_t index = 0; index < lookup.valid.size(); ++index) {
    if (lookup.valid[index] == 0) {
      continue;
    }
    if (!has_valid_entries) {
      has_valid_entries = true;
      uniform_valid_length = lookup.lengths[index];
    } else if (lookup.lengths[index] != uniform_valid_length) {
      has_uniform_valid_length = false;
      break;
    }
  }

  const std::uint64_t id = next_access_table_id.fetch_add(1, std::memory_order_relaxed);
  if (id == 0) {
    (void)meta_manager_.UnlockKeys(lock_context);
    return Status::InvalidState("AccessTable handle space is exhausted");
  }
  auto table = std::make_unique<AccessTableState>();
  table->lock_context = lock_context;
  table->addresses = std::move(lookup.addresses);
  table->lengths = std::move(lookup.lengths);
  table->valid = std::move(lookup.valid);
  table->has_valid_entries = has_valid_entries;
  table->has_uniform_valid_length = has_uniform_valid_length;
  table->uniform_valid_length = uniform_valid_length;
  access_tables_.emplace(id, std::move(table));
  *handle = AccessTableHandle{id};
  return Status::OK();
}

Status RuntimeCore::GetAccessTableView(const AccessTableHandle& handle,
                                       AccessTableView* view) const {
  if (!initialized_) {
    return Status::NotInitialized("Runtime has not been initialized");
  }
  if (view == nullptr) {
    return Status::InvalidArgument("view must not be null");
  }
  const AccessTableState* table = FindAccessTable(handle);
  if (table == nullptr) {
    return Status::NotFound("AccessTable handle was not found");
  }
  *view = AccessTableView{table->addresses.data(), table->lengths.data(),
                          table->valid.data(), table->addresses.size()};
  return Status::OK();
}

Status RuntimeCore::ReleaseAccessTable(const AccessTableHandle& handle) {
  if (!initialized_) {
    return Status::NotInitialized("Runtime has not been initialized");
  }
  AccessTableState* table = FindAccessTable(handle);
  if (table == nullptr) {
    return Status::NotFound("AccessTable handle was not found");
  }
  Status status = access_operator_.WaitForAccessTable(handle);
  if (!status.ok()) return status;
  status = meta_manager_.UnlockKeys(table->lock_context);
  if (!status.ok()) {
    return status;
  }
  access_tables_.erase(handle.opaque);
  return Status::OK();
}

Status RuntimeCore::BatchGet(const BatchGetRequest& request,
                             const BatchGetExecutionOptions& execution) {
  if (!initialized_) {
    return Status::NotInitialized("Runtime has not been initialized");
  }
  if (submitted_put_) return Status::Busy("finish the current BatchPut before reading");
  const AccessTableState* table = nullptr;
  if (request.access_table.opaque != 0) {
    table = FindAccessTable(request.access_table);
    if (table == nullptr) {
      return Status::NotFound("AccessTable handle was not found");
    }
  }
  if (!request.indices.has_elements<std::int32_t>() ||
      !request.offsets.has_elements<std::int32_t>() ||
      !request.output_indices.has_elements<std::int32_t>() ||
      request.indices.bytes != request.offsets.bytes ||
      request.indices.bytes != request.output_indices.bytes) {
    return Status::InvalidArgument(
        "indices, offsets, and output_indices must be equally sized int32 buffers");
  }
  const std::size_t request_count =
      request.indices.bytes / sizeof(std::int32_t);
  if (!request.miss_count.has_elements<std::int32_t>() ||
      request.miss_count.bytes != sizeof(std::int32_t) ||
      request.miss_count.device != request.indices.device) {
    return Status::InvalidArgument(
        "miss_count must be a single int32 on the BatchGet device");
  }
  if (!request.output.valid() ||
      request.output_block_bytes == 0 ||
      request.output.bytes % request.output_block_bytes != 0) {
    return Status::InvalidArgument("output must contain whole non-empty output blocks");
  }
  if (request.indices.device != request.offsets.device ||
      request.indices.device != request.output_indices.device ||
      request.indices.device != request.output.device) {
    return Status::InvalidArgument("BatchGet input and output buffers must share a device");
  }

  if (request.indices.device == DeviceKind::kCpu) {
    const std::int32_t miss_count =
        *static_cast<const std::int32_t*>(request.miss_count.data);
    if (miss_count < 0 || static_cast<std::size_t>(miss_count) > request_count) {
      return Status::InvalidArgument(
          "miss_count must be between zero and the BatchGet request capacity");
    }
  }

  if (request.indices.device == DeviceKind::kNpu) {
    if (request.tokens_per_block == 0 ||
        request.output_block_bytes >
            std::numeric_limits<std::uint64_t>::max() /
                request.tokens_per_block) {
      return Status::InvalidArgument(
          "NPU BatchGet requires a valid tokens_per_block layout");
    }
    const std::uint64_t address_table_entry_bytes =
        request.tokens_per_block * request.output_block_bytes;
    if (request.device_access_table.empty() ||
        request.device_access_table.addresses.data == nullptr ||
        request.device_access_table.valid.data == nullptr ||
        request.device_access_table.addresses.bytes == 0 ||
        request.device_access_table.addresses.bytes % sizeof(Address) != 0 ||
        request.device_access_table.valid.bytes !=
            request.device_access_table.addresses.bytes / sizeof(Address) ||
        request.device_access_table.addresses.device != DeviceKind::kNpu ||
        request.device_access_table.valid.device != DeviceKind::kNpu) {
      return Status::InvalidArgument(
          "NPU BatchGet requires matching caller-provided device AccessTable buffers");
    }
    if (table != nullptr &&
        (!table->has_uniform_valid_length ||
         (table->has_valid_entries &&
          table->uniform_valid_length != address_table_entry_bytes))) {
      return Status::InvalidArgument(
          "NPU BatchGet AccessTable entries do not match the configured layout");
    }
  } else {
    if (table == nullptr) {
      return Status::InvalidArgument("CPU BatchGet requires an AccessTable handle");
    }
    if (!request.device_access_table.empty()) {
      return Status::InvalidArgument(
          "CPU BatchGet must not provide device AccessTable buffers");
    }
  }

  AccessTableView view{};
  if (table != nullptr) {
    view = AccessTableView{table->addresses.data(), table->lengths.data(),
                           table->valid.data(), table->addresses.size()};
  }
  return access_operator_.ExecuteBatchGet(
      BatchGetExecRequest{view, &request, execution});
}

bool RuntimeCore::CanEnqueueRangeGetWhileWriting(MutableBufferView output, void* stream) const {
  if (!initialized_ || !submitted_put_ || !output.valid()) return false;
  const auto& input = pending_puts_.at(submitted_put_).request.input;
  const auto src = reinterpret_cast<std::uintptr_t>(input.data);
  const auto dst = reinterpret_cast<std::uintptr_t>(output.data);
  const bool overlaps = dst >= src ? dst - src < input.bytes : src - dst < output.bytes;
  return !overlaps && access_operator_.CanEnqueueRangeGetWhileWriting(output, stream);
}

Status RuntimeCore::BatchGetRanges(const BatchGetRangesRequest& r,
                                  const BatchGetExecutionOptions& execution) {
  if (!initialized_) return Status::NotInitialized("Runtime has not been initialized");
  if (submitted_put_ &&
      (execution.synchronize || !CanEnqueueRangeGetWhileWriting(r.output, execution.stream)))
    return Status::Busy("finish the current BatchPut before reading");
  const auto* table = FindAccessTable(r.access_table);
  if (table == nullptr) return Status::NotFound("range Get requires a live AccessTable handle");
  const auto device = r.indices.device;
  const auto count = r.indices.bytes / sizeof(std::int32_t);
  if (!r.indices.has_elements<std::int32_t>() || count > INT32_MAX ||
      !r.source_offsets.has_elements<std::int64_t>() ||
      !r.lengths.has_elements<std::int64_t>() ||
      !r.output_offsets.has_elements<std::int64_t>() ||
      r.source_offsets.bytes / sizeof(std::int64_t) != count ||
      r.lengths.bytes != r.source_offsets.bytes ||
      r.output_offsets.bytes != r.source_offsets.bytes ||
      !r.request_count.has_elements<std::int32_t>() ||
      r.request_count.bytes != sizeof(std::int32_t) || !r.output.valid() ||
      r.output.bytes == 0 || r.source_offsets.device != device ||
      r.lengths.device != device || r.request_count.device != device ||
      r.output_offsets.device != device || r.output.device != device || execution.profile) {
    return Status::InvalidArgument("invalid range Get buffer layout (profiling is not supported)");
  }
  if (device == DeviceKind::kNpu) {
    const auto& d = r.device_access_table;
    if (!d.addresses.has_elements<Address>() ||
        d.addresses.bytes / sizeof(Address) < table->addresses.size() ||
        d.addresses.bytes / sizeof(Address) > UINT32_MAX ||
        d.valid.data == nullptr || d.valid.bytes != d.addresses.bytes / sizeof(Address) ||
        !d.lengths.has_elements<std::uint64_t>() || d.lengths.bytes != d.addresses.bytes ||
        d.addresses.device != device || d.valid.device != device || d.lengths.device != device)
      return Status::InvalidArgument("range Get requires device addresses, lengths and valid tables");
  } else if (device == DeviceKind::kCpu) {
    if (!r.device_access_table.empty())
      return Status::InvalidArgument("CPU range Get must not provide a device table");
    const auto active = *static_cast<const std::int32_t*>(r.request_count.data);
    if (active < 0 || static_cast<std::size_t>(active) > count)
      return Status::InvalidArgument("range Get request_count exceeds capacity");
    const auto* indices = static_cast<const std::int32_t*>(r.indices.data);
    const auto* offsets = static_cast<const std::int64_t*>(r.source_offsets.data);
    const auto* lengths = static_cast<const std::int64_t*>(r.lengths.data);
    const auto* destinations = static_cast<const std::int64_t*>(r.output_offsets.data);
    for (std::int32_t i = 0; i < active; ++i) {
      const auto index = indices[i];
      if (index < 0 || static_cast<std::size_t>(index) >= table->addresses.size() ||
          !table->valid[index] || offsets[i] < 0 || lengths[i] <= 0 || destinations[i] < 0)
        return Status::InvalidArgument("invalid active range Get request");
      const auto src = static_cast<std::uint64_t>(offsets[i]);
      const auto len = static_cast<std::uint64_t>(lengths[i]);
      const auto dst = static_cast<std::uint64_t>(destinations[i]);
      if (src > table->lengths[index] || len > table->lengths[index] - src ||
          dst > r.output.bytes || len > r.output.bytes - dst)
        return Status::InvalidArgument("range Get source/output range is out of bounds");
    }
  } else {
    return Status::InvalidArgument("unsupported range Get device");
  }
  const AccessTableView view{table->addresses.data(), table->lengths.data(),
                             table->valid.data(), table->addresses.size()};
  return access_operator_.ExecuteBatchGetRanges({view, &r, execution});
}

Status RuntimeCore::BatchPut(const BatchPutRequest& request,
                             BatchPutExecutionOptions execution) {
  if (!initialized_) {
    return Status::NotInitialized("Runtime has not been initialized");
  }
  if (submitted_put_) return Status::Busy("finish the current BatchPut before writing again");
  auto status = ValidatePutLayout(request);
  if (!status.ok()) return status;
  status = ValidatePutInput(request, request.input);
  if (!status.ok()) return status;
  if (supports_async_batch_put()) {
    std::uint64_t handle = 0;
    status = PrepareBatchPut(request, &handle);
    if (!status.ok()) return status;
    status = SubmitBatchPut(handle, request.input, std::move(execution));
    if (status.ok()) status = FinishBatchPut(handle);
    if (!status.ok() && submitted_put_ != handle) (void)AbortBatchPut(handle);
    return status;
  }
  PutContext put_context;
  PutAccessDesc put_desc;
  status = meta_manager_.PreparePut(request.keys, request.lengths, &put_context, &put_desc);
  if (!status.ok()) return status;

  status = access_operator_.ExecuteBatchPut(
      BatchPutExecRequest{&request, &put_desc, execution});
  if (!status.ok()) {
    (void)meta_manager_.AbortPut(put_context);
    return status;
  }
  return meta_manager_.CommitPut(put_context);
}

Status RuntimeCore::PrepareBatchPut(BatchPutRequest request, std::uint64_t* handle, bool profile) {
  const auto start = profile ? BatchGetProfileNowNs() : 0;
  if (!initialized_) return Status::NotInitialized("Runtime has not been initialized");
  if (!supports_async_batch_put())
    return Status::NotImplemented("split BatchPut requires AICPU gather_read or direct mode");
  if (handle == nullptr) return Status::InvalidArgument("BatchPut handle output must not be null");
  if (pending_puts_.size() >= 2) return Status::Busy("BatchPut permits one submitted and one prepared request");
  auto status = ValidatePutLayout(request);
  if (!status.ok()) return status;
  const auto id = next_put_id.fetch_add(1, std::memory_order_relaxed);
  auto& put = pending_puts_.try_emplace(id).first->second;
  put.request = std::move(request);
  put.request.input = {};
  status = meta_manager_.PreparePut(put.request.keys, put.request.lengths, &put.context, &put.desc);
  if (!status.ok()) {
    pending_puts_.erase(id);
    return status;
  }
  *handle = id;
  put.profile.enabled = profile;
  if (profile) put.profile.prepare_ns = BatchGetProfileNowNs() - start;
  return Status::OK();
}

Status RuntimeCore::SubmitBatchPut(std::uint64_t handle, ConstBufferView input,
                                   BatchPutExecutionOptions execution) {
  if (!initialized_) return Status::NotInitialized("Runtime has not been initialized");
  const auto it = pending_puts_.find(handle);
  if (it == pending_puts_.end()) return Status::NotFound("unknown BatchPut handle");
  if (submitted_put_) return Status::Busy("finish the current BatchPut before submitting another");
  auto& put = it->second;
  if (put.device_complete) return Status::InvalidState("BatchPut was already submitted");
  auto status = ValidatePutInput(put.request, input);
  if (!status.ok()) return status;
  put.request.input = input;
  put.execution = std::move(execution);
  put.execution.profile = put.profile.enabled ? &put.profile : nullptr;
  submitted_put_ = handle;
  bool in_flight = false;
  try {
    BatchGetProfileScope timing(put.profile.enabled ? &put.profile.submit_ns : nullptr);
    status = access_operator_.SubmitBatchPut({&put.request, &put.desc, put.execution}, &in_flight);
  } catch (const std::bad_alloc&) {
    status = Status::OutOfMemory("BatchPut submission allocation failed");
  }
  if (!in_flight && !status.ok()) {
    submitted_put_ = 0;
    put.execution = {};
  }
  return status;
}

Status RuntimeCore::FinishBatchPut(std::uint64_t handle, BatchPutProfile* profile) {
  if (!initialized_) return Status::NotInitialized("Runtime has not been initialized");
  const auto it = pending_puts_.find(handle);
  if (it == pending_puts_.end()) return Status::NotFound("unknown BatchPut handle");
  auto& put = it->second;
  if (!put.device_complete) {
    if (submitted_put_ != handle) return Status::InvalidState("BatchPut has not been submitted");
    const auto status = access_operator_.FinishBatchPut(put.execution.profile);
    if (!status.ok()) return status;
    submitted_put_ = 0;
    put.device_complete = true;
  }
  const auto start = put.profile.enabled ? BatchGetProfileNowNs() : 0;
  const auto status = meta_manager_.CommitPut(put.context);
  if (put.profile.enabled) put.profile.commit_ns = BatchGetProfileNowNs() - start;
  if (status.ok()) {
    if (profile) *profile = put.profile;
    pending_puts_.erase(it);
  }
  return status;
}

Status RuntimeCore::AbortBatchPut(std::uint64_t handle) {
  if (!initialized_) return Status::NotInitialized("Runtime has not been initialized");
  if (submitted_put_ == handle && handle != 0)
    return Status::Busy("cannot abort BatchPut while device access may be in flight");
  const auto it = pending_puts_.find(handle);
  if (it == pending_puts_.end()) return Status::NotFound("unknown BatchPut handle");
  const auto status = meta_manager_.AbortPut(it->second.context);
  if (status.ok()) pending_puts_.erase(it);
  return status;
}

Status RuntimeCore::BatchFree(const BatchFreeRequest& request) {
  if (!initialized_) {
    return Status::NotInitialized("Runtime has not been initialized");
  }
  if (request.keys.empty()) {
    return Status::InvalidArgument("BatchFree requires at least one key");
  }
  return meta_manager_.BatchFree(request.keys);
}

RuntimeCore::AccessTableState* RuntimeCore::FindAccessTable(
    const AccessTableHandle& handle) {
  const auto it = access_tables_.find(handle.opaque);
  return it == access_tables_.end() ? nullptr : it->second.get();
}

const RuntimeCore::AccessTableState* RuntimeCore::FindAccessTable(
    const AccessTableHandle& handle) const {
  const auto it = access_tables_.find(handle.opaque);
  return it == access_tables_.end() ? nullptr : it->second.get();
}

}  // namespace kvaf
