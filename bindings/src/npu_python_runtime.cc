#include "npu_python_runtime.h"

#include <pybind11/stl.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "access_table_python.h"
#include "batch_get_profile.h"
#include "access_operator.h"
#include "acl/acl.h"
#include "acl_python_utils.h"
#include "npu_runtime.h"
#include "npu_runtime_constructor.h"

namespace py = pybind11;

namespace kvaf {
namespace {

std::atomic<std::uint64_t> next_python_runtime_identity{1};

void ThrowIfError(const Status& status) {
  if (status.ok()) return;
  if (status.code() == StatusCode::kNotImplemented) {
    PyErr_SetString(PyExc_NotImplementedError, status.message().c_str());
    throw py::error_already_set();
  }
  const std::string message = status.message().empty()
                                  ? "KVAF NPU operation failed"
                                  : status.message();
  if (status.code() == StatusCode::kInvalidArgument ||
      status.code() == StatusCode::kInvalidState ||
      status.code() == StatusCode::kAlreadyExists ||
      status.code() == StatusCode::kBusy) {
    throw py::value_error(message);
  }
  if (status.code() == StatusCode::kNotFound) {
    throw py::key_error(message);
  }
  throw std::runtime_error(message);
}

void ThrowIfAclError(aclError error, const char* operation) {
  if (error == ACL_SUCCESS) return;
  throw std::runtime_error(std::string(operation) +
                           " failed with ACL error " +
                           std::to_string(static_cast<int>(error)));
}

void* PointerFromValue(std::uint64_t pointer) {
  return reinterpret_cast<void*>(static_cast<std::uintptr_t>(pointer));
}

struct NpuTensorView {
  void* data{nullptr};
  std::size_t bytes{0};
  std::size_t element_bytes{0};
  std::vector<py::ssize_t> shape;
};

class PythonHbmRegion final {
 public:
  PythonHbmRegion() = default;
  PythonHbmRegion(std::uint64_t runtime_identity,
                  std::shared_ptr<HbmRegion> region)
      : runtime_identity_(runtime_identity), region_(std::move(region)) {}

  std::uint64_t runtime_identity() const { return runtime_identity_; }
  bool closed() const { return !region_ || region_->closed(); }
  std::uint32_t device_id() const { return region_ ? region_->device_id() : 0; }
  std::uintptr_t base() const { return region_ ? region_->base() : 0; }
  std::size_t bytes() const { return region_ ? region_->bytes() : 0; }

 private:
  friend class NpuPythonRuntime;
  std::uint64_t runtime_identity_{};
  std::shared_ptr<HbmRegion> region_;
};

NpuTensorView GetNpuTensorView(const py::object& tensor, const char* name) {
  if (!py::hasattr(tensor, "data_ptr") || !py::hasattr(tensor, "numel") ||
      !py::hasattr(tensor, "element_size") ||
      !py::hasattr(tensor, "is_contiguous") ||
      !py::hasattr(tensor, "device") || !py::hasattr(tensor, "shape")) {
    throw py::type_error(std::string(name) + " must be a contiguous NPU Tensor");
  }
  if (!tensor.attr("is_contiguous")().cast<bool>()) {
    throw py::value_error(std::string(name) + " must be contiguous");
  }
  const std::string device = py::str(tensor.attr("device")).cast<std::string>();
  if (device.rfind("npu", 0) != 0) {
    throw py::value_error(std::string(name) + " must reside on an NPU");
  }
  const std::uint64_t pointer = tensor.attr("data_ptr")().cast<std::uint64_t>();
  const std::uint64_t elements = tensor.attr("numel")().cast<std::uint64_t>();
  const std::uint64_t element_bytes =
      tensor.attr("element_size")().cast<std::uint64_t>();
  if (pointer == 0 || elements == 0 || element_bytes == 0 ||
      elements > std::numeric_limits<std::size_t>::max() ||
      element_bytes > std::numeric_limits<std::size_t>::max() ||
      static_cast<std::size_t>(elements) >
          std::numeric_limits<std::size_t>::max() /
              static_cast<std::size_t>(element_bytes)) {
    throw py::value_error(std::string(name) + " must be a non-empty NPU Tensor");
  }
  return NpuTensorView{
      PointerFromValue(pointer),
      static_cast<std::size_t>(elements) * static_cast<std::size_t>(element_bytes),
      static_cast<std::size_t>(element_bytes),
      tensor.attr("shape").cast<std::vector<py::ssize_t>>()};
}

void CopyPrepareKeysInto(const py::object& keys, std::vector<KeyId>* result) {
  if (result == nullptr) {
    throw std::invalid_argument("key output must not be null");
  }
  // A full AccessTable can contain millions of keys. Accepting a CPU int64
  // Tensor avoids Pybind iterating millions of Python int objects before the
  // Runtime control plane even starts. Runtime's C++ API still owns a vector
  // snapshot, so this performs one contiguous 8-byte copy per key.
  if (!py::hasattr(keys, "data_ptr")) {
    *result = keys.cast<std::vector<KeyId>>();
    return;
  }
  if (!py::hasattr(keys, "numel") || !py::hasattr(keys, "element_size") ||
      !py::hasattr(keys, "is_contiguous") || !py::hasattr(keys, "device") ||
      !py::hasattr(keys, "dim") || !py::hasattr(keys, "dtype")) {
    throw py::type_error("PrepareAccessTable keys must be a sequence or CPU int64 Tensor");
  }
  if (!keys.attr("is_contiguous")().cast<bool>() ||
      keys.attr("dim")().cast<int>() != 1 ||
      py::str(keys.attr("device")).cast<std::string>() != "cpu" ||
      py::str(keys.attr("dtype")).cast<std::string>() != "torch.int64" ||
      keys.attr("element_size")().cast<std::size_t>() != sizeof(KeyId)) {
    throw py::value_error(
        "PrepareAccessTable Tensor keys must be contiguous CPU torch.int64 with one dimension");
  }
  const std::uint64_t count = keys.attr("numel")().cast<std::uint64_t>();
  if (count == 0 || count > std::numeric_limits<std::size_t>::max()) {
    throw py::value_error("PrepareAccessTable Tensor keys must be non-empty");
  }
  const auto* data = static_cast<const KeyId*>(
      PointerFromValue(keys.attr("data_ptr")().cast<std::uint64_t>()));
  if (data == nullptr) {
    throw py::value_error("PrepareAccessTable Tensor keys must have storage");
  }
  const std::size_t size = static_cast<std::size_t>(count);
  result->resize(size);
  std::copy(data, data + size, result->begin());
}

std::vector<KeyId> CopyPrepareKeys(const py::object& keys) {
  std::vector<KeyId> result;
  CopyPrepareKeysInto(keys, &result);
  return result;
}

void CopyCpuUint64SequenceInto(const py::object& values, const char* name,
                               std::vector<std::uint64_t>* result) {
  if (result == nullptr) {
    throw std::invalid_argument("sequence output must not be null");
  }
  if (!py::hasattr(values, "data_ptr")) {
    *result = values.cast<std::vector<std::uint64_t>>();
    return;
  }
  if (!py::hasattr(values, "numel") ||
      !py::hasattr(values, "element_size") ||
      !py::hasattr(values, "is_contiguous") ||
      !py::hasattr(values, "device") ||
      !py::hasattr(values, "dim") || !py::hasattr(values, "dtype")) {
    throw py::type_error(std::string(name) +
                         " must be a sequence or CPU int64 Tensor");
  }
  if (!values.attr("is_contiguous")().cast<bool>() ||
      values.attr("dim")().cast<int>() != 1 ||
      py::str(values.attr("device")).cast<std::string>() != "cpu" ||
      py::str(values.attr("dtype")).cast<std::string>() != "torch.int64" ||
      values.attr("element_size")().cast<std::size_t>() != sizeof(std::int64_t)) {
    throw py::value_error(std::string(name) +
                          " Tensor must be contiguous CPU torch.int64 with one dimension");
  }
  const std::uint64_t count = values.attr("numel")().cast<std::uint64_t>();
  if (count == 0 || count > std::numeric_limits<std::size_t>::max()) {
    throw py::value_error(std::string(name) + " must be non-empty");
  }
  const auto* data = static_cast<const std::int64_t*>(
      PointerFromValue(values.attr("data_ptr")().cast<std::uint64_t>()));
  if (data == nullptr) {
    throw py::value_error(std::string(name) + " Tensor must have storage");
  }
  const std::size_t size = static_cast<std::size_t>(count);
  result->resize(size);
  for (std::size_t index = 0; index < size; ++index) {
    if (data[index] < 0) {
      throw py::value_error(std::string(name) +
                            " must not contain negative values");
    }
    (*result)[index] = static_cast<std::uint64_t>(data[index]);
  }
}

class DeviceAccessTable final {
 public:
  DeviceAccessTable(AccessTableHandle source, py::object addresses,
                    py::object valid, py::object lengths)
      : source_(source), addresses_(std::move(addresses)), valid_(std::move(valid)),
        lengths_(std::move(lengths)) {}

  const AccessTableHandle& source() const { return source_; }
  py::object addresses() const { return addresses_; }
  py::object valid() const { return valid_; }
  py::object lengths() const { return lengths_; }

 private:
  AccessTableHandle source_;
  py::object addresses_;
  py::object valid_;
  py::object lengths_;
};

aclrtStream ResolveStream(const py::object& stream) {
  if (!stream.is_none()) {
    return acl_python::StreamFromPython(stream);
  }
  py::module_ torch = py::module_::import("torch");
  if (!py::hasattr(torch, "npu")) {
    throw std::runtime_error("torch.npu is unavailable for the default KVAF stream");
  }
  return acl_python::StreamFromPython(torch.attr("npu").attr("current_stream")());
}

py::dict BatchGetProfileDict(const BatchGetProfile& profile) {
  py::dict result, host;
#define HOST_TIME(name) host[#name "_us"] = profile.name##_ns / 1000.0
  HOST_TIME(prepare);
  HOST_TIME(launch);
  HOST_TIME(status_enqueue);
  HOST_TIME(wait);
  HOST_TIME(finish);
  HOST_TIME(total);
#undef HOST_TIME
  result["host"] = host;
  py::list workers;
  std::uint64_t first = UINT64_MAX;
  std::uint64_t last = 0;
  for (unsigned index = 0; index < profile.worker_count; ++index) {
    first = std::min(first, profile.workers[index].enter_ns);
    last = std::max(last, profile.workers[index].exit_ns);
  }
  for (unsigned index = 0; index < profile.worker_count; ++index) {
    const auto& sample = profile.workers[index];
    py::dict worker;
    worker["worker"] = index;
    worker["entry_us"] = (sample.enter_ns - first) / 1000.0;
    worker["exit_us"] = (sample.exit_ns - first) / 1000.0;
    worker["wall_us"] = (sample.exit_ns - sample.enter_ns) / 1000.0;
#define WORKER_TIME(name) worker[#name "_us"] = sample.name##_ns / 1000.0
    WORKER_TIME(request);
    WORKER_TIME(input_cache);
    WORKER_TIME(descriptor_cache);
    WORKER_TIME(source_write);
    WORKER_TIME(notify);
    WORKER_TIME(read);
    WORKER_TIME(ack);
    WORKER_TIME(read_setup);
    WORKER_TIME(wr_build);
    WORKER_TIME(ready_wait);
    WORKER_TIME(post);
    WORKER_TIME(cq_wait);
    WORKER_TIME(scatter);
    WORKER_TIME(output_cache);
#undef WORKER_TIME
    worker["bytes"] = sample.bytes;
    worker["spans"] = sample.spans;
    worker["read_wqes"] = sample.read_wqes;
    worker["post_calls"] = sample.post_calls;
    worker["ready_queries"] = sample.ready_queries;
    worker["scatter_copies"] = sample.scatter_copies;
    workers.append(worker);
  }
  result["workers"] = workers;
  result["device_span_us"] = profile.worker_count ? (last - first) / 1000.0 : 0.0;
  return result;
}

class NpuPythonRuntime final {
 public:
  NpuPythonRuntime(std::string batch_get_kernel_object_path,
                   std::uint32_t batch_get_token_bytes,
                   std::uint32_t batch_get_tokens_per_block,
                   std::uint32_t device_id, std::uint32_t npu_core_count,
                   std::string batch_put_kernel_object_path,
                   std::uint32_t jettys_per_core,
                   std::vector<std::string> npu_eids,
                   bool adaptive_ub_device,
                   std::uint32_t adaptive_ub_miss_count,
                   std::string peer_ub_device,
                   std::vector<std::string> adaptive_peer_ub_devices,
                   std::uint32_t batch_get_max_inflight_total,
                   const std::string& transport, std::string aicpu_batch_get_mode,
                   std::string allocation_mode, std::string rdma_device,
                   int rdma_port, int gid_index,
                   bool roce_cache_hbm)
      : deferred_range_release_backend_(transport == "urma" &&
            (aicpu_batch_get_mode == "gather_read" || aicpu_batch_get_mode == "direct")),
        roce_backend_(transport == "roce"),
        roce_cache_hbm_(roce_backend_ && roce_cache_hbm),
        runtime_identity_(next_python_runtime_identity.fetch_add(1, std::memory_order_relaxed)) {
    NpuRuntimeOptions options{std::move(batch_get_kernel_object_path),
                              batch_get_token_bytes,
                              batch_get_tokens_per_block};
    if (transport == "urma") options.transport = Transport::kUrma;
    else if (transport == "ubmem") options.transport = Transport::kUbmem;
    else if (transport == "roce") options.transport = Transport::kRoce;
    else throw py::value_error("transport must be urma, ubmem or roce");
    if (rdma_port < 1 || rdma_port > 255 || gid_index < -1 || gid_index > 255)
      throw py::value_error("RDMA port or GID index is out of range");
    options.rdma_device = std::move(rdma_device);
    options.rdma_port = static_cast<std::uint8_t>(rdma_port);
    options.gid_index = gid_index;
    options.batch_put_kernel_object_path =
        std::move(batch_put_kernel_object_path);
    options.device_id = device_id;
    options.npu_core_count = npu_core_count;
    options.jettys_per_core = jettys_per_core;
    options.aicpu_batch_get_mode = std::move(aicpu_batch_get_mode);
    ThrowIfError(ParseAllocationMode(allocation_mode, &options.allocation_mode));
    options.batch_get_max_inflight_total = batch_get_max_inflight_total;
    options.npu_eids = std::move(npu_eids);
    options.adaptive_ub_device = adaptive_ub_device;
    options.adaptive_ub_miss_count = adaptive_ub_miss_count;
    options.peer_ub_device = std::move(peer_ub_device);
    options.adaptive_peer_ub_devices = std::move(adaptive_peer_ub_devices);
    native_ = std::make_unique<::kvaf::NpuRuntime>(std::move(options));
    aicpu_backend_ = native_->uses_aicpu();
  }

  void LinkTo(std::string address) {
    ThrowIfError(native_->LinkTo(LinkTarget{std::move(address)}));
  }

  void Initialize(std::uint64_t ddr_bytes, std::uint64_t slot_size) {
    ThrowIfError(native_->Initialize(ddr_bytes, slot_size));
  }

  bool Initialized() const { return native_->initialized(); }
  std::uint32_t DeviceId() const { return native_->device_id(); }
  std::string AllocationModeValue() const { return AllocationModeName(native_->allocation_mode()); }
  std::uint32_t NpuCoreCount() const { return native_->npu_core_count(); }
  std::uint32_t JettysPerCore() const { return native_->jettys_per_core(); }
  const std::vector<std::string>& NpuEids() const { return native_->npu_eids(); }
  std::uint32_t BatchGetTokenBytes() const {
    return native_->batch_get_token_bytes();
  }
  std::uint32_t BatchGetTokensPerBlock() const {
    return native_->batch_get_tokens_per_block();
  }

  py::dict RemoteRegion() const {
    const RemoteRegionDesc& region = native_->core().remote_region();
    py::dict result;
    result["base"] = region.base;
    result["length"] = region.length;
    result["slot_size"] = region.slot_size;
    result["device"] = "cpu";
    return result;
  }

  // The caller owns one contiguous NPU input tensor; CPU offset/length
  // metadata describes its variable-size blocks for the duration of
  // Runtime::BatchPut. When batch_put_kernel_object_path was configured,
  // the Direct-HCCP implementation synchronously completes this stream.
  void BatchPut(const py::object& keys, const py::object& source,
                const py::object& input_offsets, const py::object& lengths,
                const py::object& stream, const py::object& hbm_region) {
    if (!Initialized()) {
      throw std::runtime_error("Runtime has not been initialized");
    }
    CopyPutLayout(keys, input_offsets, lengths, batch_put_request_);
    if (batch_put_request_.keys.empty() ||
        batch_put_request_.keys.size() !=
            batch_put_request_.input_offsets.size() ||
        batch_put_request_.keys.size() != batch_put_request_.lengths.size()) {
      throw py::value_error(
          "BatchPut keys, input_offsets, and lengths must be non-empty and equal in size");
    }
    const NpuTensorView source_view = GetNpuTensorView(source, "BatchPut source");
    const aclrtStream acl_stream = ResolveStream(stream);
    batch_put_request_.input =
        ConstBufferView{source_view.data, source_view.bytes, DeviceKind::kNpu};
    BatchPutExecutionOptions execution{acl_stream};
    if (hbm_region.is_none()) {
      execution.hbm_owner = AcquireHbmOwner(source, source_view, &execution.hbm_storage,
                                             !SupportsAsyncBatchPut());
    } else {
      execution.hbm_region = ResolveHbmRegion(hbm_region);
    }
    ThrowIfError(native_->core().BatchPut(batch_put_request_, std::move(execution)));
  }

  bool SupportsAsyncBatchPut() const {
    return Initialized() && native_->core().supports_async_batch_put();
  }

  bool SupportsDeferredBatchGetRelease() const {
    return Initialized() && deferred_range_release_backend_;
  }

  std::uint64_t PreparePut(const py::object& keys, const py::object& offsets,
                           const py::object& lengths, bool profile) {
    if (!Initialized()) throw std::runtime_error("Runtime has not been initialized");
    BatchPutRequest request;
    CopyPutLayout(keys, offsets, lengths, request);
    std::uint64_t handle = 0;
    ThrowIfError(native_->core().PrepareBatchPut(std::move(request), &handle, profile));
    return handle;
  }

  void SubmitPut(std::uint64_t handle, const py::object& source, const py::object& stream) {
    if (!Initialized()) throw std::runtime_error("Runtime has not been initialized");
    const auto view = GetNpuTensorView(source, "BatchPut source");
    BatchPutExecutionOptions execution{ResolveStream(stream)};
    execution.hbm_owner = AcquireHbmOwner(source, view, &execution.hbm_storage, false);
    if (!execution.hbm_owner) throw py::value_error("submit_put requires stable NPU Tensor storage");
    ThrowIfError(native_->core().SubmitBatchPut(
        handle, {view.data, view.bytes, DeviceKind::kNpu}, std::move(execution)));
  }

  py::object FinishPut(std::uint64_t handle) {
    if (!Initialized()) throw std::runtime_error("Runtime has not been initialized");
    BatchPutProfile profile;
    ThrowIfError(native_->core().FinishBatchPut(handle, &profile));
    if (!profile.enabled) return py::none();
    py::dict fields;
    fields["prepare_us"] = profile.prepare_ns / 1000.0;
    fields["submit_us"] = profile.submit_ns / 1000.0;
    fields["wait_prev_get_us"] = profile.wait_prev_get_ns / 1000.0;
    fields["ensure_hbm_us"] = profile.ensure_hbm_ns / 1000.0;
    fields["descriptor_prepare_us"] = profile.descriptor_prepare_ns / 1000.0;
    fields["descriptor_upload_us"] = profile.descriptor_upload_ns / 1000.0;
    fields["enqueue_us"] = profile.enqueue_ns / 1000.0;
    fields["stream_wait_us"] = profile.wait_ns / 1000.0;
    fields["status_read_us"] = profile.status_read_ns / 1000.0;
    fields["commit_us"] = profile.commit_ns / 1000.0;
    if (profile.device_timed) fields["device_write_us"] = profile.device_write_ns / 1000.0;
    return fields;
  }

  bool AbortPut(std::uint64_t handle) {
    if (!Initialized()) throw std::runtime_error("Runtime has not been initialized");
    const auto status = native_->core().AbortBatchPut(handle);
    if (status.code() == StatusCode::kBusy) return false;
    ThrowIfError(status);
    return true;
  }

  PythonHbmRegion RegisterHbm(const py::object& tensor) {
    if (!Initialized()) throw std::runtime_error("Runtime has not been initialized");
    const NpuTensorView view = GetNpuTensorView(tensor, "HBM region Tensor");
    ConstBufferView storage;
    auto owner = AcquireHbmOwner(tensor, view, &storage, false);
    if (!owner || storage.empty()) {
      throw py::value_error("register_hbm requires a Tensor with a stable NPU untyped_storage");
    }
    std::shared_ptr<HbmRegion> region;
    ThrowIfError(native_->RegisterHbm(
        ConstBufferView{view.data, view.bytes, DeviceKind::kNpu}, owner,
        storage, &region));
    return PythonHbmRegion(runtime_identity_, std::move(region));
  }

  void UnregisterHbm(PythonHbmRegion& region) {
    if (region.runtime_identity_ != runtime_identity_) {
      throw py::value_error("HBM region belongs to a different NpuRuntime");
    }
    if (!region.region_) throw py::value_error("HBM region is already unregistered");
    ThrowIfError(native_->UnregisterHbm(&region.region_));
  }

  AccessTableHandle PrepareAccessTable(const py::object& keys) {
    std::vector<KeyId> copied_keys = CopyPrepareKeys(keys);
    AccessTableHandle handle;
    ThrowIfError(native_->core().PrepareAccessTable(
        AccessTablePrepareRequest{std::move(copied_keys)}, &handle));
    return handle;
  }

  py::object AccessTableView(const AccessTableHandle& handle,
                             const std::string& device,
                             std::uint64_t capacity) const {
    kvaf::AccessTableView view;
    ThrowIfError(native_->core().GetAccessTableView(handle, &view));
    if (device == "cpu") {
      return python_binding::MakeAccessTableView(view);
    }
    if (device != "npu") {
      throw py::value_error("AccessTable device must be 'cpu' or 'npu'");
    }
    if (capacity == 0) {
      capacity = static_cast<std::uint64_t>(view.size);
    }
    if (capacity < view.size ||
        capacity > std::numeric_limits<std::uint32_t>::max()) {
      throw py::value_error(
          "NPU AccessTable capacity must cover all entries and fit the AIV ABI");
    }

    py::module_ torch = py::module_::import("torch");
    const std::string npu_device = "npu:" + std::to_string(native_->device_id());
    static_assert(sizeof(Address) == sizeof(std::int64_t));
    const std::size_t array_bytes = capacity * sizeof(Address);
    constexpr std::size_t kCopyAlignment = 64;
    const std::size_t stride = (array_bytes + kCopyAlignment - 1) / kCopyAlignment * kCopyAlignment;
    const std::size_t valid_offset = 2 * stride;
    // Keep each view aligned for backends that copy the metadata separately.
    std::vector<std::uint8_t> packed(valid_offset + capacity);
    std::memcpy(packed.data(), view.addresses, view.size * sizeof(Address));
    std::memcpy(packed.data() + stride, view.lengths, view.size * sizeof(std::uint64_t));
    std::memcpy(packed.data() + valid_offset, view.valid, view.size);
    py::object storage = torch.attr("empty")(
        py::make_tuple(packed.size()), py::arg("dtype") = torch.attr("uint8"),
        py::arg("device") = npu_device);
    const auto storage_view = GetNpuTensorView(storage, "AccessTable storage");
    ThrowIfAclError(aclrtMemcpy(storage_view.data, storage_view.bytes, packed.data(),
                               packed.size(), ACL_MEMCPY_HOST_TO_DEVICE),
                    "aclrtMemcpy NPU AccessTable");
    const py::object int64 = torch.attr("int64");
    py::object addresses = storage.attr("narrow")(0, 0, array_bytes).attr("view")(int64);
    py::object lengths = storage.attr("narrow")(0, stride, array_bytes).attr("view")(int64);
    py::object valid = storage.attr("narrow")(0, valid_offset, capacity);
    return py::cast(DeviceAccessTable{handle, std::move(addresses),
                                      std::move(valid), std::move(lengths)});
  }

  void ReleaseAccessTable(const AccessTableHandle& handle) {
    ThrowIfError(native_->core().ReleaseAccessTable(handle));
  }

  // BatchFree is a control-plane operation.  It deliberately takes the same
  // Python key forms as PrepareAccessTable (a Python key sequence or a
  // contiguous one-dimensional CPU torch.int64 Tensor), rather than imposing
  // a second representation solely for the NPU Runtime binding.
  void BatchFree(const py::object& keys) {
    std::vector<KeyId> copied_keys = CopyPrepareKeys(keys);
    ThrowIfError(native_->core().BatchFree(BatchFreeRequest{std::move(copied_keys)}));
  }

  void StartBatchGetKernelProfile(bool detailed) {
    ThrowIfError(native_->SetBatchGetKernelProfiling(true, detailed));
  }

  py::list BatchGetKernelProfileSnapshot() const {
    std::vector<kvaf::BatchGetKernelProfile> profiles;
    ThrowIfError(native_->CopyBatchGetKernelProfiles(&profiles));
    py::list result;
    for (std::size_t core = 0; core < profiles.size(); ++core) {
      const kvaf::BatchGetKernelProfile& profile = profiles[core];
      py::dict item;
      item["core"] = core;
      if (profile.device_start_ns) {
        item["device_start_ns"] = profile.device_start_ns;
        item["device_finish_ns"] = profile.device_finish_ns;
        BatchGetProfile detailed{};
        detailed.worker_count = 1;
        detailed.workers[0] = profile.aicpu_profile;
        auto fields = BatchGetProfileDict(detailed);
        auto workers = fields["workers"].cast<py::list>();
        auto stages = workers[0].cast<py::dict>();
        stages["worker"] = core;
        item["stages"] = stages;
      }
      item["kernel_start_cycle"] = profile.kernel_start_cycle;
      item["setup_done_cycle"] = profile.setup_done_cycle;
      item["compact_done_cycle"] = profile.compact_done_cycle;
      item["first_doorbell_cycle"] = profile.first_doorbell_cycle;
      item["post_done_cycle"] = profile.post_done_cycle;
      item["completion_done_cycle"] = profile.completion_done_cycle;
      item["kernel_finish_cycle"] = profile.kernel_finish_cycle;
      item["active_requests"] = profile.active_requests;
      item["total_posts"] = profile.total_posts;
      item["submitted_group_count"] = profile.submitted_group_count;
      item["completed_group_count"] = profile.completed_group_count;
      item["completion_count"] = profile.completion_count;
      item["post_active_cycles"] = profile.post_active_cycles;
      item["drain_wait_cycles"] = profile.drain_wait_cycles;
      item["peak_submitted_not_drained"] = profile.peak_submitted_not_drained;
      item["ubmem_profile_detail"] = profile.ubmem_profile_detail;
      item["ubmem_setup_cycles"] = profile.ubmem_setup_cycles;
      item["ubmem_address_cycles"] = profile.ubmem_address_cycles;
      item["ubmem_submit_cycles"] = profile.ubmem_submit_cycles;
      item["ubmem_drain_cycles"] = profile.ubmem_drain_cycles;
      item["jetty_completion_wait_cycles"] =
          profile.jetty_completion_wait_cycles;
      item["jetty_completion_polls"] = profile.jetty_completion_polls;
      result.append(std::move(item));
    }
    return result;
  }

  py::list StopBatchGetKernelProfile() {
    py::list result = BatchGetKernelProfileSnapshot();
    ThrowIfError(native_->SetBatchGetKernelProfiling(false));
    return result;
  }

  // Tensor ownership remains with Python. KVAF creates no output Tensor and
  // only retains its internal Direct-HCCP execution state; callers must keep
  // input/output Tensors and either the DeviceAccessTable or the direct
  // addresses/valid Tensors alive until their stream completes BatchGet.
  py::object BatchGet(const DeviceAccessTable& access_table,
                const py::object& indices, const py::object& offsets,
                const py::object& miss_count,
                const py::object& output_indices, const py::object& output,
                const py::object& stream, bool synchronize, bool profile,
                const py::object& hbm_region) {
    return BatchGetImpl(access_table.source(), access_table.addresses(),
                 access_table.valid(), indices, offsets, miss_count, output_indices,
                 output, stream, synchronize, profile, hbm_region);
  }

  // This overload accepts a caller-owned device table directly. Since bare
  // Tensors carry no AccessTableHandle, Runtime validates their NPU layout but
  // cannot validate a corresponding Host AccessTable lifetime or entry length.
  py::object BatchGetFromTensors(const py::object& addresses,
                           const py::object& valid,
                           const py::object& indices,
                           const py::object& offsets,
                           const py::object& miss_count,
                           const py::object& output_indices,
                           const py::object& output,
                           const py::object& stream, bool synchronize, bool profile,
                           const py::object& hbm_region) {
    return BatchGetImpl(AccessTableHandle{}, addresses, valid, indices, offsets, miss_count,
                 output_indices, output, stream, synchronize, profile, hbm_region);
  }

  bool CanEnqueueRangeGetWhileWriting(const py::object& output, const py::object& stream) const {
    if (!Initialized()) return false;
    const auto view = GetNpuTensorView(output, "BatchGetRanges output");
    return native_->core().CanEnqueueRangeGetWhileWriting(
        {view.data, view.bytes, DeviceKind::kNpu}, ResolveStream(stream));
  }

  py::object BatchGetRanges(const DeviceAccessTable& table, const py::object& indices,
                            const py::object& source_offsets, const py::object& lengths,
                            const py::object& request_count, const py::object& output_offsets,
                            const py::object& output, const py::object& stream,
                            bool synchronize, bool profile, std::int64_t read_chunk_bytes,
                            const py::object& hbm_region, std::uint64_t profile_id) {
    if (profile) throw py::value_error("range Get does not support stage profiling");
    if (profile_id && !SupportsDeferredBatchGetRelease())
      throw py::value_error("range Get profile_id requires initialized AICPU URMA range Get");
    if (read_chunk_bytes < 0 || static_cast<std::uint64_t>(read_chunk_bytes) > UINT32_MAX)
      throw py::value_error("read_chunk_bytes must be in [0, UINT32_MAX]; 0 disables software splitting");
    const std::string device = "npu:" + std::to_string(native_->device_id());
    auto tensor = [&](const py::object& value, const char* name, const char* dtype) {
      const auto view = GetNpuTensorView(value, name);
      if (view.shape.size() != 1 || py::str(value.attr("dtype")).cast<std::string>() != dtype ||
          py::str(value.attr("device")).cast<std::string>() != device)
        throw py::value_error(std::string(name) + " must be a 1D " + dtype + " Tensor on " + device);
      return view;
    };
    const auto i = tensor(indices, "indices", "torch.int32");
    const auto s = tensor(source_offsets, "source_offsets", "torch.int64");
    const auto l = tensor(lengths, "lengths", "torch.int64");
    const auto c = tensor(request_count, "request_count", "torch.int32");
    const auto d = tensor(output_offsets, "output_offsets", "torch.int64");
    const auto o = tensor(output, "output", "torch.uint8");
    const auto a = tensor(table.addresses(), "addresses", "torch.int64");
    const auto v = tensor(table.valid(), "valid", "torch.uint8");
    const auto z = tensor(table.lengths(), "table lengths", "torch.int64");
    auto buffer = [](const NpuTensorView& t) {
      return ConstBufferView{t.data, t.bytes, DeviceKind::kNpu};
    };
    const BatchGetRangesRequest request{table.source(), buffer(i), buffer(s), buffer(l),
        buffer(c), buffer(d), {o.data, o.bytes, DeviceKind::kNpu},
        {buffer(a), buffer(v), buffer(z)}, static_cast<std::uint32_t>(read_chunk_bytes)};
    BatchGetRangesProfile timings{profile_id};
    BatchGetExecutionOptions execution{ResolveStream(stream), synchronize, nullptr};
    if (profile_id) execution.range_profile = &timings;
    if (!hbm_region.is_none()) {
      if (!roce_backend_) throw py::value_error("range Get hbm_region requires RoCE");
      execution.hbm_region = ResolveHbmRegion(hbm_region);
    } else {
      execution.hbm_owner = AcquireHbmOwner(output, o, &execution.hbm_storage);
    }
    ThrowIfError(native_->core().BatchGetRanges(request, execution));
    if (!profile_id) return py::none();
    py::dict result;
    result["prev_get_drain_us"] = timings.prev_get_drain_ns / 1000.0;
    result["prev_get_wait_us"] = timings.prev_get_wait_ns / 1000.0;
    result["prepare_us"] = timings.prepare_ns / 1000.0;
    result["enqueue_us"] = timings.enqueue_ns / 1000.0;
    return result;
  }

  void CheckBatchGetRangesStatus(const py::object& stream) {
    ThrowIfError(native_->core().CheckBatchGetRangesStatus(ResolveStream(stream)));
  }

 private:
  void CopyPutLayout(const py::object& keys, const py::object& offsets,
                     const py::object& lengths, BatchPutRequest& request) {
    CopyPrepareKeysInto(keys, &request.keys);
    CopyCpuUint64SequenceInto(offsets, "BatchPut input_offsets", &request.input_offsets);
    CopyCpuUint64SequenceInto(lengths, "BatchPut lengths", &request.lengths);
  }

  std::shared_ptr<HbmRegion> ResolveHbmRegion(const py::object& object) const {
    if (!py::isinstance<PythonHbmRegion>(object)) {
      throw py::type_error("hbm_region must be a kvaf.HbmRegion returned by this Runtime");
    }
    const auto& handle = py::cast<const PythonHbmRegion&>(object);
    if (handle.runtime_identity_ != runtime_identity_) {
      throw py::value_error("HBM region belongs to a different NpuRuntime");
    }
    if (!handle.region_ || handle.region_->closed()) {
      throw py::value_error("HBM region is closed or unregistered");
    }
    return handle.region_;
  }

  std::shared_ptr<void> AcquireHbmOwner(const py::object& tensor, const NpuTensorView& view,
                                        ConstBufferView* range,
                                        bool require_cache_option = true) {
    if ((require_cache_option && !roce_cache_hbm_) ||
        !py::hasattr(tensor, "untyped_storage")) return {};
    py::object storage = tensor.attr("untyped_storage")();
    if (!py::hasattr(storage, "_cdata") || !py::hasattr(storage, "data_ptr") ||
        !py::hasattr(storage, "nbytes")) return {};
    const auto identity = storage.attr("_cdata").cast<std::uintptr_t>();
    const auto base = storage.attr("data_ptr")().cast<std::uintptr_t>();
    const auto bytes = storage.attr("nbytes")().cast<std::size_t>();
    const auto address = reinterpret_cast<std::uintptr_t>(view.data);
    if (identity == 0 || base == 0 || address < base || view.bytes > bytes ||
        address - base > bytes - view.bytes) return {};
    *range = {reinterpret_cast<const void*>(base), bytes, DeviceKind::kNpu};

    // Tensor views share a StorageImpl. Its identity is stable while the
    // strong Python storage reference owned by the MR is alive.
    const auto existing = hbm_owners_.find(identity);
    if (existing != hbm_owners_.end()) {
      if (auto owner = existing->second.lock()) return owner;
    }
    for (auto it = hbm_owners_.begin(); it != hbm_owners_.end();) {
      if (it->second.expired()) it = hbm_owners_.erase(it);
      else ++it;
    }
    auto owner = std::shared_ptr<void>(storage.release().ptr(), [](void* object) {
      py::gil_scoped_acquire gil;
      Py_DECREF(static_cast<PyObject*>(object));
    });
    hbm_owners_.emplace(identity, owner);
    return owner;
  }

  py::object BatchGetImpl(const AccessTableHandle& access_table,
                    const py::object& addresses, const py::object& valid,
                    const py::object& indices, const py::object& offsets,
                    const py::object& miss_count,
                    const py::object& output_indices,
                    const py::object& output, const py::object& stream,
                    bool synchronize, bool profile,
                    const py::object& hbm_region) {
    if (profile && (!synchronize || !aicpu_backend_))
      throw py::value_error("profile=True requires the AICPU backend and synchronize=True");
    const auto begin = profile ? BatchGetProfileNowNs() : 0U;
    const NpuTensorView index_view = GetNpuTensorView(indices, "indices");
    const NpuTensorView offset_view = GetNpuTensorView(offsets, "offsets");
    const NpuTensorView miss_count_view =
        GetNpuTensorView(miss_count, "miss_count");
    const NpuTensorView output_index_view =
        GetNpuTensorView(output_indices, "output_indices");
    const NpuTensorView output_view = GetNpuTensorView(output, "output");
    const NpuTensorView address_view = GetNpuTensorView(addresses, "addresses");
    const NpuTensorView valid_view = GetNpuTensorView(valid, "valid");
    if (index_view.shape.size() != 1 || offset_view.shape.size() != 1 ||
        output_index_view.shape.size() != 1 || output_view.shape.size() < 2 ||
        index_view.element_bytes != sizeof(std::int32_t) ||
        offset_view.element_bytes != sizeof(std::int32_t) ||
        output_index_view.element_bytes != sizeof(std::int32_t) ||
        miss_count_view.element_bytes != sizeof(std::int32_t) ||
        miss_count_view.bytes != sizeof(std::int32_t) ||
        index_view.bytes != offset_view.bytes ||
        index_view.bytes != output_index_view.bytes ||
        address_view.element_bytes != sizeof(Address) ||
        valid_view.element_bytes != sizeof(std::uint8_t) ||
        valid_view.bytes != address_view.bytes / sizeof(Address) ||
        output_view.shape.front() <= 0 ||
        output_view.bytes % static_cast<std::size_t>(output_view.shape.front()) != 0) {
      throw py::value_error("BatchGet Tensors do not satisfy the NPU layout contract");
    }
    const std::uint64_t output_rows =
        static_cast<std::uint64_t>(output_view.shape.front());
    const std::uint64_t output_block_bytes = output_view.bytes / output_rows;
    if (output_block_bytes != native_->batch_get_token_bytes()) {
      throw py::value_error(
          "BatchGet output Tensor row size does not match batch_get_token_bytes");
    }
    const BatchGetRequest request{
        access_table,
        ConstBufferView{index_view.data, index_view.bytes, DeviceKind::kNpu},
        ConstBufferView{offset_view.data, offset_view.bytes, DeviceKind::kNpu},
        ConstBufferView{miss_count_view.data, miss_count_view.bytes, DeviceKind::kNpu},
        ConstBufferView{output_index_view.data, output_index_view.bytes,
                        DeviceKind::kNpu},
        MutableBufferView{output_view.data, output_view.bytes, DeviceKind::kNpu},
        output_block_bytes,
        native_->batch_get_tokens_per_block(),
        AccessTableDeviceView{
            ConstBufferView{address_view.data, address_view.bytes, DeviceKind::kNpu},
            ConstBufferView{valid_view.data, valid_view.bytes, DeviceKind::kNpu}}};
    const aclrtStream acl_stream = ResolveStream(stream);
    auto timings = profile ? std::make_unique<BatchGetProfile>() : nullptr;
    const auto native_begin = profile ? BatchGetProfileNowNs() : 0U;
    BatchGetExecutionOptions execution{acl_stream, synchronize, timings.get()};
    if (hbm_region.is_none()) {
      execution.hbm_owner = AcquireHbmOwner(output, output_view, &execution.hbm_storage);
    } else {
      execution.hbm_region = ResolveHbmRegion(hbm_region);
    }
    ThrowIfError(native_->core().BatchGet(request, execution));
    if (!profile) return py::none();
    const auto end = BatchGetProfileNowNs();
    auto result = BatchGetProfileDict(*timings);
    result["binding_prepare_us"] = (native_begin - begin) / 1000.0;
    result["native_call_us"] = (end - native_begin) / 1000.0;
    result["binding_total_us"] = (end - begin) / 1000.0;
    return result;
  }

 public:
  void Shutdown() {
    ThrowIfError(native_->Shutdown());
    hbm_owners_.clear();
  }

  void CheckBatchGetStatus(const py::object& stream) {
    ThrowIfError(native_->CheckBatchGetStatus(ResolveStream(stream)));
  }

 private:
  std::unique_ptr<::kvaf::NpuRuntime> native_;
  bool aicpu_backend_{false};
  const bool deferred_range_release_backend_;
  const bool roce_backend_;
  const bool roce_cache_hbm_;
  const std::uint64_t runtime_identity_;
  std::unordered_map<std::uintptr_t, std::weak_ptr<void>> hbm_owners_;
  // Runtime::BatchPut is synchronous, so these vectors can be reused after
  // each call and avoid allocator churn in the measured loop.
  BatchPutRequest batch_put_request_;
};

}  // namespace

void BindNpuPythonRuntime(py::module_& module) {
  py::class_<PythonHbmRegion>(module, "HbmRegion")
      .def_property_readonly("closed", &PythonHbmRegion::closed)
      .def_property_readonly("device_id", &PythonHbmRegion::device_id)
      .def_property_readonly("base", &PythonHbmRegion::base)
      .def_property_readonly("bytes", &PythonHbmRegion::bytes);

  py::class_<DeviceAccessTable>(module, "DeviceAccessTable")
      .def_property_readonly("addresses", &DeviceAccessTable::addresses)
      .def_property_readonly("valid", &DeviceAccessTable::valid)
      .def_property_readonly("lengths", &DeviceAccessTable::lengths)
      .def_property_readonly("source_id", [](const DeviceAccessTable& table) {
        return table.source().opaque;
      });

  auto runtime = py::class_<NpuPythonRuntime>(module, "NpuRuntime");
  python_binding::BindNpuRuntimeConstructor(runtime);
  runtime.def("batch_get_ranges", &NpuPythonRuntime::BatchGetRanges,
      py::arg("device_access_table"), py::arg("indices"), py::arg("source_offsets"),
      py::arg("lengths"), py::arg("request_count"), py::arg("output_offsets"),
      py::arg("output"), py::arg("stream") = py::none(),
      py::arg("synchronize") = false, py::arg("profile") = false,
      py::kw_only(), py::arg("read_chunk_bytes") = 0, py::arg("hbm_region") = py::none(),
      py::arg("profile_id") = 0,
      "Read variable byte ranges on AIV URMA, AICPU GatherRead, or Host CPU RoCE in eager mode. "
      "Caller owns Tensor lifetimes and disjoint output ranges. On AICPU URMA, a nonzero profile_id "
      "returns host timings and tags the device timing emitted at completion.")
      .def("can_enqueue_range_get_while_writing", &NpuPythonRuntime::CanEnqueueRangeGetWhileWriting,
           py::arg("output"), py::arg("stream") = py::none(),
           "Check whether an asynchronous range Get can enqueue behind the pending write.")
      .def("check_batch_get_ranges_status", &NpuPythonRuntime::CheckBatchGetRangesStatus,
           py::arg("stream") = py::none(), "Wait and check the latest range Get on its execution stream.");
  runtime.def("link_to", &NpuPythonRuntime::LinkTo, py::arg("address"),
           "Connect this NPU Runtime to a CPU Runtime service before initialize.")
      .def("initialize", &NpuPythonRuntime::Initialize, py::arg("ddr_bytes"),
           py::arg("slot_size"))
      .def("shutdown", &NpuPythonRuntime::Shutdown)
      .def("check_batch_get_status", &NpuPythonRuntime::CheckBatchGetStatus,
           py::arg("stream") = py::none(),
           "Synchronize and check AICPU BatchGet results outside capture. Retains the first failed replay.")
      .def("register_hbm", &NpuPythonRuntime::RegisterHbm, py::arg("tensor"),
           "Register a Tensor's full NPU storage for reuse by RoCE BatchPut/Get.")
      .def("unregister_hbm", &NpuPythonRuntime::UnregisterHbm, py::arg("region"),
           "Stop new uses and wait for in-flight RoCE operations before deregistering HBM.")
      .def_property_readonly("initialized", &NpuPythonRuntime::Initialized)
      .def_property_readonly("device_id", &NpuPythonRuntime::DeviceId)
      .def_property_readonly("allocation_mode", &NpuPythonRuntime::AllocationModeValue)
      .def_property_readonly("npu_core_count", &NpuPythonRuntime::NpuCoreCount)
      .def_property_readonly("jettys_per_core", &NpuPythonRuntime::JettysPerCore)
      .def_property_readonly("npu_eids", &NpuPythonRuntime::NpuEids)
      .def_property_readonly("batch_get_token_bytes",
                             &NpuPythonRuntime::BatchGetTokenBytes)
      .def_property_readonly("batch_get_tokens_per_block",
                             &NpuPythonRuntime::BatchGetTokensPerBlock)
      .def_property_readonly("remote_region", &NpuPythonRuntime::RemoteRegion)
      .def("batch_put", &NpuPythonRuntime::BatchPut, py::arg("keys"),
           py::arg("source"), py::arg("input_offsets"), py::arg("lengths"),
           py::arg("stream") = py::none(), py::arg("hbm_region") = py::none(),
           "Synchronously write variable-size packed NPU blocks. keys, input_offsets, and "
           "lengths are CPU integer sequences or contiguous CPU int64 tensors "
           "with one entry per key; "
           "stream=None uses torch.npu.current_stream(). An optional hbm_region reuses "
           "an explicitly registered source allocation.")
      .def_property_readonly("supports_async_batch_put", &NpuPythonRuntime::SupportsAsyncBatchPut)
      .def_property_readonly("supports_deferred_batch_get_release",
                             &NpuPythonRuntime::SupportsDeferredBatchGetRelease,
                             "Whether AICPU range Get completion is checked when its table is released.")
      .def_property_readonly("supports_batch_get_ranges_profile",
                             &NpuPythonRuntime::SupportsDeferredBatchGetRelease,
                             "Whether nonzero profile_id is supported for range Get timings.")
      .def("prepare_put", &NpuPythonRuntime::PreparePut, py::arg("keys"),
           py::arg("input_offsets"), py::arg("lengths"), py::kw_only(), py::arg("profile") = false,
           "Reserve DDR for an AICPU URMA write.")
      .def("submit_put", &NpuPythonRuntime::SubmitPut, py::arg("handle"), py::arg("source"),
           py::arg("stream") = py::none(), "Enqueue the prepared write and retain its source storage.")
      .def("finish_put", &NpuPythonRuntime::FinishPut, py::arg("handle"),
           "Wait for the submitted write and commit its keys. Return timings in microseconds if requested.")
      .def("abort_put", &NpuPythonRuntime::AbortPut, py::arg("handle"),
           "Cancel a reservation. Returns False while device access may still be in flight.")
      .def("prepare_access_table", &NpuPythonRuntime::PrepareAccessTable,
           py::arg("keys"))
      .def("access_table_view", &NpuPythonRuntime::AccessTableView,
           py::arg("access_table"), py::arg("device") = "cpu",
           py::arg("capacity") = 0)
      .def("release_access_table", &NpuPythonRuntime::ReleaseAccessTable,
           py::arg("access_table"))
      .def("batch_free", &NpuPythonRuntime::BatchFree, py::arg("keys"),
           "Release the supplied keys from the Runtime metadata store. keys "
           "accepts a Python key sequence or a contiguous one-dimensional "
           "CPU torch.int64 Tensor.")
      .def("start_batch_get_kernel_profile",
           &NpuPythonRuntime::StartBatchGetKernelProfile,
           py::arg("detailed") = false,
           "Enable the per-core BatchGet kernel cycle timeline.")
      .def("batch_get_kernel_profile",
           &NpuPythonRuntime::BatchGetKernelProfileSnapshot,
           "Copy the latest completed per-core BatchGet kernel timeline.")
      .def("stop_batch_get_kernel_profile",
           &NpuPythonRuntime::StopBatchGetKernelProfile,
           "Copy the latest timeline and disable BatchGet kernel profiling.")
      .def("batch_get", &NpuPythonRuntime::BatchGet,
           py::arg("device_access_table"), py::arg("indices"), py::arg("offsets"),
           py::arg("miss_count"),
           py::arg("output_indices"), py::arg("output"),
           py::arg("stream") = py::none(), py::arg("synchronize") = false,
           py::arg("profile") = false, py::arg("hbm_region") = py::none(),
           "Submit BatchGet from NPU Tensors. stream=None uses torch.npu.current_stream(); "
           "the default returns after enqueueing work on that stream. AICPU profile=True "
           "requires synchronize=True and returns a stage timing dictionary. An optional "
           "hbm_region reuses an explicitly registered output allocation.")
      .def("batch_get", &NpuPythonRuntime::BatchGetFromTensors,
           py::arg("addresses"), py::arg("valid"), py::arg("indices"),
           py::arg("offsets"), py::arg("miss_count"), py::arg("output_indices"),
           py::arg("output"), py::arg("stream") = py::none(),
           py::arg("synchronize") = false,
           py::arg("profile") = false, py::arg("hbm_region") = py::none(),
           "Submit BatchGet from caller-owned NPU addresses and valid Tensors. "
           "stream=None uses torch.npu.current_stream(); the default returns "
           "after enqueueing work on that stream. AICPU profile=True requires "
           "synchronize=True and returns a stage timing dictionary. An optional "
           "hbm_region reuses an explicitly registered output allocation.");
}

}  // namespace kvaf
