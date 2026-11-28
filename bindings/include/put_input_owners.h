#pragma once

#include <pybind11/pybind11.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>

namespace kvaf::python_binding {

// Native code retains only the token, never a PyObject. All methods and the
// destructor run with the GIL. A cached allocation must not be resized through
// any alias; retaining its Storage prevents normal destruction, not resize_.
class PutInputOwners {
 public:
  explicit PutInputOwners(std::size_t capacity = 256) : capacity_(capacity) {}

  std::shared_ptr<const void> Acquire(const pybind11::object& source,
                                     const void* data, std::size_t bytes,
                                     std::uint32_t device,
                                     pybind11::object* storage_owner = nullptr) {
    if (!capacity_) return {};
    const Key key{reinterpret_cast<std::uintptr_t>(data), bytes, device};
    auto found = entries_.find(key);
    if (found != entries_.end()) {
      if (auto token = found->second.token.lock()) {
        if (storage_owner) *storage_owner = found->second.storage;
        return token;
      }
      entries_.erase(found);
    }
    Sweep();
    // Capacity limits cache admission only. Uncached inputs still work, using
    // a transient registration; unknown native work is never evicted.
    if (entries_.size() >= capacity_) return {};
    const auto storage_method = pybind11::getattr(source, "untyped_storage", pybind11::none());
    if (storage_method.is_none()) return {};
    auto storage = storage_method();
    if (storage.is_none()) return {};
    if (storage_owner) *storage_owner = storage;
    std::shared_ptr<const void> token = std::make_shared<unsigned char>(0);
    entries_.emplace(key, Entry{token, std::move(storage)});
    return token;
  }

  void Sweep() {
    for (auto it = entries_.begin(); it != entries_.end();) {
      if (it->second.token.expired()) it = entries_.erase(it);
      else ++it;
    }
  }

  // A failed native shutdown still owns DMA resources. Match the Runtime's
  // quarantine policy instead of dropping the last Python storage reference.
  void Abandon() {
    for (auto& entry : entries_) (void)entry.second.storage.release();
    entries_.clear();
  }

  std::size_t size() const { return entries_.size(); }

 private:
  struct Key {
    std::uintptr_t data;
    std::size_t bytes;
    std::uint32_t device;
    bool operator==(const Key& other) const {
      return data == other.data && bytes == other.bytes && device == other.device;
    }
  };
  struct Hash {
    std::size_t operator()(const Key& key) const {
      auto value = std::hash<std::uintptr_t>{}(key.data);
      value ^= std::hash<std::size_t>{}(key.bytes) + 0x9e3779b9U + (value << 6) + (value >> 2);
      return value ^ std::hash<std::uint32_t>{}(key.device);
    }
  };
  struct Entry {
    std::weak_ptr<const void> token;
    pybind11::object storage;
  };
  std::size_t capacity_;
  std::unordered_map<Key, Entry, Hash> entries_;
};

}  // namespace kvaf::python_binding
