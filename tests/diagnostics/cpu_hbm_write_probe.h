#pragma once

#include <algorithm>
#include <charconv>
#include <cstring>
#include <initializer_list>
#include <map>
#include <stdexcept>
#include <string_view>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include "cpu_push_get_layout.h"
#include "hbm_read_protocol.h"
#include "offload_client.h"

namespace kvaf::write_probe {

inline constexpr uint32_t kMagic = 0x4b565750, kVersion = 1;
inline constexpr uint8_t kGuard = 0xa5;
enum class Reply : uint32_t { Ready = 1, Complete, Failed, Verified };

struct Hello {
  uint32_t magic{kMagic}, version{kVersion};
  uint32_t rows{}, token_bytes{}, jettys{};
  offload::ConnectionDesc cpu;
};
struct Target {
  offload::ConnectionDesc connection;
  offload::MemoryDesc memory;
};

inline void Require(bool ok, const std::string& error) {
  if (!ok) throw std::runtime_error(error);
}
inline void Check(const Status& status) { Require(status.ok(), status.message()); }

inline cpu_push::Layout LayoutFor(const Hello& hello) {
  cpu_push::Layout layout;
  Require(hello.magic == kMagic && hello.version == kVersion && hello.cpu.token &&
          hello.rows && hello.rows <= kDefaultGetWindow && hello.jettys &&
          hello.jettys <= std::min(hello.rows, offload::kChannelCount) &&
          hello.token_bytes <= UINT16_MAX &&
          cpu_push::MakeLayout(hello.token_bytes, 1, &layout, kDefaultGetWindow, hello.jettys),
          "invalid WRITE probe shape or protocol");
  return layout;
}

inline std::string EidHex(const uint8_t* bytes) {
  constexpr char digits[] = "0123456789abcdef";
  std::string hex(32, '0');
  for (unsigned i = 0; i < 16; ++i) {
    hex[i * 2] = digits[bytes[i] >> 4];
    hex[i * 2 + 1] = digits[bytes[i] & 15];
  }
  return hex;
}

inline uint8_t PayloadByte(uint32_t row, uint32_t byte) {
  return uint8_t((row >> ((byte & 1) * 8)) * 131 + byte * 17);
}

class Args {
 public:
  Args(int argc, char** argv, std::initializer_list<std::string_view> allowed) {
    for (int i = 1; i < argc; i += 2) {
      const std::string_view key = argv[i];
      Require(i + 1 < argc && std::find(allowed.begin(), allowed.end(), key) != allowed.end(),
              "unknown or incomplete option " + std::string(key));
      Require(values_.try_emplace(key, argv[i + 1]).second, "duplicate option " + std::string(key));
    }
  }
  std::string Get(std::string_view key, std::string_view fallback = {}) const {
    const auto it = values_.find(key);
    return std::string(it == values_.end() ? fallback : it->second);
  }
  std::string Required(std::string_view key) const {
    auto value = Get(key);
    Require(!value.empty(), "missing " + std::string(key));
    return value;
  }
  uint32_t UInt(std::string_view key, const char* fallback, uint32_t min, uint32_t max) const {
    const auto value = fallback ? Get(key, fallback) : Required(key);
    uint32_t parsed = 0;
    const auto result = std::from_chars(value.data(), value.data() + value.size(), parsed);
    Require(result.ec == std::errc{} && result.ptr == value.data() + value.size() &&
            min <= parsed && parsed <= max, "invalid " + std::string(key));
    return parsed;
  }
 private:
  std::map<std::string_view, std::string_view> values_;
};

class Socket {
 public:
  explicit Socket(int value) : fd_(value) { Require(fd_ >= 0, "open probe control socket"); }
  ~Socket() { close(fd_); }
  Socket(const Socket&) = delete;
  Socket& operator=(const Socket&) = delete;
  int fd() const { return fd_; }

  void SetTimeout() const {
    const timeval timeout{300, 0};
    Require(setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) == 0 &&
            setsockopt(fd_, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout)) == 0,
            "configure probe control timeout");
  }
  template<class T> void Send(const T& value) const {
    Require(offload::WriteBytes(fd_, &value, sizeof(value)), "send probe control record");
  }
  template<class T> T Read() const {
    T value{};
    Require(offload::ReadBytes(fd_, &value, sizeof(value)), "receive probe control record");
    return value;
  }
 private:
  int fd_;
};

}  // namespace kvaf::write_probe
