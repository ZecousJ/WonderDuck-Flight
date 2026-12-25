#pragma once
#include <stddef.h>
#include <stdint.h>

namespace wd {

// Minimal TBS Crossfire / ExpressLRS (CRSF 420000 bps) RC-channel parser for independent
// hardware kill-switch on MicoAir405v2 UART1 (PA9/PA10), completely bypassing RK3566 (#23).
class CrsfKillReceiver {
 public:
  static constexpr uint8_t kSyncByte = 0xC8;
  static constexpr uint8_t kTypeRcChannels = 0x16;
  static constexpr uint8_t kPayloadLen = 22;   // 16 x 11-bit channels
  static constexpr uint16_t kArmThresh = 1100; // CRSF 11-bit (~1600 us -> armed when >= 1100)
  static constexpr uint32_t kRcTimeoutMs = 500;

  bool feed(uint8_t byte, uint32_t now_ms) {
    if (idx_ == 0) {
      if (byte == kSyncByte || byte == 0xEA) {
        buf_[idx_++] = byte;
      }
      return false;
    }
    if (idx_ == 1) {
      len_ = byte;
      if (len_ < 2 || len_ > 62) {
        idx_ = 0;
        return false;
      }
      buf_[idx_++] = byte;
      return false;
    }
    buf_[idx_++] = byte;
    if (idx_ >= static_cast<size_t>(len_) + 2u) {
      const size_t frame_len = idx_;
      idx_ = 0;
      if (buf_[2] == kTypeRcChannels && frame_len == 26u) {
        const uint8_t crc = crc8DvbS2(buf_ + 2, 23);
        if (crc == buf_[25]) {
          // Unpack CH5 (index 4, 11-bit packed starting at bit 44 of payload buf_[3..24])
          ch5_raw_ = unpack11(buf_ + 3, 4);
          last_rx_ms_ = now_ms;
          has_signal_ = true;
          return true;
        }
      }
    }
    return false;
  }

  // Returns true ONLY when a fresh ELRS frame is present and CH5 arm switch is HIGH.
  bool allowArmed(uint32_t now_ms) const {
    return has_signal_ && (now_ms - last_rx_ms_) <= kRcTimeoutMs && ch5_raw_ >= kArmThresh;
  }

  uint16_t ch5Raw() const { return ch5_raw_; }

 private:
  uint8_t buf_[64] = {0};
  size_t idx_ = 0;
  uint8_t len_ = 0;
  uint16_t ch5_raw_ = 0;
  uint32_t last_rx_ms_ = 0;
  bool has_signal_ = false;

  static uint8_t crc8DvbS2(const uint8_t *p, size_t n) {
    uint8_t c = 0;
    while (n--) {
      c ^= *p++;
      for (int i = 0; i < 8; ++i) {
        c = (c & 0x80u) ? static_cast<uint8_t>((c << 1) ^ 0xD5u)
                        : static_cast<uint8_t>(c << 1);
      }
    }
    return c;
  }

  static uint16_t unpack11(const uint8_t *payload, unsigned ch) {
    const unsigned bit_pos = ch * 11u;
    const unsigned byte_pos = bit_pos / 8u;
    const unsigned bit_off = bit_pos % 8u;
    const uint32_t word = static_cast<uint32_t>(payload[byte_pos]) |
                          (static_cast<uint32_t>(payload[byte_pos + 1]) << 8) |
                          (static_cast<uint32_t>(payload[byte_pos + 2]) << 16);
    return static_cast<uint16_t>((word >> bit_off) & 0x07FFu);
  }
};

}  // namespace wd
