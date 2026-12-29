#pragma once
#include <stddef.h>
#include <stdint.h>
#include <string.h>

namespace hx {

constexpr uint8_t kLeftId = 21;
constexpr uint8_t kRightId = 22;
constexpr uint8_t kBroadcastId = 0xFE;
constexpr uint16_t kNeutralTick = 2048;

constexpr uint8_t kInstPing = 0x01;
constexpr uint8_t kInstRead = 0x02;
constexpr uint8_t kInstWrite = 0x03;
constexpr uint8_t kInstSyncWrite = 0x83;

constexpr uint8_t kRegId = 5;
constexpr uint8_t kRegOffsetL = 31;          // 2-byte NVS position calibration offset (sign bit 11)
constexpr uint8_t kRegTorqueEnable = 40;     // 0=off, 1=on, 128=midpoint calibration (current pos -> 2048 in NVS)
constexpr uint8_t kTorqueMidpointCalib = 128;
constexpr uint8_t kRegAccel = 41;            // 0 = max acceleration (disable internal trapezoidal ramp)
constexpr uint8_t kRegGoalPosL = 42;
constexpr uint8_t kRegLock = 55;
constexpr uint8_t kRegPresentPosL = 56;

// Convert angle in 0.1 deg (decideg) to 12-bit FeeTech/Hiwonder servo ticks (0..4095).
inline uint16_t positionFromDecideg(int16_t ddeg) {
  int32_t delta = (static_cast<int32_t>(ddeg) * 4096 + (ddeg < 0 ? -1800 : 1800)) / 3600;
  int32_t raw = static_cast<int32_t>(kNeutralTick) + delta;
  if (raw < 0) raw = 0;
  if (raw > 4095) raw = 4095;
  return static_cast<uint16_t>(raw);
}

// Convert 12-bit servo ticks (0..4095) back to 0.1 deg (decideg) relative to neutral.
inline int16_t decidegFromPosition(uint16_t raw) {
  int32_t diff = static_cast<int32_t>(raw) - static_cast<int32_t>(kNeutralTick);
  int32_t ddeg = (diff * 3600 + (diff < 0 ? -2048 : 2048)) / 4096;
  return static_cast<int16_t>(ddeg);
}

inline size_t buildPing(uint8_t *b, uint8_t id) {
  b[0] = 0xFF;
  b[1] = 0xFF;
  b[2] = id;
  b[3] = 2;
  b[4] = kInstPing;
  b[5] = static_cast<uint8_t>(~(id + 2u + kInstPing));
  return 6;
}

inline bool parsePingReplyAuto(const uint8_t *buf, size_t len,
                               const uint8_t *tx_req, size_t tx_len,
                               uint8_t &id_out, uint8_t &err_out) {
  size_t start = 0;
  if (tx_req != nullptr && tx_len > 0 && len >= tx_len &&
      memcmp(buf, tx_req, tx_len) == 0) {
    start = tx_len;
  }
  for (size_t i = start; i + 6 <= len; ++i) {
    if (buf[i] == 0xFF && buf[i + 1] == 0xFF && buf[i + 3] == 2) {
      const uint8_t id = buf[i + 2];
      const uint8_t err = buf[i + 4];
      const uint8_t chk = static_cast<uint8_t>(~(id + 2u + err));
      if (buf[i + 5] == chk) {
        id_out = id;
        err_out = err;
        return true;
      }
    }
  }
  return false;
}

inline size_t buildWrite(uint8_t *b, uint8_t id, uint8_t addr,
                         const uint8_t *data, size_t n) {
  b[0] = 0xFF;
  b[1] = 0xFF;
  b[2] = id;
  b[3] = static_cast<uint8_t>(n + 3);
  b[4] = kInstWrite;
  b[5] = addr;
  unsigned sum = id + b[3] + kInstWrite + addr;
  for (size_t i = 0; i < n; ++i) {
    b[6 + i] = data[i];
    sum += data[i];
  }
  b[6 + n] = static_cast<uint8_t>(~sum);
  return 7 + n;
}

// Broadcast SYNC_WRITE (0xFE, 0x83) for two servos in one atomic frame:
// guaranteed silent (zero status replies -> zero half-duplex bus collisions) and simultaneous.
inline size_t buildSyncWrite2(uint8_t *b, uint8_t addr,
                              uint8_t id1, const uint8_t *d1,
                              uint8_t id2, const uint8_t *d2, size_t n) {
  const uint8_t pkt_len = static_cast<uint8_t>(4u + 2u * (1u + n));
  b[0] = 0xFF;
  b[1] = 0xFF;
  b[2] = kBroadcastId;
  b[3] = pkt_len;
  b[4] = kInstSyncWrite;
  b[5] = addr;
  b[6] = static_cast<uint8_t>(n);
  size_t pos = 7;
  b[pos++] = id1;
  for (size_t i = 0; i < n; ++i) b[pos++] = d1[i];
  b[pos++] = id2;
  for (size_t i = 0; i < n; ++i) b[pos++] = d2[i];
  unsigned sum = 0;
  for (size_t i = 2; i < pos; ++i) sum += b[i];
  b[pos++] = static_cast<uint8_t>(~sum);
  return pos;
}

inline bool parseReadReply(const uint8_t *buf, size_t len, uint8_t id,
                           uint8_t *out, uint8_t expected_n) {
  const size_t frame_len = static_cast<size_t>(expected_n) + 6u;
  for (size_t i = 0; i + frame_len <= len; ++i) {
    const uint8_t *p = buf + i;
    if (p[0] != 0xFF || p[1] != 0xFF || p[2] != id || p[3] != expected_n + 2u) continue;
    unsigned sum = 0;
    for (size_t j = 2; j < frame_len; ++j) sum += p[j];
    if ((sum & 0xFFu) != 0xFFu || p[4] != 0) continue;
    memcpy(out, p + 5, expected_n);
    return true;
  }
  return false;
}

inline size_t buildRead(uint8_t *b, uint8_t id, uint8_t addr, uint8_t count) {
  b[0] = 0xFF;
  b[1] = 0xFF;
  b[2] = id;
  b[3] = 4;
  b[4] = kInstRead;
  b[5] = addr;
  b[6] = count;
  unsigned sum = id + 4u + kInstRead + addr + count;
  b[7] = static_cast<uint8_t>(~sum);
  return 8;
}

// One contiguous read covers torque enable (40) and the position word (56..57).
constexpr uint8_t kFeedbackBytes = kRegPresentPosL + 2 - kRegTorqueEnable;
constexpr size_t kFeedbackFrame = kFeedbackBytes + 6;

struct MotionFeedback {
  uint16_t position;
  uint8_t torque;
};

inline bool parseFeedback(const uint8_t *buf, size_t len, uint8_t id, MotionFeedback &out) {
  // A BusLinker echo has LEN=4, so it cannot be the requested feedback packet.
  for (size_t i = 0; i + kFeedbackFrame <= len; ++i) {
    const uint8_t *p = buf + i;
    if (p[0] != 0xff || p[1] != 0xff || p[2] != id || p[3] != kFeedbackBytes + 2) continue;
    unsigned sum = 0;
    for (size_t j = 2; j < kFeedbackFrame; ++j) sum += p[j];
    if ((sum & 0xffu) != 0xffu || p[4] != 0) continue;
    const uint8_t *position = p + 5 + (kRegPresentPosL - kRegTorqueEnable);
    const uint16_t raw = position[0] | (static_cast<uint16_t>(position[1]) << 8);
    if (raw > 4095) return false;
    out.position = raw;
    out.torque = p[5];
    return true;
  }
  return false;
}

}  // namespace hx
