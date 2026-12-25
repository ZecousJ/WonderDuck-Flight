#pragma once
#include <stddef.h>
#include <stdint.h>

namespace wd {

// MicoAir MTF-02P dual-protocol binary parser (UART 115200 8N1):
//   1. Native Micolink (0xEF header, msg_id 0x51, 20-byte range+flow payload)
//   2. Factory AUTO / INAV MSP v2 ("$X<" header, 0x1F01 Rangefinder + 0x1F02 Optic Flow, CRC8-DVB-S2)
// Select Micolink for this controller. The MSP parser accepts modules already streaming INAV data.
struct MicolinkSample {
  uint32_t time_ms = 0;
  uint32_t distance_mm = 0;
  uint8_t strength = 0;
  uint8_t precision = 0;
  uint8_t tof_status = 0;
  int16_t flow_vel_x = 0;  // cm/s @ 1 m (= 100 * rad/s)
  int16_t flow_vel_y = 0;  // cm/s @ 1 m (= 100 * rad/s)
  uint8_t flow_quality = 0;
  uint8_t flow_status = 0;
  uint32_t rx_host_ms = 0;
  uint32_t tof_rx_ms = 0;
  uint32_t flow_rx_ms = 0;
  bool has_sample = false;
  bool has_tof = false;
  bool has_flow = false;

  bool tofValid(uint32_t now_ms, uint32_t stale_ms = 120) const {
    const uint32_t ts = has_tof ? tof_rx_ms : rx_host_ms;
    return (has_tof || has_sample) && (now_ms - ts) <= stale_ms &&
           tof_status == 1 && distance_mm >= 20 && distance_mm <= 6000;
  }

  bool flowValid(uint32_t now_ms, uint32_t stale_ms = 120,
                 uint8_t min_quality = 30) const {
    const uint32_t ts = has_flow ? flow_rx_ms : rx_host_ms;
    return (has_flow || has_sample) && (now_ms - ts) <= stale_ms &&
           flow_status == 1 && flow_quality >= min_quality;
  }
};

class MicolinkParser {
 public:
  static constexpr uint8_t kHead = 0xEF;
  static constexpr uint8_t kMsgRangeSensor = 0x51;
  static constexpr uint8_t kMaxPayload = 64;
  static constexpr uint8_t kRangePayloadLen = 20;

  static constexpr uint16_t kMsp2Rangefinder = 0x1F01;
  static constexpr uint16_t kMsp2OpticFlow = 0x1F02;
  // Standard INAV PMW3901 / MTF-02P opflow_scale = 10.5 counts/deg ->
  // cm/s @ 1 m = (motion / (dt_s * 10.5)) * (pi / 180) * 100 = motion * 0.16622 / dt_s
  static constexpr float kMspFlowScaleCmsPerCountSec = 0.166222f;

  bool feed(uint8_t byte, uint32_t now_ms, MicolinkSample &out) {
    const bool got_mico = feedMicolink(byte, now_ms, out);
    const bool got_msp = feedMsp2(byte, now_ms, out);
    return got_mico || got_msp;
  }

  void reset() {
    state_ = Head;
    msp_state_ = MspIdle;
    msp_prev_flow_ms_ = 0;
    msp_has_prev_flow_ = false;
  }

 private:
  enum State : uint8_t { Head, DevId, SysId, MsgId, Seq, Len, Payload, Checksum };
  State state_ = Head;
  uint8_t msg_id_ = 0;
  uint8_t len_ = 0;
  uint8_t idx_ = 0;
  uint8_t sum_ = 0;
  uint8_t payload_[kMaxPayload] = {0};

  enum MspState : uint8_t {
    MspIdle, MspX, MspDir, MspFlags, MspFuncL, MspFuncH, MspLenL, MspLenH, MspPayload, MspCrc
  };
  MspState msp_state_ = MspIdle;
  uint16_t msp_func_ = 0;
  uint16_t msp_len_ = 0;
  uint16_t msp_idx_ = 0;
  uint8_t msp_crc_ = 0;
  uint8_t msp_payload_[kMaxPayload] = {0};
  uint32_t msp_prev_flow_ms_ = 0;
  bool msp_has_prev_flow_ = false;

  static uint8_t crc8DvbS2(uint8_t crc, uint8_t b) {
    crc ^= b;
    for (unsigned i = 0; i < 8u; ++i) {
      crc = (crc & 0x80u) ? static_cast<uint8_t>((crc << 1) ^ 0xD5u)
                          : static_cast<uint8_t>(crc << 1);
    }
    return crc;
  }

  bool feedMicolink(uint8_t byte, uint32_t now_ms, MicolinkSample &out) {
    switch (state_) {
      case Head:
        if (byte == kHead) {
          sum_ = byte;
          state_ = DevId;
        }
        break;
      case DevId:
        sum_ = static_cast<uint8_t>(sum_ + byte);
        state_ = SysId;
        break;
      case SysId:
        sum_ = static_cast<uint8_t>(sum_ + byte);
        state_ = MsgId;
        break;
      case MsgId:
        msg_id_ = byte;
        sum_ = static_cast<uint8_t>(sum_ + byte);
        state_ = Seq;
        break;
      case Seq:
        sum_ = static_cast<uint8_t>(sum_ + byte);
        state_ = Len;
        break;
      case Len:
        len_ = byte;
        sum_ = static_cast<uint8_t>(sum_ + byte);
        idx_ = 0;
        if (len_ > kMaxPayload) {
          state_ = Head;
        } else if (len_ == 0) {
          state_ = Checksum;
        } else {
          state_ = Payload;
        }
        break;
      case Payload:
        payload_[idx_++] = byte;
        sum_ = static_cast<uint8_t>(sum_ + byte);
        if (idx_ >= len_) {
          state_ = Checksum;
        }
        break;
      case Checksum:
        state_ = Head;
        if (byte == sum_ && msg_id_ == kMsgRangeSensor &&
            len_ >= kRangePayloadLen) {
          out.time_ms = u32(payload_ + 0);
          out.distance_mm = u32(payload_ + 4);
          out.strength = payload_[8];
          out.precision = payload_[9];
          out.tof_status = payload_[10];
          out.flow_vel_x = i16(payload_ + 12);
          out.flow_vel_y = i16(payload_ + 14);
          out.flow_quality = payload_[16];
          out.flow_status = payload_[17];
          out.rx_host_ms = now_ms;
          out.tof_rx_ms = now_ms;
          out.flow_rx_ms = now_ms;
          out.has_sample = true;
          out.has_tof = true;
          out.has_flow = true;
          return true;
        }
        break;
    }
    return false;
  }

  bool feedMsp2(uint8_t byte, uint32_t now_ms, MicolinkSample &out) {
    switch (msp_state_) {
      case MspIdle:
        if (byte == '$') msp_state_ = MspX;
        break;
      case MspX:
        msp_state_ = (byte == 'X') ? MspDir : (byte == '$' ? MspX : MspIdle);
        break;
      case MspDir:
        if (byte == '<' || byte == '>') {
          msp_crc_ = 0;
          msp_state_ = MspFlags;
        } else {
          msp_state_ = (byte == '$') ? MspX : MspIdle;
        }
        break;
      case MspFlags:
        msp_crc_ = crc8DvbS2(msp_crc_, byte);
        msp_state_ = MspFuncL;
        break;
      case MspFuncL:
        msp_func_ = byte;
        msp_crc_ = crc8DvbS2(msp_crc_, byte);
        msp_state_ = MspFuncH;
        break;
      case MspFuncH:
        msp_func_ |= static_cast<uint16_t>(byte) << 8;
        msp_crc_ = crc8DvbS2(msp_crc_, byte);
        msp_state_ = MspLenL;
        break;
      case MspLenL:
        msp_len_ = byte;
        msp_crc_ = crc8DvbS2(msp_crc_, byte);
        msp_state_ = MspLenH;
        break;
      case MspLenH:
        msp_len_ |= static_cast<uint16_t>(byte) << 8;
        msp_crc_ = crc8DvbS2(msp_crc_, byte);
        msp_idx_ = 0;
        if (msp_len_ > kMaxPayload) {
          msp_state_ = MspIdle;
        } else if (msp_len_ == 0) {
          msp_state_ = MspCrc;
        } else {
          msp_state_ = MspPayload;
        }
        break;
      case MspPayload:
        msp_payload_[msp_idx_++] = byte;
        msp_crc_ = crc8DvbS2(msp_crc_, byte);
        if (msp_idx_ >= msp_len_) {
          msp_state_ = MspCrc;
        }
        break;
      case MspCrc:
        msp_state_ = MspIdle;
        if (byte != msp_crc_) break;
        if (msp_func_ == kMsp2Rangefinder && msp_len_ >= 5u) {
          const uint8_t q = msp_payload_[0];
          const int32_t d_mm = i32(msp_payload_ + 1);
          const bool ok = (q > 0u) && (d_mm >= 20) && (d_mm <= 6000);
          out.distance_mm = ok ? static_cast<uint32_t>(d_mm) : 0u;
          out.strength = q;
          out.tof_status = ok ? 1u : 0u;
          out.time_ms = now_ms;
          out.rx_host_ms = now_ms;
          out.tof_rx_ms = now_ms;
          out.has_sample = true;
          out.has_tof = true;
          return true;
        }
        if (msp_func_ == kMsp2OpticFlow && msp_len_ >= 9u) {
          const uint8_t q = msp_payload_[0];
          const int32_t mx = i32(msp_payload_ + 1);
          const int32_t my = i32(msp_payload_ + 5);
          float dt_s = 0.0208f;  // ~48 Hz nominal MTF-02P MSP output rate
          if (msp_has_prev_flow_) {
            const uint32_t dt_ms = now_ms - msp_prev_flow_ms_;
            if (dt_ms >= 5u && dt_ms <= 200u) {
              dt_s = static_cast<float>(dt_ms) * 1e-3f;
            }
          }
          msp_prev_flow_ms_ = now_ms;
          msp_has_prev_flow_ = true;
          // MicoAir MSP axis is rotated 180 deg vs Micolink/ArduPilot (see official MTF-02P diagram).
          const float scale = kMspFlowScaleCmsPerCountSec / dt_s;
          const float vx = -static_cast<float>(mx) * scale;
          const float vy = -static_cast<float>(my) * scale;
          out.flow_vel_x = clampI16(vx);
          out.flow_vel_y = clampI16(vy);
          out.flow_quality = q;
          out.flow_status = (q > 0u) ? 1u : 0u;
          out.time_ms = now_ms;
          out.rx_host_ms = now_ms;
          out.flow_rx_ms = now_ms;
          out.has_sample = true;
          out.has_flow = true;
          return true;
        }
        break;
    }
    return false;
  }

  static uint32_t u32(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
  }
  static int32_t i32(const uint8_t *p) {
    return static_cast<int32_t>(u32(p));
  }
  static int16_t i16(const uint8_t *p) {
    return static_cast<int16_t>(static_cast<uint16_t>(p[0]) |
                                (static_cast<uint16_t>(p[1]) << 8));
  }
  static int16_t clampI16(float v) {
    if (v > 32767.0f) return 32767;
    if (v < -32768.0f) return -32768;
    return static_cast<int16_t>(v + (v >= 0.0f ? 0.5f : -0.5f));
  }
};

}  // namespace wd
