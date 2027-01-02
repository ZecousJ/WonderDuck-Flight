#pragma once
#include <stddef.h>
#include <stdint.h>

namespace wd {

constexpr uint8_t kI2cAddr = 0x32;
constexpr uint8_t kCmdMagicV2 = 0x31;
constexpr uint8_t kCmdMagicV3 = 0x33;
constexpr uint8_t kTlmMagic = 0xD3;
constexpr uint8_t kTlmMagicV4 = 0xD4;
constexpr uint8_t kProtoVersion = 3;
constexpr uint8_t kProtoVersionV4 = 4;

constexpr size_t kCmdLenV2 = 8;
constexpr size_t kCmdLenV3 = 12;
constexpr size_t kTlmLenV3 = 32;
constexpr size_t kTlmLenV4 = 36;  // v3 fields + int16 baro_alt_mm + ext_flags(baro_ok) + reserved + crc8

// Framed USB-C CDC transport (primary RK3566 <-> MicoAir405v2 C-to-C link):
//   Host -> F405 command : [0xAA, 0x55] + 12-byte v3 command (magic 0x33, CRC8)
//   Host -> F405 poll v3 : [0xAA, 0x55, 0xD3, 0x5A] -> [0xAA, 0x55] + 32-byte v3 telemetry
//   Host -> F405 poll v4 : [0xAA, 0x55, 0xD4, 0x5A] -> [0xAA, 0x55] + 36-byte v4 telemetry (incl. SPL06 baro)
//   Coexists cleanly with printable ASCII bench/emergency lines (KILL, BOOTDFU, HX*, FLOW*).
constexpr uint8_t kUsbSync0 = 0xAA;
constexpr uint8_t kUsbSync1 = 0x55;
constexpr uint8_t kUsbPollMagic = kTlmMagic;
constexpr uint8_t kUsbPollMagicV4 = kTlmMagicV4;
constexpr uint8_t kUsbPollTag = 0x5A;
constexpr size_t kUsbCmdFrameLen = 2 + kCmdLenV3;
constexpr size_t kUsbTlmFrameLen = 2 + kTlmLenV3;
constexpr size_t kUsbTlmFrameLenV4 = 2 + kTlmLenV4;
constexpr size_t kUsbPollFrameLen = 4;
constexpr uint32_t kUsbBinaryQuietDiagMs = 2500;
constexpr uint32_t kUsbFrameTimeoutMs = 30;

constexpr uint32_t kArmingMs = 2000;
constexpr uint32_t kIdleTimeoutMs = 250;     // Idle/Arming timeout -> Locked
constexpr uint32_t kFailsafeTimeoutMs = 150; // Active Flight host dropout -> local F405 Failsafe descent
constexpr uint32_t kFailsafeMaxMs = 5000;    // Hard maximum Failsafe duration before forced motor cut
constexpr uint8_t kSeqWindow = 16;           // Sliding forward window for packet sequence numbers

constexpr uint16_t kVbatConnectedMv = 6000;
constexpr uint16_t kVbatLowMv = 20200;   // RK3566 LOW_VBAT_V (3.37 V/cell under load, 6S 21700)
constexpr uint16_t kVbatCritMv = 19500;  // RK3566 CRIT_VBAT_V (3.25 V/cell under load, 6S 21700)

constexpr int16_t kServoAngleUnknown = -32768;

inline uint8_t crc8(const uint8_t *p, size_t n) {
  uint8_t c = 0;
  while (n--) {
    c ^= *p++;
    for (unsigned bit = 0; bit < 8; ++bit) {
      c = (c & 0x80u) ? static_cast<uint8_t>((c << 1) ^ 0x07u)
                      : static_cast<uint8_t>(c << 1);
    }
  }
  return c;
}

inline uint16_t read_u16_le(const uint8_t *p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline int16_t read_i16_le(const uint8_t *p) {
  return static_cast<int16_t>(read_u16_le(p));
}

inline void write_u16_le(uint8_t *p, uint16_t v) {
  p[0] = static_cast<uint8_t>(v & 0xFFu);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

inline void write_i16_le(uint8_t *p, int16_t v) {
  write_u16_le(p, static_cast<uint16_t>(v));
}

enum Phase : uint8_t {
  Locked = 0,
  Idle = 1,
  Arming = 2,
  Active = 3,
  Failsafe = 4,  // Local F405 attitude-stabilized gentle descent on host dropout
};

enum Fault : uint8_t {
  OK = 0,
  Physical = 1,
  Timeout = 2,
  Packet = 3,
  Sequence = 4,
  Range = 5,
  Sensor = 6,
};

enum Mode : uint8_t {
  BenchSafe = 0,
  BenchCalib = 1,
  Flight = 2,
};

struct Limits {
  uint16_t max_throttle_pm;  // 0..1000 permille -> 1000..2000 us
  int16_t max_tilt_ddeg;     // 0.1 deg units, e.g. 900 = 90.0 deg
};

constexpr Limits kSafeLimits{0, 750};      // Zero throttle, +/-75.0 deg hard mechanical clearance limit
constexpr Limits kCalibLimits{1000, 750};  // 100.0% throttle, +/-75.0 deg
constexpr Limits kFlightLimits{950, 750};  // 95.0% hard flight throttle ceiling, +/-75.0 deg
constexpr Limits kBenchOnlyBlocked{0, 0};  // Used by bench-only firmware build to forbid Flight mode

inline uint16_t decodeThrottleCapPm(uint8_t flags, uint16_t mode_max_pm) {
  const uint8_t code = static_cast<uint8_t>((flags >> 4) & 0x0Fu);
  if (code == 0u) return mode_max_pm;
  const uint16_t req = static_cast<uint16_t>(200u + static_cast<uint16_t>(code) * 50u);
  return req < mode_max_pm ? req : mode_max_pm;
}

// One averaged ADC reading every 20 ms, shared with the flight-stack replay.
struct VoltageFilter {
  float mv = -1.0f;
  uint16_t sample(float input_mv) {
    mv = mv < 0.0f ? input_mv : 0.85f * mv + 0.15f * input_mv;
    return static_cast<uint16_t>(mv > 65535.0f ? 65535.0f : mv + 0.5f);
  }
};

struct TelemetrySnapshot {
  bool imu_ok = false;
  bool tof_valid = false;
  bool flow_valid = false;
  bool servo_l_ok = false;
  bool servo_r_ok = false;
  bool interlock_closed = false;

  uint16_t vbat_mv = 0;
  uint16_t tof_mm = 0;
  uint32_t tof_seq = 0;  // Incremented ONLY on brand-new parsed ToF frames (prevents stale-sample false touchdown)
  int16_t flow_vx = 0;
  int16_t flow_vy = 0;
  uint8_t flow_quality = 0;

  int16_t gx_ddeg_s = 0;
  int16_t gy_ddeg_s = 0;
  int16_t gz_ddeg_s = 0;
  int16_t ax_mg = 0;
  int16_t ay_mg = 0;
  int16_t az_mg = 0;

  int16_t servo_l_ddeg = kServoAngleUnknown;
  int16_t servo_r_ddeg = kServoAngleUnknown;

  bool baro_ok = false;
  int16_t baro_alt_mm = 0;  // SPL06-001 relative altitude from boot reference, mm (-32000..+32000)
};

struct Controller {
  Phase phase = Locked;
  Fault fault = OK;
  Mode mode = BenchSafe;
  bool idle_servo_torque = false;

  uint32_t last_rx_ms = 0;
  uint32_t arming_since_ms = 0;
  uint32_t failsafe_since_ms = 0;
  uint8_t seq = 0;

  uint16_t thr_l_pm = 0;  // 0..950 (Flight) / 0..1000 (BenchCalib) permille
  uint16_t thr_r_pm = 0;
  int16_t tilt_l_ddeg = 0;  // -900..+900 decideg
  int16_t tilt_r_ddeg = 0;
  uint16_t host_throttle_cap_pm = kFlightLimits.max_throttle_pm;
  bool allow_flight_modes = true;  // Set false in bench-only no-RC firmware build

  // Diagnostic counters (non-fatal transient errors are tracked instead of killing motors mid-air!)
  uint32_t dropped_pkt_count = 0;
  uint32_t dup_seq_count = 0;

  void lock(Fault why) {
    phase = Locked;
    fault = why;
    mode = BenchSafe;
    idle_servo_torque = false;
    thr_l_pm = thr_r_pm = 0;
    tilt_l_ddeg = tilt_r_ddeg = 0;
    host_throttle_cap_pm = kSafeLimits.max_throttle_pm;
  }

  void enterFailsafe(uint32_t now_ms, Fault why) {
    if (phase != Failsafe) {
      phase = Failsafe;
      fault = why;
      failsafe_since_ms = now_ms;
    }
  }

  Limits activeLimits() const {
    if (!allow_flight_modes && mode != BenchSafe) return kBenchOnlyBlocked;
    if (mode == Flight) return kFlightLimits;
    if (mode == BenchCalib) return kCalibLimits;
    return kSafeLimits;
  }

  uint16_t effectiveThrottleCapPm() const {
    const uint16_t mode_max = activeLimits().max_throttle_pm;
    return host_throttle_cap_pm < mode_max ? host_throttle_cap_pm : mode_max;
  }

  void tick(uint32_t now_ms, bool interlock_closed, bool imu_ok, bool failsafe_landed = false) {
    if (!interlock_closed) {
      lock(Physical);
      return;
    }
    if (!imu_ok) {
      lock(Sensor);
      return;
    }
    if (phase == Locked) return;

    if (phase == Failsafe) {
      if (failsafe_landed || (now_ms - failsafe_since_ms) >= kFailsafeMaxMs) {
        lock(Timeout);
      }
      return;
    }

    const uint32_t elapsed = now_ms - last_rx_ms;
    if (phase == Active && mode == Flight) {
      // Flight-safe: do NOT instantly kill motors on host hiccup! Enter F405 local Failsafe descent.
      if (elapsed >= kFailsafeTimeoutMs) {
        if (thr_l_pm == 0 && thr_r_pm == 0) {
          lock(Timeout);
        } else {
          enterFailsafe(now_ms, Timeout);
        }
      }
    } else if (elapsed >= kIdleTimeoutMs) {
      lock(Timeout);
    }
  }

  // Accepts v3 12-byte frames (magic 0x33) or legacy v2 8-byte frames (magic 0x31).
  // Fault-tolerant design:
  //   - Corrupt/CRC frames are dropped silently (holding last valid command) until Failsafe timeout.
  //   - Sequence numbers accept forward sliding window [1..kSeqWindow] and tolerate duplicate retries.
  //   - Host recovery during Failsafe immediately returns to Active without a 2 s zero-throttle re-arm!
  void receive(const uint8_t *b, size_t n, uint32_t now_ms,
               bool interlock_closed, bool imu_ok) {
    tick(now_ms, interlock_closed, imu_ok);
    if (!interlock_closed || !imu_ok) return;

    bool enable = false;
    uint8_t req_mode_raw = 0;
    bool req_idle_torque = false;
    uint8_t pkt_seq = 0;
    uint16_t tl_pm = 0, tr_pm = 0;
    int16_t al_ddeg = 0, ar_ddeg = 0;
    uint8_t flags_v3 = 0;

    if (n == kCmdLenV3 && b[0] == kCmdMagicV3) {
      if (crc8(b, kCmdLenV3 - 1) != b[kCmdLenV3 - 1]) {
        ++dropped_pkt_count;
        return;  // Drop corrupt frame, hold previous valid command!
      }
      flags_v3 = b[2];
      pkt_seq = b[1];
      enable = (flags_v3 & 0x01u) != 0;
      req_mode_raw = static_cast<uint8_t>((flags_v3 >> 1) & 0x03u);
      req_idle_torque = (flags_v3 & 0x08u) != 0;
      if (req_mode_raw > static_cast<uint8_t>(Flight)) {
        ++dropped_pkt_count;
        return;
      }
      tl_pm = read_u16_le(b + 3);
      tr_pm = read_u16_le(b + 5);
      al_ddeg = read_i16_le(b + 7);
      ar_ddeg = read_i16_le(b + 9);
    } else if (n == kCmdLenV2 && b[0] == kCmdMagicV2) {
      if (crc8(b, kCmdLenV2 - 1) != b[kCmdLenV2 - 1] || (b[2] & ~0x03u) != 0) {
        ++dropped_pkt_count;
        return;
      }
      pkt_seq = b[1];
      enable = (b[2] & 0x01u) != 0;
      req_mode_raw = (b[2] & 0x02u) ? static_cast<uint8_t>(BenchCalib)
                                    : static_cast<uint8_t>(BenchSafe);
      tl_pm = static_cast<uint16_t>(b[3]) * 10u;
      tr_pm = static_cast<uint16_t>(b[4]) * 10u;
      al_ddeg = static_cast<int16_t>(static_cast<int8_t>(b[5])) * 10;
      ar_ddeg = static_cast<int16_t>(static_cast<int8_t>(b[6])) * 10;
    } else {
      ++dropped_pkt_count;
      return;
    }

    const Mode req_mode = static_cast<Mode>(req_mode_raw);
    if (!allow_flight_modes && req_mode != BenchSafe) {
      lock(Range);
      return;
    }
    if (req_mode == BenchSafe && (tl_pm || tr_pm)) {
      lock(Range);
      return;
    }
    const bool neutral = (tl_pm == 0 && tr_pm == 0 && al_ddeg == 0 && ar_ddeg == 0);

    // Safe explicit disarm / mode-select transition: requires enable=0 and neutral outputs.
    if (!enable && neutral) {
      lock(OK);
      phase = Idle;
      mode = req_mode;
      idle_servo_torque = req_idle_torque;
      host_throttle_cap_pm = decodeThrottleCapPm(flags_v3, activeLimits().max_throttle_pm);
      seq = pkt_seq;
      last_rx_ms = now_ms;
      return;
    }

    if (phase == Locked) return;

    // Sliding-window sequence check: accept duplicate retry (delta == 0) or forward jump [1..kSeqWindow].
    const uint8_t seq_delta = static_cast<uint8_t>(pkt_seq - seq);
    if (seq_delta == 0) {
      ++dup_seq_count;
      return;
    }
    if (seq_delta > kSeqWindow) {
      ++dropped_pkt_count;
      return;  // Out-of-window stale/corrupt sequence: drop without killing motors!
    }

    if (!enable || req_mode != mode) {
      ++dropped_pkt_count;
      return;
    }

    const Limits lim = activeLimits();
    const uint16_t cap_pm = decodeThrottleCapPm(flags_v3, lim.max_throttle_pm);
    if (tl_pm > cap_pm || tr_pm > cap_pm ||
        al_ddeg < -lim.max_tilt_ddeg || al_ddeg > lim.max_tilt_ddeg ||
        ar_ddeg < -lim.max_tilt_ddeg || ar_ddeg > lim.max_tilt_ddeg) {
      if (phase == Active || phase == Failsafe) {
        // Clamp safely in-flight rather than instantly cutting thrust on a marginal overshoot
        if (tl_pm > cap_pm) tl_pm = cap_pm;
        if (tr_pm > cap_pm) tr_pm = cap_pm;
        if (al_ddeg < -lim.max_tilt_ddeg) al_ddeg = -lim.max_tilt_ddeg;
        if (al_ddeg > lim.max_tilt_ddeg) al_ddeg = lim.max_tilt_ddeg;
        if (ar_ddeg < -lim.max_tilt_ddeg) ar_ddeg = -lim.max_tilt_ddeg;
        if (ar_ddeg > lim.max_tilt_ddeg) ar_ddeg = lim.max_tilt_ddeg;
      } else {
        lock(Range);
        return;
      }
    }

    if ((phase == Idle || phase == Arming) && !neutral) {
      lock(Range);
      return;
    }

    last_rx_ms = now_ms;
    seq = pkt_seq;
    host_throttle_cap_pm = cap_pm;
    if (phase == Idle) {
      phase = Arming;
      arming_since_ms = now_ms;
    } else if (phase == Arming && (now_ms - arming_since_ms) >= kArmingMs) {
      phase = Active;
    } else if (phase == Failsafe) {
      // Seamless mid-air recovery when host link returns!
      phase = Active;
      fault = OK;
    }

    thr_l_pm = tl_pm;
    thr_r_pm = tr_pm;
    tilt_l_ddeg = al_ddeg;
    tilt_r_ddeg = ar_ddeg;
  }

  bool escEnabled() const { return phase == Arming || phase == Active || phase == Failsafe; }
  bool servoEnabled() const {
    return escEnabled() || (phase == Idle && idle_servo_torque);
  }

  void packTelemetry(uint8_t out[kTlmLenV3], const TelemetrySnapshot &s) const {
    out[0] = kTlmMagic;
    out[1] = kProtoVersion;
    out[2] = seq;
    out[3] = static_cast<uint8_t>((allow_flight_modes ? 0u : 0x80u) |
                                  (static_cast<uint8_t>(mode) << 4) |
                                  (static_cast<uint8_t>(phase) & 0x0Fu));
    const bool vbat_connected = s.vbat_mv >= kVbatConnectedMv;
    const bool vbat_low = vbat_connected && s.vbat_mv < kVbatLowMv;
    const bool vbat_crit = vbat_connected && s.vbat_mv < kVbatCritMv;
    out[4] = static_cast<uint8_t>(
        (s.imu_ok ? 0x01u : 0u) |
        (s.tof_valid ? 0x02u : 0u) |
        (s.flow_valid ? 0x04u : 0u) |
        (s.servo_l_ok ? 0x08u : 0u) |
        (s.servo_r_ok ? 0x10u : 0u) |
        (s.interlock_closed ? 0x20u : 0u) |
        (vbat_low ? 0x40u : 0u) |
        (vbat_crit ? 0x80u : 0u));
    out[5] = static_cast<uint8_t>(fault);
    write_u16_le(out + 6, s.vbat_mv);
    write_u16_le(out + 8, s.tof_mm);
    write_i16_le(out + 10, s.flow_vx);
    write_i16_le(out + 12, s.flow_vy);
    out[14] = s.flow_quality;
    write_i16_le(out + 15, s.gx_ddeg_s);
    write_i16_le(out + 17, s.gy_ddeg_s);
    write_i16_le(out + 19, s.gz_ddeg_s);
    write_i16_le(out + 21, s.ax_mg);
    write_i16_le(out + 23, s.ay_mg);
    write_i16_le(out + 25, s.az_mg);
    write_i16_le(out + 27, s.servo_l_ddeg);
    write_i16_le(out + 29, s.servo_r_ddeg);
    out[31] = crc8(out, kTlmLenV3 - 1);
  }

  void packUsbTelemetry(uint8_t out[kUsbTlmFrameLen], const TelemetrySnapshot &s) const {
    out[0] = kUsbSync0;
    out[1] = kUsbSync1;
    packTelemetry(out + 2, s);
  }

  void packTelemetryV4(uint8_t out[kTlmLenV4], const TelemetrySnapshot &s) const {
    uint8_t v3[kTlmLenV3];
    packTelemetry(v3, s);
    for (size_t i = 0; i < kTlmLenV3 - 1; ++i) out[i] = v3[i];
    out[0] = kTlmMagicV4;
    out[1] = kProtoVersionV4;
    write_i16_le(out + 31, s.baro_alt_mm);
    out[33] = static_cast<uint8_t>(s.baro_ok ? 0x01u : 0u);
    out[34] = 0u;
    out[35] = crc8(out, kTlmLenV4 - 1);
  }

  void packUsbTelemetryV4(uint8_t out[kUsbTlmFrameLenV4], const TelemetrySnapshot &s) const {
    out[0] = kUsbSync0;
    out[1] = kUsbSync1;
    packTelemetryV4(out + 2, s);
  }
};

enum class UsbEvent : uint8_t {
  None = 0,
  CommandFrame = 1,
  TelemetryPoll = 2,
  AsciiLine = 3,
  TelemetryPollV4 = 4,
};

struct UsbStreamParser {
  enum State : uint8_t {
    Idle = 0,
    GotSync0 = 1,
    GotSync1 = 2,
    BinPoll = 3,
    BinPayload = 4,
    BinPollV4 = 5,
  };

  State state = Idle;
  uint32_t sync_ms = 0;
  uint8_t cmd_buf[kCmdLenV3] = {0};
  uint8_t cmd_len = 0;
  uint8_t bin_expected = 0;
  char ascii_buf[64] = {0};
  size_t ascii_len = 0;

  void resetBinary() {
    state = Idle;
    cmd_len = 0;
    bin_expected = 0;
  }

  UsbEvent feedAsciiByte(uint8_t b) {
    if (b == '\r' || b == '\n') {
      ascii_buf[ascii_len] = '\0';
      const bool non_empty = ascii_len > 0;
      ascii_len = 0;
      return non_empty ? UsbEvent::AsciiLine : UsbEvent::None;
    }
    if (b >= 0x20u && b <= 0x7Eu) {
      if (ascii_len + 1u < sizeof(ascii_buf)) {
        ascii_buf[ascii_len++] = static_cast<char>(b);
      }
    }
    return UsbEvent::None;
  }

  UsbEvent feed(uint8_t b, uint32_t now_ms) {
    if (state != Idle && (now_ms - sync_ms) > kUsbFrameTimeoutMs) {
      resetBinary();
    }
    switch (state) {
      case Idle:
        if (b == kUsbSync0) {
          state = GotSync0;
          sync_ms = now_ms;
          return UsbEvent::None;
        }
        return feedAsciiByte(b);

      case GotSync0:
        if (b == kUsbSync1) {
          state = GotSync1;
          sync_ms = now_ms;
          return UsbEvent::None;
        }
        if (b == kUsbSync0) {
          sync_ms = now_ms;
          return UsbEvent::None;
        }
        resetBinary();
        return feedAsciiByte(b);

      case GotSync1:
        if (b == kCmdMagicV3) {
          cmd_buf[0] = b;
          cmd_len = 1;
          bin_expected = static_cast<uint8_t>(kCmdLenV3);
          state = BinPayload;
          sync_ms = now_ms;
          return UsbEvent::None;
        }
        if (b == kCmdMagicV2) {
          cmd_buf[0] = b;
          cmd_len = 1;
          bin_expected = static_cast<uint8_t>(kCmdLenV2);
          state = BinPayload;
          sync_ms = now_ms;
          return UsbEvent::None;
        }
        if (b == kUsbPollMagic) {
          state = BinPoll;
          sync_ms = now_ms;
          return UsbEvent::None;
        }
        if (b == kUsbPollMagicV4) {
          state = BinPollV4;
          sync_ms = now_ms;
          return UsbEvent::None;
        }
        if (b == kUsbSync0) {
          state = GotSync0;
          sync_ms = now_ms;
          return UsbEvent::None;
        }
        resetBinary();
        return feedAsciiByte(b);

      case BinPoll:
        if (b == kUsbPollTag) {
          resetBinary();
          return UsbEvent::TelemetryPoll;
        }
        if (b == kUsbSync0) {
          state = GotSync0;
          sync_ms = now_ms;
          return UsbEvent::None;
        }
        resetBinary();
        return feedAsciiByte(b);

      case BinPollV4:
        if (b == kUsbPollTag) {
          resetBinary();
          return UsbEvent::TelemetryPollV4;
        }
        if (b == kUsbSync0) {
          state = GotSync0;
          sync_ms = now_ms;
          return UsbEvent::None;
        }
        resetBinary();
        return feedAsciiByte(b);

      case BinPayload:
        cmd_buf[cmd_len++] = b;
        sync_ms = now_ms;
        if (cmd_len >= bin_expected) {
          state = Idle;
          return UsbEvent::CommandFrame;
        }
        return UsbEvent::None;
    }
    return UsbEvent::None;
  }
};

}  // namespace wd
