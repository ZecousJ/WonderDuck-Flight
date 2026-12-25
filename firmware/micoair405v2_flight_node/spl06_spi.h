#pragma once
#include <math.h>
#include <stddef.h>
#include <stdint.h>

namespace wd {
namespace spl06 {

// Goertek SPL06-001 / Infineon DPS310 SPI register map (verified against MicoAir405v2 hwdef: SPI2, CS=PA4)
constexpr uint8_t kRegPsrB2     = 0x00;  // 6-byte burst: PSR[23:0], TMP[23:0]
constexpr uint8_t kRegPrsCfg    = 0x06;
constexpr uint8_t kRegTmpCfg    = 0x07;
constexpr uint8_t kRegMeasCfg   = 0x08;
constexpr uint8_t kRegCfgReg    = 0x09;
constexpr uint8_t kRegReset     = 0x0C;
constexpr uint8_t kRegProdId    = 0x0D;
constexpr uint8_t kRegCoefStart = 0x10;  // 18 bytes: 0x10..0x21
constexpr uint8_t kRegCoefSrce  = 0x28;  // bit 7 = TMP_COEF_SRCE (1=ext MEMS, 0=int ASIC)

constexpr uint8_t kProdIdExpected = 0x10;
constexpr uint8_t kPrsCfg32Hz8x   = 0x53;  // 32 Hz rate (101 << 4) | 8x oversampling (0011) -> kP = 7864320
constexpr uint8_t kTmpCfg8Hz1x    = 0x30;  // 8 Hz rate  (011 << 4) | 1x oversampling (0000) -> kT = 524288
constexpr uint8_t kMeasContBoth   = 0x07;  // Continuous pressure + temperature background mode
constexpr uint8_t kCfgNoShift     = 0x00;  // 4-wire SPI, no bit-shift required for <= 8x oversampling
constexpr uint8_t kSoftResetVal   = 0x09;

constexpr float kScaleP8x = 7864320.0f;
constexpr float kScaleT1x = 524288.0f;

constexpr float kMinValidPa = 30000.0f;   // 300 hPa (~9 km altitude)
constexpr float kMaxValidPa = 120000.0f;  // 1200 hPa

inline int32_t signExtend(uint32_t raw, unsigned bits) {
  const uint32_t sign_bit = 1u << (bits - 1u);
  return static_cast<int32_t>((raw ^ sign_bit) - sign_bit);
}

struct Calib {
  int32_t c0 = 0;
  int32_t c1 = 0;
  int32_t c00 = 0;
  int32_t c10 = 0;
  int16_t c01 = 0;
  int16_t c11 = 0;
  int16_t c20 = 0;
  int16_t c21 = 0;
  int16_t c30 = 0;
  bool valid = false;

  void parseFromBytes(const uint8_t b[18]) {
    c0  = signExtend((static_cast<uint32_t>(b[0]) << 4) | (b[1] >> 4), 12);
    c1  = signExtend((static_cast<uint32_t>(b[1] & 0x0Fu) << 8) | b[2], 12);
    c00 = signExtend((static_cast<uint32_t>(b[3]) << 12) | (static_cast<uint32_t>(b[4]) << 4) | (b[5] >> 4), 20);
    c10 = signExtend((static_cast<uint32_t>(b[5] & 0x0Fu) << 16) | (static_cast<uint32_t>(b[6]) << 8) | b[7], 20);
    c01 = static_cast<int16_t>((static_cast<uint16_t>(b[8]) << 8) | b[9]);
    c11 = static_cast<int16_t>((static_cast<uint16_t>(b[10]) << 8) | b[11]);
    c20 = static_cast<int16_t>((static_cast<uint16_t>(b[12]) << 8) | b[13]);
    c21 = static_cast<int16_t>((static_cast<uint16_t>(b[14]) << 8) | b[15]);
    c30 = static_cast<int16_t>((static_cast<uint16_t>(b[16]) << 8) | b[17]);
    valid = (c00 != 0 || c10 != 0);
  }

  void compensate(const uint8_t raw6[6], float &press_pa, float &temp_c) const {
    const int32_t raw_p = signExtend(
        (static_cast<uint32_t>(raw6[0]) << 16) | (static_cast<uint32_t>(raw6[1]) << 8) | raw6[2], 24);
    const int32_t raw_t = signExtend(
        (static_cast<uint32_t>(raw6[3]) << 16) | (static_cast<uint32_t>(raw6[4]) << 8) | raw6[5], 24);
    const float t_sc = static_cast<float>(raw_t) / kScaleT1x;
    const float p_sc = static_cast<float>(raw_p) / kScaleP8x;
    temp_c = static_cast<float>(c0) * 0.5f + static_cast<float>(c1) * t_sc;
    press_pa = static_cast<float>(c00)
               + p_sc * (static_cast<float>(c10) + p_sc * (static_cast<float>(c20) + p_sc * static_cast<float>(c30)))
               + t_sc * static_cast<float>(c01)
               + t_sc * p_sc * (static_cast<float>(c11) + p_sc * static_cast<float>(c21));
  }
};

struct AltitudeFilter {
  float ref_pa = 0.0f;
  float ref_sum = 0.0f;
  uint8_t ref_count = 0;
  float press_pa = 0.0f;
  float temp_c = 0.0f;
  float alt_m = 0.0f;
  bool ready = false;

  void reset() {
    ref_pa = 0.0f;
    ref_sum = 0.0f;
    ref_count = 0;
    press_pa = 0.0f;
    temp_c = 0.0f;
    alt_m = 0.0f;
    ready = false;
  }

  bool update(float p_pa, float t_c) {
    if (!(p_pa >= kMinValidPa && p_pa <= kMaxValidPa)) return false;
    press_pa = p_pa;
    temp_c = t_c;
    if (ref_count < 16u) {
      ref_sum += p_pa;
      ++ref_count;
      ref_pa = ref_sum / static_cast<float>(ref_count);
      alt_m = 0.0f;
      ready = (ref_count >= 4u);
      return true;
    }
    const float raw_alt = 44330.0f * (1.0f - powf(p_pa / ref_pa, 0.19029495f));
    if (!ready) {
      alt_m = raw_alt;
      ready = true;
    } else {
      // Gentle 32 Hz EMA (fc ~ 1.5 Hz) rejects propwash acoustic ripple while staying responsive
      alt_m += 0.25f * (raw_alt - alt_m);
    }
    return true;
  }

  int16_t altMm() const {
    float mm = alt_m * 1000.0f;
    if (mm > 32000.0f) mm = 32000.0f;
    if (mm < -32000.0f) mm = -32000.0f;
    return static_cast<int16_t>(mm >= 0.0f ? mm + 0.5f : mm - 0.5f);
  }
};

}  // namespace spl06
}  // namespace wd
