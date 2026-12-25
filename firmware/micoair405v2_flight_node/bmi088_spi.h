#pragma once
#include <stddef.h>
#include <stdint.h>

namespace wd {

// Bosch BMI088 SPI register definitions + MicoAir405v2 board rotation helper.
// Verified against ArduPilot hwdef/MicoAir405v2/hwdef.dat + MicoAir405v2_Ports.png:
//   SPI2: SCK=PB13, MISO=PC2, MOSI=PC3, ACCEL_CS=PC13, GYRO_CS=PC14 (SPL06_CS=PA4 HIGH)
//   Board sensor->FRD (AP_Math/vector3.cpp ROTATION_ROLL_180_YAW_270):
//     (x_board_frd, y_board_frd, z_board_frd) = (-y_raw, -x_raw, -z_raw)
//   On MicoAir405v2, USB-C exits from the +Y_board_frd (right-of-arrow) edge.
//   In WonderDuck 07_controller_lower, the board mounts top-face up (+Z) with USB-C facing
//   rear (-X_robot), so the printed board arrow (+X_board_frd) points right (-Y_robot):
//     x_flu = -y_board_frd = +x_raw
//     y_flu = -x_board_frd = +y_raw
//     z_flu = -z_board_frd = +z_raw   [right-handed, det = +1]
namespace bmi088 {

// Accel registers (SPI read requires 1 dummy byte after address byte!)
constexpr uint8_t kAccChipIdReg = 0x00;
constexpr uint8_t kAccChipIdVal = 0x1E;
constexpr uint8_t kAccDataReg   = 0x12;  // 6 bytes LE: X_L, X_H, Y_L, Y_H, Z_L, Z_H
constexpr uint8_t kAccConfReg   = 0x40;  // 0xAA = normal filter (OSR1), 400 Hz ODR
constexpr uint8_t kAccRangeReg  = 0x41;  // 0x02 = +/-12 g (0x03 = +/-24 g)
constexpr uint8_t kAccPwrConf   = 0x7C;  // 0x00 = active mode
constexpr uint8_t kAccPwrCtrl   = 0x7D;  // 0x04 = accelerometer ON
constexpr uint8_t kAccSoftReset = 0x7E;  // 0xB6 = soft reset

// Gyro registers (standard SPI read, NO dummy byte)
constexpr uint8_t kGyroChipIdReg = 0x00;
constexpr uint8_t kGyroChipIdVal = 0x0F;
constexpr uint8_t kGyroDataReg   = 0x02;  // 6 bytes LE: X_L, X_H, Y_L, Y_H, Z_L, Z_H
constexpr uint8_t kGyroRangeReg  = 0x0F;  // 0x00 = +/-2000 deg/s (16.384 LSB/(deg/s))
constexpr uint8_t kGyroBwReg     = 0x10;  // 0x03 = 400 Hz ODR, 47 Hz LPF
constexpr uint8_t kGyroLpm1Reg   = 0x11;  // 0x00 = normal power mode

constexpr uint8_t kAccConf400Hz  = 0xAA;
constexpr uint8_t kAccRange12g   = 0x02;
constexpr uint8_t kGyroRange2000 = 0x00;
constexpr uint8_t kGyroBw400Hz   = 0x03;

inline int16_t clampI16(int32_t v) {
  if (v < -32767) return -32767;
  if (v > 32767) return 32767;
  return static_cast<int16_t>(v);
}

// Convert raw BMI088 +/-12g LSB to milli-g (mg): raw * 12000 / 32768.
inline int16_t accelRawToMg(int16_t raw) {
  const int32_t num = static_cast<int32_t>(raw) * 12000;
  const int32_t rounded = (num >= 0) ? ((num + 16384) / 32768) : ((num - 16384) / 32768);
  return clampI16(rounded);
}

// Convert raw BMI088 +/-2000 dps LSB to decideg/s (0.1 deg/s): raw * 20000 / 32768.
inline int16_t gyroRawToDecidegS(int16_t raw) {
  const int32_t num = static_cast<int32_t>(raw) * 20000;
  const int32_t rounded = (num >= 0) ? ((num + 16384) / 32768) : ((num - 16384) / 32768);
  return clampI16(rounded);
}

// Rotate BMI088 sensor axes to WonderDuck body FLU (+X forward, +Y left, +Z up).
// Physical mount in 07_controller_lower: top face up (+Z), USB-C facing rear (-X),
// printed board arrow pointing right (-Y). Under ArduPilot ROTATION_ROLL_180_YAW_270,
// this maps sensor axes 1:1 onto WonderDuck body FLU.
inline void rotateSensorToBodyFlu(int16_t sx, int16_t sy, int16_t sz,
                                  int16_t &bx, int16_t &by, int16_t &bz) {
  bx = sx;
  by = sy;
  bz = sz;
}

}  // namespace bmi088
}  // namespace wd
