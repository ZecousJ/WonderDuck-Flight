// WonderDuck 6S Backpack Flight Node Firmware v3.1 (MicoAir405v2 / STM32F405RGT6)
//
// Target board (arduino-cli / stm32duino):
//   STMicroelectronics:stm32:GenF4:pnum=GENERIC_F405RGTX,usb=CDCgen,xserial=generic,opt=o2std
//
// BMI088: 1 kHz sampling, 50 Hz telemetry. ESC PWM and local damping: 400 Hz.
// UART1 CRSF interlock on the release build. Host timeout: 150 ms in Flight.
// BusLinker: command up to 100 Hz and read torque plus angle at 25 Hz per side.
//
// Hardware pinout verified 1:1 against ArduPilot hwdef/MicoAir405v2/hwdef.dat:
//   PA11 / PA12      : USB OTG FS (CDC)        -> Primary RK3566 USB-C host link (protocol_v3 framed, VBUS-isolated C-to-C) + bench diag & DFU
//   PB6 / PB7        : I2C1 Slave (0x32)       -> Optional legacy I2C fallback (disabled/unplugged on C-to-C builds)
//   PB0 / PB1        : TIM3_CH3 / TIM3_CH4 PWM -> Left (S1) / Right (S2) Skywalker 80A V2 ESC (400 Hz)
//   PA2 / PA3        : USART2 (115200 8N1)     -> MicoAir MTF-02P optical flow + 6 m ToF LiDAR
//   PA0 / PA1        : UART4  (1000000 8N1)    -> Hiwonder BusLinker V3.0 (TTL) -> HX-08LCM (ID 21/22)
//   PA9 / PA10       : USART1 (420000 8N1)     -> ELRS/CRSF CH5 receiver
//   PB13 / PC2 / PC3 : SPI2 (SCK/MISO/MOSI)    -> Bosch BMI088 6-DoF IMU (ACC_CS=PC13, GYRO_CS=PC14; SPL06_CS=PA4 HIGH)
//   PC0              : ADC1_IN10               -> 6S VBAT sense (scale 21.2x, 3.30 V ref)
//   PA8 / PC4 / PC5  : RGB Status LEDs         -> Blue (PA8), Green (PC4), Red (PC5)

#include <Arduino.h>
#include <HardwareTimer.h>
#include <IWatchdog.h>
#include <SPI.h>
#include <Wire.h>

#include "bmi088_spi.h"
#include "crsf_kill.h"
#include "f405_inner_loop.h"
#include "hx_bus.h"
#include "micolink.h"
#include "protocol_v3.h"
#include "spl06_spi.h"

// Dual-word magic stored at the top of STM32F405 CCMRAM (0x1000FFF0, untouched by .bss/stack)
// before NVIC_SystemReset() to jump cleanly into STM32F405 ROM DFU (0x1FFF0000).
// Allows future firmware updates through the closed-lid rear USB-C port without pressing BOOT.
constexpr uint32_t kDfuMagicAddr = 0x1000FFF0u;
constexpr uint32_t kDfuMagic0    = 0x57444655u;  // "WDFU"
constexpr uint32_t kDfuMagic1    = ~kDfuMagic0;

// 8 MHz HSE crystal -> 168 MHz SYSCLK + exact 48 MHz USB OTG FS clock.
extern "C" void SystemClock_Config(void) {
  // Enable CCMRAM clock before checking magic (CCMDATARAMEN is 0 after reset on STM32F405).
  RCC->AHB1ENR |= RCC_AHB1ENR_CCMDATARAMEN;
  __DSB();
  volatile uint32_t *const dfu_magic = reinterpret_cast<volatile uint32_t *>(kDfuMagicAddr);
  if (dfu_magic[0] == kDfuMagic0 && dfu_magic[1] == kDfuMagic1) {
    dfu_magic[0] = 0u;
    dfu_magic[1] = 0u;
    __disable_irq();
    SysTick->CTRL = 0u;
    SysTick->LOAD = 0u;
    SysTick->VAL = 0u;
    SCB->ICSR = SCB_ICSR_PENDSTCLR_Msk;
    for (uint32_t i = 0; i < 8u; ++i) {
      NVIC->ICER[i] = 0xFFFFFFFFu;
      NVIC->ICPR[i] = 0xFFFFFFFFu;
    }
    // Note: RCC is already at 16 MHz HSI reset default here; do NOT call HAL_RCC_DeInit()
    // because HAL_RCC_DeInit() calls HAL_InitTick() and re-enables SysTick!
    // Brief USB detach settle pause (~25 ms on 16 MHz HSI) so host sees clean disconnect before DFU.
    for (volatile uint32_t d = 0; d < 80000u; ++d) {
      __NOP();
    }
    __HAL_RCC_SYSCFG_CLK_ENABLE();
    __HAL_SYSCFG_REMAPMEMORY_SYSTEMFLASH();
    SCB->VTOR = 0u;
    __DSB();
    __ISB();
    const uint32_t sp = *reinterpret_cast<volatile uint32_t *>(0x1FFF0000u);
    const uint32_t pc = *reinterpret_cast<volatile uint32_t *>(0x1FFF0004u);
    __enable_irq();
    __asm volatile(
        "msr msp, %0\n\t"
        "bx %1\n\t"
        :
        : "r"(sp), "r"(pc)
        : "memory");
    for (;;) {}
  }

  RCC_OscInitTypeDef RCC_OscInitStruct = {};
  RCC_ClkInitTypeDef RCC_ClkInitStruct = {};

  __HAL_RCC_PWR_CLK_ENABLE();
  __HAL_PWR_VOLTAGESCALING_CONFIG(PWR_REGULATOR_VOLTAGE_SCALE1);

  RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSE;
  RCC_OscInitStruct.HSEState = RCC_HSE_ON;
  RCC_OscInitStruct.PLL.PLLState = RCC_PLL_ON;
  RCC_OscInitStruct.PLL.PLLSource = RCC_PLLSOURCE_HSE;
  RCC_OscInitStruct.PLL.PLLM = 8;
  RCC_OscInitStruct.PLL.PLLN = 336;
  RCC_OscInitStruct.PLL.PLLP = RCC_PLLP_DIV2;  // 168 MHz SYSCLK
  RCC_OscInitStruct.PLL.PLLQ = 7;              // 48 MHz USB OTG FS
  if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK) {
    Error_Handler();
  }

  RCC_ClkInitStruct.ClockType =
      RCC_CLOCKTYPE_HCLK | RCC_CLOCKTYPE_SYSCLK | RCC_CLOCKTYPE_PCLK1 | RCC_CLOCKTYPE_PCLK2;
  RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
  RCC_ClkInitStruct.AHBCLKDivider = RCC_SYSCLK_DIV1;  // 168 MHz
  RCC_ClkInitStruct.APB1CLKDivider = RCC_HCLK_DIV4;   // 42 MHz (TIM3 clock = 84 MHz)
  RCC_ClkInitStruct.APB2CLKDivider = RCC_HCLK_DIV2;   // 84 MHz
  if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_5) != HAL_OK) {
    Error_Handler();
  }
}

namespace {

// --- Pin Definitions (MicoAir405v2 official hwdef.dat) ---
constexpr uint32_t kPinLedBlue  = PA8;
constexpr uint32_t kPinLedGreen = PC4;
constexpr uint32_t kPinLedRed   = PC5;

constexpr uint32_t kPinI2cScl   = PB6;
constexpr uint32_t kPinI2cSda   = PB7;

// STM32duino GENERIC_F405RGTX maps default PB0/PB1 to TIM1_CH2N/TIM1_CH3N;
// TIM3_CH3/CH4 require PB0_ALT1 / PB1_ALT1 (see variants/STM32F4xx/F405RGT_F415RGT/PeripheralPins.c).
constexpr uint32_t kPinEscL     = PB0_ALT1;  // TIM3_CH3 = S1 (Left ESC)
constexpr uint32_t kPinEscR     = PB1_ALT1;  // TIM3_CH4 = S2 (Right ESC)

constexpr uint32_t kPinCrsfTx   = PA9;  // USART1_TX -> Optional ELRS RX
constexpr uint32_t kPinCrsfRx   = PA10; // USART1_RX -> Optional ELRS TX

constexpr uint32_t kPinFlowTx   = PA2;  // USART2_TX -> MTF-02P RX
constexpr uint32_t kPinFlowRx   = PA3;  // USART2_RX -> MTF-02P TX

constexpr uint32_t kPinHxTx     = PA0;  // UART4_TX  -> BusLinker V3.0 RX (TTL)
constexpr uint32_t kPinHxRx     = PA1;  // UART4_RX  -> BusLinker V3.0 TX (TTL)

constexpr uint32_t kPinSpi2Sck  = PB13;
constexpr uint32_t kPinSpi2Miso = PC2;
constexpr uint32_t kPinSpi2Mosi = PC3;
constexpr uint32_t kPinAccCs    = PC13;
constexpr uint32_t kPinGyroCs   = PC14;
constexpr uint32_t kPinBaroCs   = PA4;  // SPL06 on shared SPI2 — keep deselected HIGH!

constexpr uint32_t kPinVbatAdc  = PC0;  // ADC1_IN10

// Release flight firmware ENFORCES ELRS/CRSF CH5 interlock on UART1 (PA9/PA10),
// completely bypassing RK3566 & Wi-Fi. Compile with -DWD_BENCH_ONLY_NO_RC=1 ONLY for desk BenchSafe
// bring-up (that build hard-blocks Flight & BenchCalib modes inside STM32 firmware!).
#ifndef WD_BENCH_ONLY_NO_RC
#define WD_BENCH_ONLY_NO_RC 0
#endif
#ifndef WD_ALLOW_FLIGHT_NO_RC
#define WD_ALLOW_FLIGHT_NO_RC 0
#endif
constexpr bool kBenchOnlyNoRc = (WD_BENCH_ONLY_NO_RC != 0);
constexpr bool kEnableCrsfKill = !kBenchOnlyNoRc && (WD_ALLOW_FLIGHT_NO_RC == 0);

// Physical mirror signs for left (ID 21) / right (ID 22) tilt servos.
// Bench-verified on Twin-7 PETG v3 (2027-01-01): +30 deg MUST tilt BOTH props FORWARD (+X, toward beak).
// With (+1, -1), +30 deg tilted both pods backward (-X), causing positive-feedback forward flip.
constexpr int8_t kTiltSignL = -1;
constexpr int8_t kTiltSignR = 1;

// VBAT divider from MicoAir405v2 hwdef.dat: HAL_BATT_VOLT_SCALE = 21.2, 12-bit ADC, 3.30 V ref.
constexpr float kVbatMvPerLsb = (3300.0f * 21.2f) / 4095.0f;

// SPI IMU chip-ID fault debounce: require 10 consecutive failed checks (1.0 s) before locking (#24).
constexpr uint8_t kImuBadStreakLimit = 10;

// --- Peripherals ---
TwoWire g_hostI2c(kPinI2cSda, kPinI2cScl);
Uart g_flowSerial(kPinFlowRx, kPinFlowTx);
Uart g_hxSerial(kPinHxRx, kPinHxTx);
Uart g_crsfSerial(kPinCrsfRx, kPinCrsfTx);
SPIClass g_imuSpi(kPinSpi2Mosi, kPinSpi2Miso, kPinSpi2Sck);
HardwareTimer *g_escTimer = nullptr;

// --- Firmware State ---
wd::Controller g_ctrl;
wd::TelemetrySnapshot g_snap;
wd::F405InnerLoop g_inner;
wd::InnerLoopOutput g_actOut;
wd::MicolinkParser g_mico;
wd::MicolinkSample g_flow;
wd::CrsfKillReceiver g_crsf;

volatile uint8_t g_rxBuf[wd::kCmdLenV3] = {0};
volatile uint8_t g_rxLen = 0;
volatile bool g_rxReady = false;
volatile uint32_t g_i2cOverrunCount = 0;
volatile uint8_t g_tlmBuf[wd::kTlmLenV3] = {0};

bool g_imuConfigured = false;
uint8_t g_imuBadStreak = 0;
uint32_t g_imuCheckMs = 0;
uint32_t g_imuUs = 0;
bool g_baroConfigured = false;
uint32_t g_baroPollMs = 0;
uint32_t g_baroOkMs = 0;
uint32_t g_baroRetryMs = 0;
wd::spl06::Calib g_baroCalib;
wd::spl06::AltitudeFilter g_baroFilter;
uint32_t g_ctrlUs = 0;
uint32_t g_tlmFlushMs = 0;
uint32_t g_vbatSampleMs = 0;
uint32_t g_servoWriteMs = 0;
uint32_t g_servoPollMs = 0;
uint32_t g_servoLOkMs = 0;
uint32_t g_servoROkMs = 0;
uint32_t g_ledMs = 0;
uint32_t g_diagMs = 0;
uint32_t g_flowRxBytes = 0;
uint32_t g_micoFrames = 0;
bool g_servoTorqueRequested = false;
bool g_pollRightNext = false;
int16_t g_lastSentTiltL = wd::kServoAngleUnknown;
int16_t g_lastSentTiltR = wd::kServoAngleUnknown;
// Soft-homing ramp on torque-on: smoothly glides from drooping angle to target at 120 deg/s
// (finishes within the 2.0 s ARMING window; zero added latency once homed in flight!).
constexpr int32_t kSoftHomeRateDdegPerS = 1200;  // 120.0 deg/s
bool g_softHoming = false;
int16_t g_softHomeL = 0;
int16_t g_softHomeR = 0;
uint32_t g_softHomeLastMs = 0;
wd::VoltageFilter g_vbat;

// Disarmed props-off motor direction bump test (hard-capped <=15% throttle & <=2.0s auto-cutoff)
constexpr uint16_t kMotorBumpMaxPm = 150u;
constexpr uint32_t kMotorBumpMaxMs = 2000u;
uint32_t g_motorBumpUntilMs = 0;
uint16_t g_motorBumpLPm = 0;
uint16_t g_motorBumpRPm = 0;

inline void stopMotorBump() {
  g_motorBumpUntilMs = 0;
  g_motorBumpLPm = 0;
  g_motorBumpRPm = 0;
}

// --- RGB Status LEDs (MicoAir405v2: PA8 Blue, PC4 Green, PC5 Red; active LOW per hwdef-bl.dat HAL_LED_ON=0) ---
inline void ledSet(bool r, bool g, bool b) {
  digitalWrite(kPinLedRed, r ? LOW : HIGH);
  digitalWrite(kPinLedGreen, g ? LOW : HIGH);
  digitalWrite(kPinLedBlue, b ? LOW : HIGH);
}

void ledUpdate(uint32_t now_ms) {
  if ((now_ms - g_ledMs) < 50u) return;
  g_ledMs = now_ms;
  const bool fast_on = ((now_ms / 120u) & 1u) != 0u;
  const bool slow_on = ((now_ms / 500u) & 1u) != 0u;
  switch (g_ctrl.phase) {
    case wd::Locked:
      ledSet(g_ctrl.fault == wd::OK ? true : fast_on, false, false);
      break;
    case wd::Idle:
      ledSet(false, false, slow_on);
      break;
    case wd::Arming:
      ledSet(fast_on, fast_on, false);
      break;
    case wd::Active:
      ledSet((g_snap.vbat_mv >= wd::kVbatConnectedMv && g_snap.vbat_mv < wd::kVbatCritMv) ? fast_on : false,
             true, false);
      break;
    case wd::Failsafe:
      // Fast cyan (G+B) blink = autonomous F405 attitude-stabilized gentle descent
      ledSet(false, fast_on, fast_on);
      break;
  }
}

// --- ESC 400 Hz Hardware PWM (TIM3_CH3 = PB0_ALT1 = S1, TIM3_CH4 = PB1_ALT1 = S2) ---
void escPwmInit() {
  g_escTimer = new HardwareTimer(TIM3);
  g_escTimer->pause();
  g_escTimer->setOverflow(2500, MICROSEC_FORMAT);  // 2500 us period = 400 Hz
  g_escTimer->setMode(3, TIMER_OUTPUT_COMPARE_PWM1, kPinEscL);
  g_escTimer->setMode(4, TIMER_OUTPUT_COMPARE_PWM1, kPinEscR);
  g_escTimer->setCaptureCompare(3, 1000, MICROSEC_COMPARE_FORMAT);
  g_escTimer->setCaptureCompare(4, 1000, MICROSEC_COMPARE_FORMAT);
  g_escTimer->refresh();
  g_escTimer->resume();
}

inline void escPwmWrite(uint16_t thr_l_pm, uint16_t thr_r_pm) {
  const uint16_t us_l = static_cast<uint16_t>(1000u + (thr_l_pm > 1000u ? 1000u : thr_l_pm));
  const uint16_t us_r = static_cast<uint16_t>(1000u + (thr_r_pm > 1000u ? 1000u : thr_r_pm));
  g_escTimer->setCaptureCompare(3, us_l, MICROSEC_COMPARE_FORMAT);
  g_escTimer->setCaptureCompare(4, us_r, MICROSEC_COMPARE_FORMAT);
}

// --- Bosch BMI088 SPI2 Helpers (SPI Mode 3, 8 MHz) ---
uint8_t accReadReg(uint8_t reg) {
  g_imuSpi.beginTransaction(SPISettings(8000000, MSBFIRST, SPI_MODE3));
  digitalWrite(kPinAccCs, LOW);
  g_imuSpi.transfer(static_cast<uint8_t>(0x80u | reg));
  g_imuSpi.transfer(0x00);  // Mandatory BMI088 Accel SPI dummy byte!
  const uint8_t v = g_imuSpi.transfer(0x00);
  digitalWrite(kPinAccCs, HIGH);
  g_imuSpi.endTransaction();
  return v;
}

void accWriteReg(uint8_t reg, uint8_t val) {
  g_imuSpi.beginTransaction(SPISettings(8000000, MSBFIRST, SPI_MODE3));
  digitalWrite(kPinAccCs, LOW);
  g_imuSpi.transfer(static_cast<uint8_t>(reg & 0x7Fu));
  g_imuSpi.transfer(val);
  digitalWrite(kPinAccCs, HIGH);
  g_imuSpi.endTransaction();
}

void accReadBurst(uint8_t reg, uint8_t *dst, size_t n) {
  g_imuSpi.beginTransaction(SPISettings(8000000, MSBFIRST, SPI_MODE3));
  digitalWrite(kPinAccCs, LOW);
  g_imuSpi.transfer(static_cast<uint8_t>(0x80u | reg));
  g_imuSpi.transfer(0x00);  // Mandatory BMI088 Accel SPI dummy byte!
  for (size_t i = 0; i < n; ++i) dst[i] = g_imuSpi.transfer(0x00);
  digitalWrite(kPinAccCs, HIGH);
  g_imuSpi.endTransaction();
}

uint8_t gyroReadReg(uint8_t reg) {
  g_imuSpi.beginTransaction(SPISettings(8000000, MSBFIRST, SPI_MODE3));
  digitalWrite(kPinGyroCs, LOW);
  g_imuSpi.transfer(static_cast<uint8_t>(0x80u | reg));
  const uint8_t v = g_imuSpi.transfer(0x00);
  digitalWrite(kPinGyroCs, HIGH);
  g_imuSpi.endTransaction();
  return v;
}

void gyroWriteReg(uint8_t reg, uint8_t val) {
  g_imuSpi.beginTransaction(SPISettings(8000000, MSBFIRST, SPI_MODE3));
  digitalWrite(kPinGyroCs, LOW);
  g_imuSpi.transfer(static_cast<uint8_t>(reg & 0x7Fu));
  g_imuSpi.transfer(val);
  digitalWrite(kPinGyroCs, HIGH);
  g_imuSpi.endTransaction();
}

void gyroReadBurst(uint8_t reg, uint8_t *dst, size_t n) {
  g_imuSpi.beginTransaction(SPISettings(8000000, MSBFIRST, SPI_MODE3));
  digitalWrite(kPinGyroCs, LOW);
  g_imuSpi.transfer(static_cast<uint8_t>(0x80u | reg));
  for (size_t i = 0; i < n; ++i) dst[i] = g_imuSpi.transfer(0x00);
  digitalWrite(kPinGyroCs, HIGH);
  g_imuSpi.endTransaction();
}

bool imuInit() {
  (void)accReadReg(wd::bmi088::kAccChipIdReg);
  delay(2);

  const uint8_t acc_id = accReadReg(wd::bmi088::kAccChipIdReg);
  const uint8_t gyro_id = gyroReadReg(wd::bmi088::kGyroChipIdReg);
  if (acc_id != wd::bmi088::kAccChipIdVal || gyro_id != wd::bmi088::kGyroChipIdVal) {
    g_imuConfigured = false;
    return false;
  }

  accWriteReg(wd::bmi088::kAccPwrConf, 0x00);
  delay(5);
  accWriteReg(wd::bmi088::kAccPwrCtrl, 0x04);
  delay(50);
  // 800 Hz ODR accel + 1000 Hz ODR (116 Hz BW) gyro so 1 kHz MCU polling has clean fresh samples
  accWriteReg(wd::bmi088::kAccConfReg, 0xAB);   // 800 Hz normal filter
  accWriteReg(wd::bmi088::kAccRangeReg, wd::bmi088::kAccRange12g);

  gyroWriteReg(wd::bmi088::kGyroLpm1Reg, 0x00);
  gyroWriteReg(wd::bmi088::kGyroRangeReg, wd::bmi088::kGyroRange2000);
  gyroWriteReg(wd::bmi088::kGyroBwReg, 0x02);   // 1000 Hz ODR, 116 Hz hardware LPF

  g_imuConfigured = true;
  g_imuBadStreak = 0;
  g_snap.imu_ok = true;
  return true;
}

void imuPoll1kHz(uint32_t now_ms, uint32_t now_us) {
  if (!g_imuConfigured || (now_ms - g_imuCheckMs) >= 100u) {
    g_imuCheckMs = now_ms;
    const bool id_ok = (accReadReg(wd::bmi088::kAccChipIdReg) == wd::bmi088::kAccChipIdVal) &&
                       (gyroReadReg(wd::bmi088::kGyroChipIdReg) == wd::bmi088::kGyroChipIdVal);
    if (id_ok) {
      g_imuBadStreak = 0;
      if (!g_imuConfigured) imuInit();
      g_snap.imu_ok = g_imuConfigured;
    } else {
      if (g_imuBadStreak < 255u) ++g_imuBadStreak;
      if (g_imuBadStreak >= kImuBadStreakLimit) {
        g_imuConfigured = false;
        g_snap.imu_ok = false;
      }
      return;
    }
  }
  if (!g_imuConfigured) return;

  const uint32_t dt_us = now_us - g_imuUs;
  if (dt_us < 1000u) return;  // 1 kHz IMU sample rate (#11)
  g_imuUs = now_us;
  const float dt_s = (dt_us > 10000u) ? 0.001f : (static_cast<float>(dt_us) * 1e-6f);

  uint8_t a_raw[6];
  uint8_t g_raw[6];
  accReadBurst(wd::bmi088::kAccDataReg, a_raw, 6);
  gyroReadBurst(wd::bmi088::kGyroDataReg, g_raw, 6);

  const int16_t sax = wd::bmi088::accelRawToMg(wd::read_i16_le(a_raw + 0));
  const int16_t say = wd::bmi088::accelRawToMg(wd::read_i16_le(a_raw + 2));
  const int16_t saz = wd::bmi088::accelRawToMg(wd::read_i16_le(a_raw + 4));

  const int16_t sgx = wd::bmi088::gyroRawToDecidegS(wd::read_i16_le(g_raw + 0));
  const int16_t sgy = wd::bmi088::gyroRawToDecidegS(wd::read_i16_le(g_raw + 2));
  const int16_t sgz = wd::bmi088::gyroRawToDecidegS(wd::read_i16_le(g_raw + 4));

  int16_t ax_b, ay_b, az_b, gx_b, gy_b, gz_b;
  wd::bmi088::rotateSensorToBodyFlu(sax, say, saz, ax_b, ay_b, az_b);
  wd::bmi088::rotateSensorToBodyFlu(sgx, sgy, sgz, gx_b, gy_b, gz_b);

  g_inner.updateImu1kHz(gx_b, gy_b, gz_b, ax_b, ay_b, az_b, dt_s);

  // Flush anti-aliased 20-sample filtered averages into telemetry every 20 ms (50 Hz)
  if ((now_ms - g_tlmFlushMs) >= 20u) {
    g_tlmFlushMs = now_ms;
    g_inner.flushTelemetryAverages(g_snap);
  }
}

// --- Goertek SPL06-001 SPI2 Barometer (shared SPI2, CS=PA4, Mode 3, 8 MHz) ---
uint8_t baroReadReg(uint8_t reg) {
  g_imuSpi.beginTransaction(SPISettings(8000000, MSBFIRST, SPI_MODE3));
  digitalWrite(kPinBaroCs, LOW);
  g_imuSpi.transfer(static_cast<uint8_t>(0x80u | reg));
  const uint8_t v = g_imuSpi.transfer(0x00);
  digitalWrite(kPinBaroCs, HIGH);
  g_imuSpi.endTransaction();
  return v;
}

void baroWriteReg(uint8_t reg, uint8_t val) {
  g_imuSpi.beginTransaction(SPISettings(8000000, MSBFIRST, SPI_MODE3));
  digitalWrite(kPinBaroCs, LOW);
  g_imuSpi.transfer(static_cast<uint8_t>(reg & 0x7Fu));
  g_imuSpi.transfer(val);
  digitalWrite(kPinBaroCs, HIGH);
  g_imuSpi.endTransaction();
}

void baroReadBurst(uint8_t reg, uint8_t *dst, size_t n) {
  g_imuSpi.beginTransaction(SPISettings(8000000, MSBFIRST, SPI_MODE3));
  digitalWrite(kPinBaroCs, LOW);
  g_imuSpi.transfer(static_cast<uint8_t>(0x80u | reg));
  for (size_t i = 0; i < n; ++i) dst[i] = g_imuSpi.transfer(0x00);
  digitalWrite(kPinBaroCs, HIGH);
  g_imuSpi.endTransaction();
}

bool baroInit() {
  const uint8_t id = baroReadReg(wd::spl06::kRegProdId);
  if ((id & 0xF0u) != wd::spl06::kProdIdExpected) {
    g_baroConfigured = false;
    g_snap.baro_ok = false;
    return false;
  }
  baroWriteReg(wd::spl06::kRegReset, wd::spl06::kSoftResetVal);
  delay(45);
  for (int i = 0; i < 20; ++i) {
    if ((baroReadReg(wd::spl06::kRegMeasCfg) & 0xC0u) == 0xC0u) break;
    delay(2);
  }
  uint8_t coef[18] = {0};
  baroReadBurst(wd::spl06::kRegCoefStart, coef, sizeof(coef));
  g_baroCalib.parseFromBytes(coef);
  if (!g_baroCalib.valid) {
    g_baroConfigured = false;
    g_snap.baro_ok = false;
    return false;
  }
  const uint8_t ext_tmp = baroReadReg(wd::spl06::kRegCoefSrce) & 0x80u;
  baroWriteReg(wd::spl06::kRegPrsCfg, wd::spl06::kPrsCfg32Hz8x);
  baroWriteReg(wd::spl06::kRegTmpCfg, static_cast<uint8_t>(ext_tmp | wd::spl06::kTmpCfg8Hz1x));
  baroWriteReg(wd::spl06::kRegCfgReg, wd::spl06::kCfgNoShift);
  baroWriteReg(wd::spl06::kRegMeasCfg, wd::spl06::kMeasContBoth);
  g_baroFilter.reset();
  g_baroConfigured = true;
  g_baroOkMs = millis();
  return true;
}

void baroPoll32Hz(uint32_t now_ms) {
  if (!g_baroConfigured) {
    g_snap.baro_ok = false;
    if ((now_ms - g_baroRetryMs) >= 2000u) {
      g_baroRetryMs = now_ms;
      // Only probe non-invasively when disarmed so SPI delay never disturbs active flight
      if (g_ctrl.phase == wd::Locked || g_ctrl.phase == wd::Idle) {
        baroInit();
      }
    }
    return;
  }
  if ((now_ms - g_baroPollMs) < 32u) return;
  g_baroPollMs = now_ms;
  const uint8_t mcfg = baroReadReg(wd::spl06::kRegMeasCfg);
  if ((mcfg & 0x10u) != 0u) {
    uint8_t raw6[6] = {0};
    baroReadBurst(wd::spl06::kRegPsrB2, raw6, sizeof(raw6));
    float p_pa = 0.0f, t_c = 0.0f;
    g_baroCalib.compensate(raw6, p_pa, t_c);
    if (g_baroFilter.update(p_pa, t_c)) {
      g_baroOkMs = now_ms;
      g_snap.baro_ok = g_baroFilter.ready;
      g_snap.baro_alt_mm = g_baroFilter.altMm();
    }
  }
  if ((now_ms - g_baroOkMs) > 600u) {
    g_snap.baro_ok = false;
  }
}

// --- MTF-02P UART2 Poll (115200 8N1) ---
void flowPoll(uint32_t now_ms) {
  const uint32_t prev_tof_rx_ms = g_flow.tof_rx_ms;
  while (g_flowSerial.available() > 0) {
    const int c = g_flowSerial.read();
    if (c < 0) break;
    ++g_flowRxBytes;
    if (g_mico.feed(static_cast<uint8_t>(c), now_ms, g_flow)) {
      ++g_micoFrames;
    }
  }
  const bool tof_ok = g_flow.tofValid(now_ms);
  const bool flow_ok = g_flow.flowValid(now_ms);
  if (tof_ok && g_flow.tof_rx_ms != prev_tof_rx_ms) {
    ++g_snap.tof_seq;
  }
  g_snap.tof_valid = tof_ok;
  g_snap.flow_valid = flow_ok;
  g_snap.tof_mm = tof_ok ? static_cast<uint16_t>(g_flow.distance_mm > 65535u ? 65535u : g_flow.distance_mm) : 0u;
  g_snap.flow_vx = flow_ok ? g_flow.flow_vel_x : 0;
  g_snap.flow_vy = flow_ok ? g_flow.flow_vel_y : 0;
  g_snap.flow_quality = (tof_ok || flow_ok) ? g_flow.flow_quality : 0u;
}

// --- ELRS/CRSF interlock receiver (UART1, 420000 8N1) ---
void crsfPoll(uint32_t now_ms) {
  if (!kEnableCrsfKill) return;
  while (g_crsfSerial.available() > 0) {
    const int c = g_crsfSerial.read();
    if (c < 0) break;
    g_crsf.feed(static_cast<uint8_t>(c), now_ms);
  }
}

// --- 6S Battery ADC1 Poll (PC0, scale 21.2) ---
void vbatPoll(uint32_t now_ms) {
  if ((now_ms - g_vbatSampleMs) < 20u) return;
  g_vbatSampleMs = now_ms;
  uint32_t acc = 0;
  for (int i = 0; i < 4; ++i) acc += static_cast<uint32_t>(analogRead(kPinVbatAdc));
  const float mv = (static_cast<float>(acc) * 0.25f) * kVbatMvPerLsb;
  g_snap.vbat_mv = g_vbat.sample(mv);
}

// --- HX-08LCM UART4 -> BusLinker V3.0 (TTL 1 Mbps) ---
void hxDrainRx() {
  while (g_hxSerial.available() > 0) g_hxSerial.read();
}

void hxWrite(uint8_t id, uint8_t addr, const uint8_t *data, size_t n) {
  if (n > 12u) return;
  uint8_t buf[20];
  const size_t len = hx::buildWrite(buf, id, addr, data, n);
  g_hxSerial.write(buf, len);
  g_hxSerial.flush();
  delayMicroseconds(350);
  hxDrainRx();
}

void hxSyncWrite2(uint8_t addr,
                  uint8_t id1, const uint8_t *d1,
                  uint8_t id2, const uint8_t *d2, size_t n) {
  if (n > 8u) return;
  uint8_t buf[32];
  const size_t len = hx::buildSyncWrite2(buf, addr, id1, d1, id2, d2, n);
  g_hxSerial.write(buf, len);
  g_hxSerial.flush();
  delayMicroseconds(40);  // Broadcast SYNC_WRITE has zero reply; drain BusLinker TX echo only
  hxDrainRx();
}

void hxSyncWriteTorque(bool enable) {
  const uint8_t v = enable ? 1u : 0u;
  hxSyncWrite2(hx::kRegTorqueEnable, hx::kLeftId, &v, hx::kRightId, &v, 1);
}

void hxWriteGoalDecideg(uint8_t id, int16_t ddeg) {
  const uint16_t raw = hx::positionFromDecideg(ddeg);
  // Write Accel(41)=0, GoalPos(42..43)=raw, RunningTime(44..45)=0, GoalSpeed(46..47)=0
  // in one 7-byte burst (matches Hiwonder duck-control & wonderduck_studio move_direct).
  const uint8_t bytes[7] = {
      0u,
      static_cast<uint8_t>(raw & 0xFFu),
      static_cast<uint8_t>((raw >> 8) & 0xFFu),
      0u,
      0u,
      0u,
      0u,
  };
  hxWrite(id, hx::kRegAccel, bytes, sizeof(bytes));
}

void hxSyncWriteGoalDecideg(int16_t ddeg_l, int16_t ddeg_r) {
  const uint16_t raw_l = hx::positionFromDecideg(ddeg_l);
  const uint16_t raw_r = hx::positionFromDecideg(ddeg_r);
  const uint8_t bl[7] = {
      0u,
      static_cast<uint8_t>(raw_l & 0xFFu),
      static_cast<uint8_t>((raw_l >> 8) & 0xFFu),
      0u, 0u, 0u, 0u,
  };
  const uint8_t br[7] = {
      0u,
      static_cast<uint8_t>(raw_r & 0xFFu),
      static_cast<uint8_t>((raw_r >> 8) & 0xFFu),
      0u, 0u, 0u, 0u,
  };
  hxSyncWrite2(hx::kRegAccel, hx::kLeftId, bl, hx::kRightId, br, sizeof(bl));
}

bool hxReadBlock(uint8_t id, uint8_t addr, uint8_t *out, uint8_t n) {
  if (n == 0u || n > 40u) return false;
  uint8_t req[8];
  const size_t req_len = hx::buildRead(req, id, addr, n);
  hxDrainRx();
  g_hxSerial.write(req, req_len);
  g_hxSerial.flush();

  uint8_t rx[64];
  size_t got = 0;
  const size_t need = static_cast<size_t>(n) + 6u;
  const uint32_t t0 = micros();
  while ((micros() - t0) < 1800u && got < sizeof(rx)) {
    if (g_hxSerial.available() <= 0) continue;
    rx[got++] = static_cast<uint8_t>(g_hxSerial.read());
    if (got >= need && hx::parseReadReply(rx, got, id, out, n)) return true;
  }
  return false;
}

bool hxReadFeedback(uint8_t id, hx::MotionFeedback &feedback) {
  uint8_t req[8];
  const size_t req_len = hx::buildRead(req, id, hx::kRegTorqueEnable, hx::kFeedbackBytes);
  hxDrainRx();
  g_hxSerial.write(req, req_len);
  g_hxSerial.flush();

  uint8_t rx[sizeof(req) + hx::kFeedbackFrame];
  size_t got = 0;
  const uint32_t t0 = micros();
  while ((micros() - t0) < 700u && got < sizeof(rx)) {
    if (g_hxSerial.available() <= 0) continue;
    rx[got++] = static_cast<uint8_t>(g_hxSerial.read());
    if (got >= hx::kFeedbackFrame && hx::parseFeedback(rx, got, id, feedback)) return true;
  }
  return false;
}

// Low-latency event-driven servo write (eliminates 20 ms async beat lag, capped at 100 Hz / 10 ms)
// plus 50 Hz alternating position readback (#9).
void servoStep(uint32_t now_ms, bool interlock_closed, int16_t cmd_l_ddeg, int16_t cmd_r_ddeg) {
  const bool want_enable = interlock_closed && g_ctrl.servoEnabled();
  // Poll after the torque transition, not while the last write is still being applied.
  if (want_enable != g_servoTorqueRequested) g_servoPollMs = now_ms;

  if (!want_enable) {
    g_softHoming = false;
    if (g_servoTorqueRequested) {
      hxSyncWriteTorque(false);
      g_servoTorqueRequested = false;
      g_lastSentTiltL = wd::kServoAngleUnknown;
      g_lastSentTiltR = wd::kServoAngleUnknown;
      g_servoWriteMs = now_ms;
    }
  } else {
    // Rising edge of torque-on: start soft-homing from each servo's actual present angle
    // so drooping pods glide smoothly at 120 deg/s instead of snapping violently to 0 deg.
    if (!g_servoTorqueRequested) {
      g_softHomeL = (g_snap.servo_l_ok && g_snap.servo_l_ddeg != wd::kServoAngleUnknown)
                        ? g_snap.servo_l_ddeg
                        : cmd_l_ddeg;
      g_softHomeR = (g_snap.servo_r_ok && g_snap.servo_r_ddeg != wd::kServoAngleUnknown)
                        ? g_snap.servo_r_ddeg
                        : cmd_r_ddeg;
      g_softHoming = (g_softHomeL != cmd_l_ddeg) || (g_softHomeR != cmd_r_ddeg);
      g_softHomeLastMs = now_ms;
    }

    int16_t out_l_ddeg = cmd_l_ddeg;
    int16_t out_r_ddeg = cmd_r_ddeg;
    const uint32_t since_write = now_ms - g_servoWriteMs;
    if (g_softHoming) {
      if (!g_servoTorqueRequested) {
        // First torque-on frame: command exact present angle (zero jerk), then enable torque.
        out_l_ddeg = g_softHomeL;
        out_r_ddeg = g_softHomeR;
      } else if (since_write >= 10u) {
        uint32_t dt_ms = now_ms - g_softHomeLastMs;
        if (dt_ms > 50u) dt_ms = 50u;
        int32_t step = static_cast<int32_t>((dt_ms * static_cast<uint32_t>(kSoftHomeRateDdegPerS) + 500u) / 1000u);
        if (step < 1) step = 1;
        g_softHomeLastMs = now_ms;

        int32_t err_l = static_cast<int32_t>(cmd_l_ddeg) - static_cast<int32_t>(g_softHomeL);
        if (err_l > step) g_softHomeL = static_cast<int16_t>(g_softHomeL + step);
        else if (err_l < -step) g_softHomeL = static_cast<int16_t>(g_softHomeL - step);
        else g_softHomeL = cmd_l_ddeg;

        int32_t err_r = static_cast<int32_t>(cmd_r_ddeg) - static_cast<int32_t>(g_softHomeR);
        if (err_r > step) g_softHomeR = static_cast<int16_t>(g_softHomeR + step);
        else if (err_r < -step) g_softHomeR = static_cast<int16_t>(g_softHomeR - step);
        else g_softHomeR = cmd_r_ddeg;

        out_l_ddeg = g_softHomeL;
        out_r_ddeg = g_softHomeR;
        if (g_softHomeL == cmd_l_ddeg && g_softHomeR == cmd_r_ddeg) {
          g_softHoming = false;
        }
      } else {
        out_l_ddeg = g_softHomeL;
        out_r_ddeg = g_softHomeR;
      }
    }

    const int32_t dl = abs(static_cast<int32_t>(out_l_ddeg) - static_cast<int32_t>(g_lastSentTiltL));
    const int32_t dr = abs(static_cast<int32_t>(out_r_ddeg) - static_cast<int32_t>(g_lastSentTiltR));
    const bool changed = (g_lastSentTiltL == wd::kServoAngleUnknown) || (dl >= 1) || (dr >= 1);
    if ((changed && since_write >= 10u) || since_write >= 20u || !g_servoTorqueRequested) {
      g_servoWriteMs = now_ms;
      hxSyncWriteGoalDecideg(static_cast<int16_t>(kTiltSignL * out_l_ddeg),
                             static_cast<int16_t>(kTiltSignR * out_r_ddeg));
      g_lastSentTiltL = out_l_ddeg;
      g_lastSentTiltR = out_r_ddeg;
      if (!g_servoTorqueRequested) {
        hxSyncWriteTorque(true);
        g_servoTorqueRequested = true;
      }
    }
  }

  // Alternating feedback readback at 50 Hz (25 Hz per servo)
  if ((now_ms - g_servoPollMs) >= 20u) {
    g_servoPollMs = now_ms;
    const uint8_t id = g_pollRightNext ? hx::kRightId : hx::kLeftId;
    const int8_t sign = g_pollRightNext ? kTiltSignR : kTiltSignL;
    int16_t &angle = g_pollRightNext ? g_snap.servo_r_ddeg : g_snap.servo_l_ddeg;
    uint32_t &last_ok = g_pollRightNext ? g_servoROkMs : g_servoLOkMs;
    hx::MotionFeedback feedback{};
    if (hxReadFeedback(id, feedback)) {
      angle = static_cast<int16_t>(hx::decidegFromPosition(feedback.position) * sign);
      if (feedback.torque == static_cast<uint8_t>(want_enable)) {
        last_ok = now_ms;
      } else {
        last_ok = 0u;
        if (!want_enable) {
          const uint8_t off = 0;
          hxWrite(id, hx::kRegTorqueEnable, &off, 1);
        }
      }
    }
    g_pollRightNext = !g_pollRightNext;
  }

  g_snap.servo_l_ok = (g_servoLOkMs != 0 && (now_ms - g_servoLOkMs) <= 250u);
  g_snap.servo_r_ok = (g_servoROkMs != 0 && (now_ms - g_servoROkMs) <= 250u);
  if (!g_snap.servo_l_ok) g_snap.servo_l_ddeg = wd::kServoAngleUnknown;
  if (!g_snap.servo_r_ok) g_snap.servo_r_ddeg = wd::kServoAngleUnknown;
}

// --- I2C1 Slave ISRs (PB6 SCL, PB7 SDA, 0x32) ---
// Overrun-safe (#22): if host writes a newer frame before loop() consumed the previous one,
// simply overwrite g_rxBuf with the latest frame instead of locking motors!
void onI2cReceive(int n) {
  if (g_rxReady) ++g_i2cOverrunCount;
  uint8_t i = 0;
  while (g_hostI2c.available() > 0) {
    const uint8_t v = static_cast<uint8_t>(g_hostI2c.read());
    if (i < wd::kCmdLenV3) g_rxBuf[i] = v;
    ++i;
  }
  g_rxLen = (i == n && (i == wd::kCmdLenV3 || i == wd::kCmdLenV2)) ? i : 0;
  g_rxReady = true;
}

void onI2cRequest() {
  uint8_t out[wd::kTlmLenV3];
  for (size_t i = 0; i < wd::kTlmLenV3; ++i) out[i] = g_tlmBuf[i];
  g_hostI2c.write(out, wd::kTlmLenV3);
}

void publishTelemetry() {
  uint8_t pkt[wd::kTlmLenV3];
  g_ctrl.packTelemetry(pkt, g_snap);
  noInterrupts();
  for (size_t i = 0; i < wd::kTlmLenV3; ++i) g_tlmBuf[i] = pkt[i];
  interrupts();
}

wd::UsbStreamParser g_usbParser;
bool g_usbBinarySeen = false;
uint32_t g_usbBinaryActiveMs = 0;

bool hxPingId(uint8_t id, uint8_t &found_id, uint8_t &err_out, uint8_t *raw_rx = nullptr, size_t *raw_len = nullptr) {
  uint8_t req[6];
  const size_t req_len = hx::buildPing(req, id);
  hxDrainRx();
  g_hxSerial.write(req, req_len);
  g_hxSerial.flush();

  uint8_t rx[24];
  size_t got = 0;
  const uint32_t t0 = micros();
  while ((micros() - t0) < 1200u && got < sizeof(rx)) {
    while (g_hxSerial.available() > 0 && got < sizeof(rx)) {
      rx[got++] = static_cast<uint8_t>(g_hxSerial.read());
    }
    if (got >= 6u && hx::parsePingReplyAuto(rx, got, req, req_len, found_id, err_out)) {
      if (raw_rx && raw_len) {
        const size_t cp = got < *raw_len ? got : *raw_len;
        memcpy(raw_rx, rx, cp);
        *raw_len = cp;
      }
      return true;
    }
  }
  if (raw_rx && raw_len) {
    const size_t cp = got < *raw_len ? got : *raw_len;
    memcpy(raw_rx, rx, cp);
    *raw_len = cp;
  }
  return false;
}

void hxBenchScan() {
  Serial.print("[HXSCAN] Scanning IDs 0..30 + broadcast(254) @ 1000000 bps...\r\n");
  int found = 0;
  for (uint8_t id = 0; id <= 30; ++id) {
    IWatchdog.reload();
    uint8_t fid = 0, err = 0;
    if (hxPingId(id, fid, err)) {
      hx::MotionFeedback feedback{};
      const bool pos_ok = hxReadFeedback(fid, feedback);
      char msg[96];
      snprintf(msg, sizeof(msg), "[HXSCAN] FOUND id=%u err=%u raw_pos=%u (ok=%u)\r\n",
               static_cast<unsigned>(fid), static_cast<unsigned>(err),
               static_cast<unsigned>(feedback.position), pos_ok ? 1u : 0u);
      Serial.print(msg);
      ++found;
    }
  }
  IWatchdog.reload();
  uint8_t fid = 0, err = 0;
  uint8_t rx[24];
  size_t rlen = sizeof(rx);
  if (hxPingId(0xFE, fid, err, rx, &rlen)) {
    hx::MotionFeedback feedback{};
    const bool pos_ok = hxReadFeedback(fid, feedback);
    char msg[96];
    snprintf(msg, sizeof(msg), "[HXSCAN] BROADCAST(254) -> id=%u err=%u raw_pos=%u (ok=%u)\r\n",
             static_cast<unsigned>(fid), static_cast<unsigned>(err),
             static_cast<unsigned>(feedback.position), pos_ok ? 1u : 0u);
    Serial.print(msg);
    ++found;
  } else {
    char msg[120];
    int n = snprintf(msg, sizeof(msg), "[HXSCAN] done found=%d bcast_rx(%u):", found, static_cast<unsigned>(rlen));
    for (size_t i = 0; i < rlen && n + 4 < static_cast<int>(sizeof(msg)); ++i) {
      n += snprintf(msg + n, sizeof(msg) - n, " %02X", rx[i]);
    }
    Serial.print(msg);
    Serial.print("\r\n");
  }
}

void hxBenchSetId(int old_id, int new_id) {
  if (old_id < 0 || old_id > 253 || new_id < 1 || new_id > 253) {
    Serial.print("[HXSETID] Invalid ID range (old 0..253, new 1..253)\r\n");
    return;
  }
  uint8_t fid = 0, err = 0;
  if (!hxPingId(static_cast<uint8_t>(old_id), fid, err)) {
    char msg[80];
    snprintf(msg, sizeof(msg), "[HXSETID] FAIL: no servo responded to old_id=%d\r\n", old_id);
    Serial.print(msg);
    return;
  }
  const uint8_t zero = 0;
  const uint8_t one = 1;
  const uint8_t nid = static_cast<uint8_t>(new_id);
  hxWrite(static_cast<uint8_t>(old_id), hx::kRegTorqueEnable, &zero, 1);
  delay(5);
  hxWrite(static_cast<uint8_t>(old_id), hx::kRegLock, &zero, 1);
  delay(10);
  hxWrite(static_cast<uint8_t>(old_id), hx::kRegId, &nid, 1);
  delay(20);
  hxWrite(nid, hx::kRegLock, &one, 1);
  delay(20);
  IWatchdog.reload();

  fid = 0;
  err = 0;
  const bool ok = hxPingId(nid, fid, err);
  hx::MotionFeedback feedback{};
  const bool pos_ok = ok && hxReadFeedback(nid, feedback);
  char msg[112];
  snprintf(msg, sizeof(msg), "[HXSETID] %d -> %d : %s (ping_id=%u err=%u raw_pos=%u pos_ok=%u)\r\n",
           old_id, new_id, ok ? "OK" : "FAIL",
           static_cast<unsigned>(fid), static_cast<unsigned>(err),
           static_cast<unsigned>(feedback.position), pos_ok ? 1u : 0u);
  Serial.print(msg);
}

void hxBenchCenter(int id, bool torque_on) {
  if (id < 0 || id > 253) {
    Serial.print("[HXCENTER] Invalid ID\r\n");
    return;
  }
  const uint8_t uid = static_cast<uint8_t>(id);
  if (torque_on) hxWriteGoalDecideg(uid, 0);
  const uint8_t torque = static_cast<uint8_t>(torque_on);
  hxWrite(uid, hx::kRegTorqueEnable, &torque, 1);
  for (int i = 0; i < (torque_on ? 6 : 1); ++i) {
    IWatchdog.reload();
    delay(50);
  }
  hx::MotionFeedback feedback{};
  const bool valid = hxReadFeedback(uid, feedback);
  const bool ok = valid && feedback.torque == torque &&
                  (!torque_on || abs(hx::decidegFromPosition(feedback.position)) <= 20);
  char msg[96];
  snprintf(msg, sizeof(msg), "[%s] id=%d torque=%d present=%d (ok=%u)\r\n",
           torque_on ? "HXCENTER" : "HXRELAX", id, valid ? feedback.torque : -1,
           valid ? feedback.position : -1, ok ? 1u : 0u);
  Serial.print(msg);
}

void hxBenchZero(int id) {
  if (id < 0 || id > 253) {
    Serial.print("[HXZERO] Invalid ID\r\n");
    return;
  }
  const uint8_t uid = static_cast<uint8_t>(id);
  const bool was_enabled = g_servoTorqueRequested;
  g_ctrl.last_rx_ms = millis();
  // Hiwonder HX-08LCM hardware midpoint calibration (matches wonderduck_studio Reg 40 = 128):
  // writes current 360-deg magnetic encoder position as 2048 (0.0 deg) permanently in NVS.
  const uint8_t cal = hx::kTorqueMidpointCalib;
  hxWrite(uid, hx::kRegTorqueEnable, &cal, 1);
  for (int i = 0; i < 4; ++i) {
    IWatchdog.reload();
    delay(10);
  }
  hxWriteGoalDecideg(uid, 0);
  const uint8_t torque = static_cast<uint8_t>(was_enabled ? 1 : 0);
  hxWrite(uid, hx::kRegTorqueEnable, &torque, 1);
  delay(5);
  IWatchdog.reload();

  hx::MotionFeedback feedback{};
  const bool valid = hxReadFeedback(uid, feedback);
  const bool ok = valid && abs(static_cast<int>(feedback.position) - static_cast<int>(hx::kNeutralTick)) <= 16;
  const uint32_t done_ms = millis();
  g_ctrl.last_rx_ms = done_ms;
  if (ok) {
    if (uid == hx::kLeftId) {
      g_ctrl.tilt_l_ddeg = 0;
      g_actOut.tilt_l_ddeg = 0;
      g_lastSentTiltL = 0;
      g_snap.servo_l_ddeg = 0;
      g_servoLOkMs = done_ms;
      g_snap.servo_l_ok = true;
    } else if (uid == hx::kRightId) {
      g_ctrl.tilt_r_ddeg = 0;
      g_actOut.tilt_r_ddeg = 0;
      g_lastSentTiltR = 0;
      g_snap.servo_r_ddeg = 0;
      g_servoROkMs = done_ms;
      g_snap.servo_r_ok = true;
    }
    publishTelemetry();
  }
  char msg[96];
  snprintf(msg, sizeof(msg), "[HXZERO] id=%d present=%d (ok=%u)\r\n",
           id, valid ? static_cast<int>(feedback.position) : -1, ok ? 1u : 0u);
  Serial.print(msg);
}

void hxBenchDump(int id) {
  if (id < 0 || id > 253) {
    Serial.print("[HXDUMP] Invalid ID\r\n");
    return;
  }
  uint8_t regs[70] = {0};
  const uint8_t uid = static_cast<uint8_t>(id);
  const bool ok1 = hxReadBlock(uid, 0, regs, 35);
  IWatchdog.reload();
  const bool ok2 = ok1 && hxReadBlock(uid, 35, regs + 35, 35);
  IWatchdog.reload();
  if (!ok2) {
    char msg[64];
    snprintf(msg, sizeof(msg), "[HXDUMP] id=%d FAIL (ok1=%u)\r\n", id, ok1 ? 1u : 0u);
    Serial.print(msg);
    return;
  }
  char line[260];
  int n = snprintf(line, sizeof(line), "[HXDUMP] id=%d:", id);
  for (int i = 0; i < 70 && n + 4 < static_cast<int>(sizeof(line)); ++i) {
    n += snprintf(line + n, sizeof(line) - n, " %02X", regs[i]);
  }
  Serial.print(line);
  Serial.print("\r\n");
}

void hxBenchUnzero(int id) {
  if (id < 0 || id > 253) {
    Serial.print("[HXUNZERO] Invalid ID\r\n");
    return;
  }
  const uint8_t uid = static_cast<uint8_t>(id);
  const uint8_t zero = 0;
  const uint8_t one = 1;
  const uint8_t ofs_zero[2] = {0, 0};
  hxWrite(uid, hx::kRegTorqueEnable, &zero, 1);
  delay(5);
  hxWrite(uid, hx::kRegLock, &zero, 1);
  delay(10);
  hxWrite(uid, hx::kRegOffsetL, ofs_zero, 2);
  delay(20);
  hxWrite(uid, hx::kRegLock, &one, 1);
  delay(20);
  IWatchdog.reload();

  hx::MotionFeedback feedback{};
  const bool valid = hxReadFeedback(uid, feedback);
  if (valid) {
    const uint32_t now_ms = millis();
    if (uid == hx::kLeftId) {
      g_snap.servo_l_ddeg = static_cast<int16_t>(hx::decidegFromPosition(feedback.position) * kTiltSignL);
      g_servoLOkMs = now_ms;
      g_snap.servo_l_ok = true;
    } else if (uid == hx::kRightId) {
      g_snap.servo_r_ddeg = static_cast<int16_t>(hx::decidegFromPosition(feedback.position) * kTiltSignR);
      g_servoROkMs = now_ms;
      g_snap.servo_r_ok = true;
    }
    publishTelemetry();
  }
  char msg[96];
  snprintf(msg, sizeof(msg), "[HXUNZERO] id=%d present=%d (ok=%u)\r\n",
           id, valid ? static_cast<int>(feedback.position) : -1, valid ? 1u : 0u);
  Serial.print(msg);
}

void flowBenchDump() {
  Serial.print("[FLOWDUMP] Capturing 96 raw bytes from UART2 (115200)...\r\n");
  uint8_t buf[96];
  size_t got = 0;
  const uint32_t t0 = millis();
  while (got < sizeof(buf) && (millis() - t0) < 400u) {
    IWatchdog.reload();
    while (g_flowSerial.available() > 0 && got < sizeof(buf)) {
      const int c = g_flowSerial.read();
      if (c >= 0) buf[got++] = static_cast<uint8_t>(c);
    }
  }
  char line[128];
  snprintf(line, sizeof(line), "[FLOWDUMP] got=%u bytes:", static_cast<unsigned>(got));
  Serial.print(line);
  for (size_t i = 0; i < got; ++i) {
    if ((i % 16u) == 0u) Serial.print("\r\n  ");
    snprintf(line, sizeof(line), "%02X ", buf[i]);
    Serial.print(line);
  }
  Serial.print("\r\n");
}

void flowBenchPass() {
  // Transparent USB-C <-> UART2 (115200) bridge for MicoAssistant / protocol configuration.
  // Safe: ESCs stay forced to 1000 us, IWDG reloaded continuously. Exit via power cycle or "~~~EXIT~~~".
  escPwmWrite(0, 0);
  Serial.print("[FLOWPASS] Transparent USB<->UART2 bridge active (power-cycle or send ~~~EXIT~~~ to leave)\r\n");
  Serial.flush();
  const char kExit[] = "~~~EXIT~~~";
  size_t match = 0;
  for (;;) {
    IWatchdog.reload();
    while (g_flowSerial.available() > 0) {
      const int c = g_flowSerial.read();
      if (c >= 0) Serial.write(static_cast<uint8_t>(c));
    }
    while (Serial.available() > 0) {
      const int c = Serial.read();
      if (c < 0) break;
      const uint8_t b = static_cast<uint8_t>(c);
      if (b == static_cast<uint8_t>(kExit[match])) {
        ++match;
        if (match == sizeof(kExit) - 1) {
          Serial.print("\r\n[FLOWPASS] Exited\r\n");
          return;
        }
      } else {
        match = (b == static_cast<uint8_t>(kExit[0])) ? 1u : 0u;
      }
      g_flowSerial.write(b);
    }
  }
}

void handleAsciiUsbCommand(const char *cmd_str, bool interlock_closed) {
  const bool bench_safe = (g_ctrl.phase == wd::Idle || g_ctrl.phase == wd::Locked);
  const bool bench_zero_allowed =
      bench_safe || (g_ctrl.mode == wd::BenchSafe && g_ctrl.thr_l_pm == 0 && g_ctrl.thr_r_pm == 0);
  if (strcmp(cmd_str, "KILL") == 0) {
    // Independent USB-C emergency kill (works in ANY phase!)
    stopMotorBump();
    g_ctrl.lock(wd::Physical);
    escPwmWrite(0, 0);
    publishTelemetry();
    Serial.print("[MicoAir405v2] USB-C EMERGENCY KILL LATCHED -> LOCKED\r\n");
  } else if (strcmp(cmd_str, "MOTORSTOP") == 0) {
    stopMotorBump();
    if (!g_ctrl.escEnabled() || (g_ctrl.mode == wd::BenchSafe && g_ctrl.thr_l_pm == 0u && g_ctrl.thr_r_pm == 0u)) {
      escPwmWrite(0, 0);
    }
    Serial.print("[MOTORSTOP] ok=1\r\n");
  } else if (strncmp(cmd_str, "MOTORBUMP ", 10) == 0) {
    char side = 0;
    int pct = 0;
    int dur_ms = 0;
    if (!bench_zero_allowed || !interlock_closed) {
      Serial.print("[MOTORBUMP] rejected (requires IDLE/BENCH_SAFE & interlock) (ok=0)\r\n");
    } else if (sscanf(cmd_str + 10, " %c %d %d", &side, &pct, &dur_ms) != 3) {
      Serial.print("[MOTORBUMP] usage: MOTORBUMP <L|R> <1..15> <100..2000> (ok=0)\r\n");
    } else {
      if (side == 'l') side = 'L';
      if (side == 'r') side = 'R';
      if ((side != 'L' && side != 'R') || pct < 1 || pct > 15 || dur_ms < 100 ||
          static_cast<uint32_t>(dur_ms) > kMotorBumpMaxMs) {
        Serial.print("[MOTORBUMP] out of range (side=L|R, pct=1..15, ms=100..2000) (ok=0)\r\n");
      } else {
        const uint16_t pm = static_cast<uint16_t>(pct * 10);
        g_motorBumpLPm = (side == 'L') ? (pm <= kMotorBumpMaxPm ? pm : kMotorBumpMaxPm) : 0u;
        g_motorBumpRPm = (side == 'R') ? (pm <= kMotorBumpMaxPm ? pm : kMotorBumpMaxPm) : 0u;
        g_motorBumpUntilMs = millis() + static_cast<uint32_t>(dur_ms);
        if (g_motorBumpUntilMs == 0u) g_motorBumpUntilMs = 1u;
        escPwmWrite(g_motorBumpLPm, g_motorBumpRPm);
        char msg[88];
        snprintf(msg, sizeof(msg), "[MOTORBUMP] side=%c pct=%d ms=%d (ok=1)\r\n", side, pct, dur_ms);
        Serial.print(msg);
      }
    }
  } else if (strcmp(cmd_str, "BOOTDFU") == 0) {
    if (bench_safe) {
      stopMotorBump();
      escPwmWrite(0, 0);
      Serial.print("[MicoAir405v2] Entering STM32 ROM DFU...\r\n");
      Serial.flush();
      delay(25);
      RCC->AHB1ENR |= RCC_AHB1ENR_CCMDATARAMEN;
      __DSB();
      volatile uint32_t *const dfu_magic = reinterpret_cast<volatile uint32_t *>(kDfuMagicAddr);
      dfu_magic[0] = kDfuMagic0;
      dfu_magic[1] = kDfuMagic1;
      __DSB();
      NVIC_SystemReset();
    } else {
      Serial.print("[MicoAir405v2] BOOTDFU rejected while armed/active!\r\n");
    }
  } else if (strcmp(cmd_str, "HXSCAN") == 0) {
    if (bench_safe) hxBenchScan();
    else Serial.print("[HXSCAN] rejected while armed/active!\r\n");
  } else if (strncmp(cmd_str, "HXSETID ", 8) == 0) {
    int old_id = -1, new_id = -1;
    if (!bench_safe) {
      Serial.print("[HXSETID] rejected while armed/active!\r\n");
    } else if (sscanf(cmd_str + 8, "%d %d", &old_id, &new_id) == 2) {
      hxBenchSetId(old_id, new_id);
    } else {
      Serial.print("[HXSETID] usage: HXSETID <old_id> <new_id>\r\n");
    }
  } else if (strncmp(cmd_str, "HXCENTER ", 9) == 0) {
    int id = -1;
    if (!bench_safe) {
      Serial.print("[HXCENTER] rejected while armed/active!\r\n");
    } else if (sscanf(cmd_str + 9, "%d", &id) == 1) {
      hxBenchCenter(id, true);
    }
  } else if (strcmp(cmd_str, "FLOWDUMP") == 0) {
    if (bench_safe) flowBenchDump();
    else Serial.print("[FLOWDUMP] rejected while armed/active!\r\n");
  } else if (strcmp(cmd_str, "FLOWPASS") == 0) {
    if (bench_safe) flowBenchPass();
    else Serial.print("[FLOWPASS] rejected while armed/active!\r\n");
  } else if (strncmp(cmd_str, "HXRELAX ", 8) == 0) {
    int id = -1;
    if (!bench_safe) {
      Serial.print("[HXRELAX] rejected while armed/active!\r\n");
    } else if (sscanf(cmd_str + 8, "%d", &id) == 1) {
      hxBenchCenter(id, false);
    }
  } else if (strncmp(cmd_str, "HXZERO ", 7) == 0) {
    int id = -1;
    if (!bench_zero_allowed) {
      Serial.print("[HXZERO] rejected outside IDLE/BENCH_SAFE!\r\n");
    } else if (sscanf(cmd_str + 7, "%d", &id) == 1) {
      hxBenchZero(id);
    }
  } else if (strncmp(cmd_str, "HXUNZERO ", 9) == 0) {
    int id = -1;
    if (!bench_safe) {
      Serial.print("[HXUNZERO] rejected while armed/active!\r\n");
    } else if (sscanf(cmd_str + 9, "%d", &id) == 1) {
      hxBenchUnzero(id);
    }
  } else if (strncmp(cmd_str, "HXDUMP ", 7) == 0) {
    int id = -1;
    if (!bench_safe) {
      Serial.print("[HXDUMP] rejected while armed/active!\r\n");
    } else if (sscanf(cmd_str + 7, "%d", &id) == 1) {
      hxBenchDump(id);
    }
  }
}

bool usbLinkPoll(uint32_t now_ms, bool interlock_closed) {
  bool got_cmd = false;
  while (Serial.available() > 0) {
    const int ch = Serial.read();
    if (ch < 0) break;
    const wd::UsbEvent ev = g_usbParser.feed(static_cast<uint8_t>(ch), now_ms);
    if (ev == wd::UsbEvent::CommandFrame) {
      g_usbBinarySeen = true;
      g_usbBinaryActiveMs = now_ms;
      g_ctrl.receive(g_usbParser.cmd_buf, g_usbParser.cmd_len, now_ms, interlock_closed, g_snap.imu_ok);
      publishTelemetry();
      got_cmd = true;
    } else if (ev == wd::UsbEvent::TelemetryPoll) {
      g_usbBinarySeen = true;
      g_usbBinaryActiveMs = now_ms;
      publishTelemetry();
      uint8_t frame[wd::kUsbTlmFrameLen];
      g_ctrl.packUsbTelemetry(frame, g_snap);
      Serial.write(frame, wd::kUsbTlmFrameLen);
    } else if (ev == wd::UsbEvent::TelemetryPollV4) {
      g_usbBinarySeen = true;
      g_usbBinaryActiveMs = now_ms;
      publishTelemetry();
      uint8_t frame[wd::kUsbTlmFrameLenV4];
      g_ctrl.packUsbTelemetryV4(frame, g_snap);
      Serial.write(frame, wd::kUsbTlmFrameLenV4);
    } else if (ev == wd::UsbEvent::AsciiLine) {
      handleAsciiUsbCommand(g_usbParser.ascii_buf, interlock_closed);
    }
  }
  return got_cmd;
}

void usbDiagPoll(uint32_t now_ms) {
  if (g_usbBinarySeen && (now_ms - g_usbBinaryActiveMs) < wd::kUsbBinaryQuietDiagMs) return;
  if ((now_ms - g_diagMs) < 500u) return;
  g_diagMs = now_ms;
  if (!Serial) return;
  float r = 0.0f, p = 0.0f, uz = 1.0f;
  g_inner.getRollPitch(r, p, uz);
  const int r10 = static_cast<int>(r * 572.9578f + (r >= 0.0f ? 0.5f : -0.5f));
  const int p10 = static_cast<int>(p * 572.9578f + (p >= 0.0f ? 0.5f : -0.5f));
  const char rs = (r10 < 0) ? '-' : '+';
  const char ps = (p10 < 0) ? '-' : '+';
  const int ra = (r10 < 0) ? -r10 : r10;
  const int pa = (p10 < 0) ? -p10 : p10;
  char line[336];
  snprintf(line, sizeof(line),
           "[MicoAir405v2 v3.1] ph=%u flt=%u imu=%u drop=%lu ovr=%lu vbat=%umV tof=%umm(%u) baro=%+dmm(%u,%ldPa) flow=(%d,%d)q=%u(%u) mico=%lu/%luB acc=(%+d,%+d,%+d)mg gyro=(%+d,%+d,%+d) rp=(%c%d.%d,%c%d.%d)deg srv=(%d,%d)\r\n",
           static_cast<unsigned>(g_ctrl.phase),
           static_cast<unsigned>(g_ctrl.fault),
           g_snap.imu_ok ? 1u : 0u,
           static_cast<unsigned long>(g_ctrl.dropped_pkt_count),
           static_cast<unsigned long>(g_i2cOverrunCount),
           static_cast<unsigned>(g_snap.vbat_mv),
           static_cast<unsigned>(g_snap.tof_mm),
           g_snap.tof_valid ? 1u : 0u,
           static_cast<int>(g_snap.baro_alt_mm),
           g_snap.baro_ok ? 1u : 0u,
           static_cast<long>(g_baroFilter.press_pa + 0.5f),
           static_cast<int>(g_snap.flow_vx),
           static_cast<int>(g_snap.flow_vy),
           static_cast<unsigned>(g_snap.flow_quality),
           g_snap.flow_valid ? 1u : 0u,
           static_cast<unsigned long>(g_micoFrames),
           static_cast<unsigned long>(g_flowRxBytes),
           static_cast<int>(g_snap.ax_mg),
           static_cast<int>(g_snap.ay_mg),
           static_cast<int>(g_snap.az_mg),
           static_cast<int>(g_snap.gx_ddeg_s),
           static_cast<int>(g_snap.gy_ddeg_s),
           static_cast<int>(g_snap.gz_ddeg_s),
           rs, ra / 10, ra % 10,
           ps, pa / 10, pa % 10,
           static_cast<int>(g_snap.servo_l_ddeg),
           static_cast<int>(g_snap.servo_r_ddeg));
  Serial.print(line);
}

}  // namespace

void setup() {
  pinMode(kPinLedRed, OUTPUT);
  pinMode(kPinLedGreen, OUTPUT);
  pinMode(kPinLedBlue, OUTPUT);
  ledSet(true, false, false);

  // 1. Safe 400 Hz ESC PWM at 1000 us disarmed FIRST!
  escPwmInit();

  // 2. ADC1 for 6S VBAT sense on PC0
  analogReadResolution(12);
  pinMode(kPinVbatAdc, INPUT_ANALOG);

  // 3. SPI2 for BMI088 (deselect SPL06 CS first!)
  pinMode(kPinBaroCs, OUTPUT);
  digitalWrite(kPinBaroCs, HIGH);
  pinMode(kPinAccCs, OUTPUT);
  digitalWrite(kPinAccCs, HIGH);
  pinMode(kPinGyroCs, OUTPUT);
  digitalWrite(kPinGyroCs, HIGH);
  g_imuSpi.begin();
  imuInit();
  baroInit();
  g_inner.reset();

  // 4. UART4 (1 Mbps) -> BusLinker V3.0 (TTL) -> HX-08LCM (ID 21 / 22)
  g_hxSerial.begin(1000000);
  hxSyncWriteTorque(false);

  // 5. USART2 (115200) -> MicoAir MTF-02P
  g_flowSerial.begin(115200);

  // 6. USART1 (420000) -> ELRS/CRSF interlock receiver (enforced in release flight build)
  g_ctrl.allow_flight_modes = !kBenchOnlyNoRc;
  if (kEnableCrsfKill) {
    g_crsfSerial.begin(420000);
  }

  // 7. Rear USB-C CDC diagnostic serial
  Serial.begin(115200);

  // 8. Prime telemetry buffer & enable I2C1 slave (0x32)
  g_snap.interlock_closed = !kEnableCrsfKill;
  publishTelemetry();

  g_hostI2c.begin(wd::kI2cAddr, false, false);
  g_hostI2c.onReceive(onI2cReceive);
  g_hostI2c.onRequest(onI2cRequest);

  g_imuUs = micros();
  g_ctrlUs = g_imuUs;

  // 9. STM32 Independent Hardware Watchdog (250 ms)
  IWatchdog.begin(250000);
}

void loop() {
  const uint32_t now_ms = millis();
  const uint32_t now_us = micros();

  // 1. High-rate sensors: 1 kHz BMI088 + LPF/AHRS, 32 Hz SPL06 baro, continuous MTF-02P & CRSF, 50 Hz VBAT
  imuPoll1kHz(now_ms, now_us);
  baroPoll32Hz(now_ms);
  flowPoll(now_ms);
  crsfPoll(now_ms);
  vbatPoll(now_ms);

  const bool interlock_closed = kEnableCrsfKill ? g_crsf.allowArmed(now_ms) : true;
  g_snap.interlock_closed = interlock_closed;

  // 2. Process incoming host command frames from USB-C CDC (primary) and I2C1 (fallback)
  uint8_t cmd[wd::kCmdLenV3];
  uint8_t cmd_len = 0;
  bool have_i2c_cmd = false;
  noInterrupts();
  have_i2c_cmd = g_rxReady;
  cmd_len = g_rxLen;
  if (have_i2c_cmd) {
    for (size_t i = 0; i < wd::kCmdLenV3; ++i) cmd[i] = g_rxBuf[i];
  }
  g_rxReady = false;
  interrupts();

  if (have_i2c_cmd) {
    g_ctrl.receive(cmd, cmd_len, now_ms, interlock_closed, g_snap.imu_ok);
  }
  const bool have_usb_cmd = usbLinkPoll(now_ms, interlock_closed);
  const bool have_cmd = have_i2c_cmd || have_usb_cmd;

  // 3. Flight timeout and interlocks (always use fresh millis() so blocking ASCII commands never underflow elapsed!)
  const uint32_t post_ms = millis();
  g_ctrl.tick(post_ms, interlock_closed, g_snap.imu_ok);

  // 4. 400 Hz F405 real-time inner loop (rate damping + yaw spin-up FF + Failsafe leveling descent)
  const uint32_t ctrl_dt_us = now_us - g_ctrlUs;
  if (ctrl_dt_us >= 2500u || have_cmd) {
    // dt is always the true time since the previous inner-loop step (command-triggered steps included),
    // so filters inside the inner loop never integrate the same interval twice.
    const float dt_s = (ctrl_dt_us > 20000u) ? 0.0025f : (static_cast<float>(ctrl_dt_us) * 1e-6f);
    g_ctrlUs = now_us;
    g_actOut = g_inner.stepControl400Hz(g_ctrl, g_snap, post_ms, dt_s);
    if (g_actOut.failsafe_landed) g_ctrl.tick(post_ms, interlock_closed, g_snap.imu_ok, true);
    const bool bump_active =
        g_motorBumpUntilMs != 0u &&
        static_cast<int32_t>(g_motorBumpUntilMs - post_ms) > 0 &&
        interlock_closed &&
        (g_ctrl.phase == wd::Idle || g_ctrl.phase == wd::Locked ||
         (g_ctrl.phase == wd::Active && g_ctrl.mode == wd::BenchSafe &&
          g_ctrl.thr_l_pm == 0u && g_ctrl.thr_r_pm == 0u));
    if (bump_active) {
      escPwmWrite(g_motorBumpLPm, g_motorBumpRPm);
    } else {
      stopMotorBump();
      if (!g_ctrl.escEnabled()) {
        escPwmWrite(0, 0);
      } else {
        escPwmWrite(g_actOut.thr_l_pm, g_actOut.thr_r_pm);
      }
    }
  }

  // 5. Event-driven low-latency HX-08LCM servo drive (up to 100 Hz) + alternating readback
  servoStep(post_ms, interlock_closed, g_actOut.tilt_l_ddeg, g_actOut.tilt_r_ddeg);

  // 6. Publish 32-byte telemetry frame, update RGB LEDs & USB diag, kick 250 ms IWDG
  publishTelemetry();
  ledUpdate(now_ms);
  usbDiagPoll(now_ms);
  IWatchdog.reload();
}
