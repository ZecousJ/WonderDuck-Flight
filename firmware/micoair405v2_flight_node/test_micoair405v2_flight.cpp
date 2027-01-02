#if !defined(ARDUINO) && !defined(STM32F4xx)
#include <assert.h>
#include <initializer_list>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "bmi088_spi.h"
#include "crsf_kill.h"
#include "f405_inner_loop.h"
#include "hx_bus.h"
#include "micolink.h"
#include "protocol_v3.h"
#include "spl06_spi.h"

static void makeV3Cmd(uint8_t out[wd::kCmdLenV3], uint8_t seq, bool enable,
                      wd::Mode mode, uint16_t tl_pm, uint16_t tr_pm,
                      int16_t al_ddeg, int16_t ar_ddeg, bool idle_torque = false,
                      uint8_t cap_code = 0) {
  out[0] = wd::kCmdMagicV3;
  out[1] = seq;
  out[2] = static_cast<uint8_t>((enable ? 0x01u : 0u) |
                                ((static_cast<uint8_t>(mode) & 0x03u) << 1) |
                                (idle_torque ? 0x08u : 0u) |
                                ((cap_code & 0x0Fu) << 4));
  wd::write_u16_le(out + 3, tl_pm);
  wd::write_u16_le(out + 5, tr_pm);
  wd::write_i16_le(out + 7, al_ddeg);
  wd::write_i16_le(out + 9, ar_ddeg);
  out[11] = wd::crc8(out, 11);
}

static void testBmi088ScalingAndRotation() {
  assert(wd::bmi088::accelRawToMg(2731) == 1000);
  assert(wd::bmi088::accelRawToMg(-2731) == -1000);
  assert(wd::bmi088::gyroRawToDecidegS(1638) == 1000);
  int16_t bx = 0, by = 0, bz = 0;
  // Physical mount: top-up (+Z), USB-C rear (-X), board arrow right (-Y).
  // ArduPilot FRD = (-sy, -sx, -sz); body FLU = (-y_frd, -x_frd, -z_frd) = (+sx, +sy, +sz).
  // 1. Flat: FRD (0, 0, -1000) => raw (0, 0, +1000) -> FLU (0, 0, +1000)
  wd::bmi088::rotateSensorToBodyFlu(0, 0, 1000, bx, by, bz);
  assert(bx == 0 && by == 0 && bz == 1000);
  // 2. Robot nose (+X_flu = -Y_frd) raised 30 deg: FRD (0, -500, -866) => raw (+500, 0, +866) -> FLU (+500, 0, +866)
  wd::bmi088::rotateSensorToBodyFlu(500, 0, 866, bx, by, bz);
  assert(bx == 500 && by == 0 && bz == 866);
  // 3. Robot left (+Y_flu = -X_frd) raised 30 deg: FRD (-500, 0, -866) => raw (0, +500, +866) -> FLU (0, +500, +866)
  wd::bmi088::rotateSensorToBodyFlu(0, 500, 866, bx, by, bz);
  assert(bx == 0 && by == 500 && bz == 866);
  // 4. Gyro sign checks:
  //    Raising nose: wy_FLU < 0 => wx_FRD > 0 => raw sy < 0 -> by < 0
  //    Raising left: wx_FLU > 0 => wy_FRD < 0 => raw sx > 0 -> bx > 0
  wd::bmi088::rotateSensorToBodyFlu(300, -500, 1000, bx, by, bz);
  assert(bx == 300 && by == -500 && bz == 1000);
}

static void testHxBusEchoAndNoEcho() {
  uint8_t rx[8 + hx::kFeedbackFrame] = {};
  assert(hx::buildRead(rx, hx::kLeftId, hx::kRegTorqueEnable, hx::kFeedbackBytes) == 8);
  assert(rx[5] == 40 && rx[6] == 18);
  uint8_t *p = rx + 8;
  p[0] = p[1] = 0xff;
  p[2] = hx::kLeftId;
  p[3] = 20;
  p[5] = 1;
  p[21] = 0x03;
  p[22] = 0x08;
  auto checksum = [&]() {
    uint8_t sum = 0;
    for (size_t i = 2; i < 23; ++i) sum += p[i];
    p[23] = static_cast<uint8_t>(~sum);
  };
  checksum();
  hx::MotionFeedback feedback{};
  assert(hx::parseFeedback(p, hx::kFeedbackFrame, hx::kLeftId, feedback));
  assert(feedback.position == 2051 && feedback.torque == 1);
  assert(!hx::parseFeedback(rx, sizeof(rx) - 1, hx::kLeftId, feedback));
  assert(!hx::parseFeedback(rx, sizeof(rx), hx::kRightId, feedback));
  p[5] = 0;
  assert(!hx::parseFeedback(rx, sizeof(rx), hx::kLeftId, feedback));
  checksum();
  assert(hx::parseFeedback(rx, sizeof(rx), hx::kLeftId, feedback));
  assert(feedback.position == 2051 && feedback.torque == 0);
  p[4] = 0x04;
  checksum();
  assert(!hx::parseFeedback(p, hx::kFeedbackFrame, hx::kLeftId, feedback));
}

static void testFaultTolerantProtocolAndFailsafe() {
  wd::Controller c;
  wd::F405InnerLoop inner;
  wd::TelemetrySnapshot snap;
  snap.imu_ok = true;
  snap.interlock_closed = true;
  snap.vbat_mv = 23400;
  snap.tof_valid = true;
  snap.tof_mm = 800;

  uint8_t cmd[wd::kCmdLenV3];
  makeV3Cmd(cmd, 1, false, wd::Flight, 0, 0, 0, 0);
  c.receive(cmd, sizeof(cmd), 100, true, true);
  assert(c.phase == wd::Idle && c.mode == wd::Flight);

  uint8_t seq = 2;
  uint32_t t = 120;
  for (int i = 0; i <= 100; ++i) {
    makeV3Cmd(cmd, seq++, true, wd::Flight, 0, 0, 0, 0);
    c.receive(cmd, sizeof(cmd), t, true, true);
    t += 20;
  }
  assert(c.phase == wd::Active);

  // Send valid hover command
  makeV3Cmd(cmd, seq++, true, wd::Flight, 720, 720, 20, -20);
  c.receive(cmd, sizeof(cmd), t, true, true);
  assert(c.thr_l_pm == 720 && c.thr_r_pm == 720);
  inner.stepControl400Hz(c, snap, t, 0.0025f);

  // 1. Corrupt CRC packet (#16): MUST drop silently and keep holding 720 throttle (NO motor cut!)
  uint8_t bad[wd::kCmdLenV3];
  memcpy(bad, cmd, sizeof(bad));
  bad[11] ^= 0xFFu;
  c.receive(bad, sizeof(bad), t + 20, true, true);
  assert(c.phase == wd::Active && c.thr_l_pm == 720 && c.dropped_pkt_count == 1);

  // 2. Duplicate retry packet (#18): MUST be accepted silently without locking!
  c.receive(cmd, sizeof(cmd), t + 40, true, true);
  assert(c.phase == wd::Active && c.dup_seq_count == 1);

  // 3. Sliding window skipped seq (+3) (#17): MUST be accepted without locking!
  seq = static_cast<uint8_t>(seq + 2);
  makeV3Cmd(cmd, seq++, true, wd::Flight, 740, 740, 10, -10);
  c.receive(cmd, sizeof(cmd), t + 60, true, true);
  assert(c.phase == wd::Active && c.thr_l_pm == 740);
  inner.stepControl400Hz(c, snap, t + 60, 0.0025f);

  // 4. Host goes silent > 150 ms (#19 / #26): MUST enter Failsafe (NOT Locked!), keep motors spinning!
  const uint32_t t_fs = t + 60 + 160;
  c.tick(t_fs, true, true, false);
  assert(c.phase == wd::Failsafe && c.fault == wd::Timeout && c.escEnabled());

  // 5. F405 local 400 Hz Failsafe descent levels attitude and commands gentle descent thrust
  // Tilt local AHRS slightly (+10 deg roll) -> verify differential thrust opposes roll!
  for (int i = 0; i < 40; ++i) {
    inner.updateImu1kHz(1000, 0, 0, 0, 174, 985, 0.001f);
  }
  const wd::InnerLoopOutput fs_out = inner.stepControl400Hz(c, snap, t_fs + 20, 0.0025f);
  assert(!fs_out.failsafe_landed);
  assert(fs_out.thr_l_pm > 350 && fs_out.thr_r_pm > 350);
  assert(fs_out.thr_l_pm < fs_out.thr_r_pm);  // Positive roll -> left < right to roll back upright!

  // 6. Seamless mid-air host recovery from Failsafe (#20): NO 2-second zero-throttle re-arm!
  makeV3Cmd(cmd, seq++, true, wd::Flight, 750, 750, 0, 0);
  c.receive(cmd, sizeof(cmd), t_fs + 40, true, true);
  assert(c.phase == wd::Active && c.fault == wd::OK && c.thr_l_pm == 750);

  // 7. Re-enter Failsafe: 118 mm (~5 cm above floor) MUST NOT cut early; ~72 mm (feet on floor) for 100 ms cuts!
  const uint32_t t_fs2 = t_fs + 40 + 160;
  c.tick(t_fs2, true, true, false);
  assert(c.phase == wd::Failsafe);
  snap.tof_mm = 118;  // ~5 cm foot clearance: must keep descending, NOT cut motors!
  wd::InnerLoopOutput mid1 = inner.stepControl400Hz(c, snap, t_fs2 + 20, 0.0025f);
  wd::InnerLoopOutput mid2 = inner.stepControl400Hz(c, snap, t_fs2 + 280, 0.0025f);
  assert(!mid1.failsafe_landed && !mid2.failsafe_landed);
  assert(mid2.thr_l_pm > 300 && mid2.thr_r_pm > 300);

  // Single frozen 72 mm sample MUST NOT cut motors even after 110 ms (requires >= 4 fresh ToF frames!)
  snap.tof_mm = 72;
  ++snap.tof_seq;
  wd::InnerLoopOutput td1 = inner.stepControl400Hz(c, snap, t_fs2 + 300, 0.0025f);
  assert(!td1.failsafe_landed);
  wd::InnerLoopOutput td_frozen = inner.stepControl400Hz(c, snap, t_fs2 + 410, 0.0025f);
  assert(!td_frozen.failsafe_landed);  // Frozen single sample refused!
  // Restart the confirmation interval after a gap in the sensor stream.
  for (uint32_t ms = 430; ms < 530; ms += 20) {
    ++snap.tof_seq;
    assert(!inner.stepControl400Hz(c, snap, t_fs2 + ms, 0.0025f).failsafe_landed);
  }
  ++snap.tof_seq;
  const auto td2 = inner.stepControl400Hz(c, snap, t_fs2 + 530, 0.0025f);
  assert(td2.failsafe_landed && !td2.thr_l_pm && !td2.thr_r_pm);
  c.tick(t_fs2 + 530, true, true, td2.failsafe_landed);
  assert(c.phase == wd::Locked && !c.escEnabled());
}

static void armFlightActive(wd::Controller &c, uint8_t &seq, uint32_t &t) {
  uint8_t cmd[wd::kCmdLenV3];
  makeV3Cmd(cmd, seq++, false, wd::Flight, 0, 0, 0, 0);
  c.receive(cmd, sizeof(cmd), t, true, true);
  for (int i = 0; i <= 110; ++i) {
    t += 20;
    makeV3Cmd(cmd, seq++, true, wd::Flight, 0, 0, 0, 0);
    c.receive(cmd, sizeof(cmd), t, true, true);
  }
  assert(c.phase == wd::Active);
}

// N2: a host dropout while the ducts idle on the ground must cut, never spin up to a guessed hover.
static void testFailsafeGroundIdleCutsImmediately() {
  wd::Controller c;
  wd::F405InnerLoop inner;
  wd::TelemetrySnapshot snap;
  snap.imu_ok = true;
  snap.interlock_closed = true;
  snap.tof_valid = false;  // worst case: ToF below its minimum range, no touchdown detection
  uint8_t seq = 1;
  uint32_t t = 100;
  armFlightActive(c, seq, t);

  uint8_t cmd[wd::kCmdLenV3];
  t += 20;
  makeV3Cmd(cmd, seq++, true, wd::Flight, 200, 200, 0, 0);  // 20% ground idle
  c.receive(cmd, sizeof(cmd), t, true, true);
  inner.stepControl400Hz(c, snap, t, 0.0025f);

  const uint32_t t_fs = t + 160;
  c.tick(t_fs, true, true, false);
  assert(c.phase == wd::Failsafe);
  const wd::InnerLoopOutput out = inner.stepControl400Hz(c, snap, t_fs, 0.0025f);
  assert(out.failsafe_landed && out.thr_l_pm == 0 && out.thr_r_pm == 0);
  c.tick(t_fs, true, true, out.failsafe_landed);
  assert(c.phase == wd::Locked && !c.escEnabled());

  // Airborne dropout still descends under power, and never above the pre-dropout collective.
  wd::Controller c2;
  wd::F405InnerLoop inner2;
  seq = 1;
  t = 100;
  armFlightActive(c2, seq, t);
  t += 20;
  makeV3Cmd(cmd, seq++, true, wd::Flight, 800, 800, 0, 0);
  c2.receive(cmd, sizeof(cmd), t, true, true);
  inner2.stepControl400Hz(c2, snap, t, 0.0025f);
  c2.tick(t + 160, true, true, false);
  assert(c2.phase == wd::Failsafe);
  const wd::InnerLoopOutput air = inner2.stepControl400Hz(c2, snap, t + 160, 0.0025f);
  assert(!air.failsafe_landed);
  assert(air.thr_l_pm > 600 && air.thr_l_pm <= 800 && air.thr_r_pm > 600 && air.thr_r_pm <= 800);
}

static void testAirborneLowThrottleTimeout() {
  wd::Controller c;
  wd::F405InnerLoop inner;
  wd::TelemetrySnapshot snap;
  snap.vbat_mv = 25200;
  snap.tof_valid = true;
  snap.tof_mm = 957;
  uint8_t seq = 1;
  uint32_t t = 100;
  armFlightActive(c, seq, t);
  uint8_t cmd[wd::kCmdLenV3];
  makeV3Cmd(cmd, seq++, true, wd::Flight, 770, 770, 0, 0);
  c.receive(cmd, sizeof(cmd), t += 20, true, true);
  inner.stepControl400Hz(c, snap, t, 0.0025f);
  for (int attempt = 0; attempt < 2; ++attempt) {
    t += 20;
    makeV3Cmd(cmd, seq++, true, wd::Flight, 272, 309, 0, 0, false, 9);
    c.receive(cmd, sizeof(cmd), t, true, true);
    assert(c.phase == wd::Active);
    inner.stepControl400Hz(c, snap, t, 0.0025f);
    t += wd::kFailsafeTimeoutMs;
    c.tick(t, true, true);
    assert(c.phase == wd::Failsafe);
    const auto out = inner.stepControl400Hz(c, snap, t, 0.0025f);
    assert(!out.failsafe_landed && out.thr_l_pm > 0 && out.thr_r_pm > 0);
    assert(out.thr_l_pm == 650 && out.thr_r_pm == 650);
    snap.tof_valid = false;
  }

  // A zero-thrust touchdown command clears airborne history before a new idle period.
  t += 20;
  makeV3Cmd(cmd, seq++, true, wd::Flight, 0, 0, 0, 0);
  c.receive(cmd, sizeof(cmd), t, true, true);
  inner.stepControl400Hz(c, snap, t, 0.0025f);
  t += 20;
  makeV3Cmd(cmd, seq++, true, wd::Flight, 200, 200, 0, 0);
  c.receive(cmd, sizeof(cmd), t, true, true);
  inner.stepControl400Hz(c, snap, t, 0.0025f);
  c.tick(t + 150, true, true);
  assert(inner.stepControl400Hz(c, snap, t + 150, 0.0025f).failsafe_landed);
}

static void testFreshTouchdownWithSensorOffset() {
  wd::Controller c;
  wd::F405InnerLoop inner;
  wd::TelemetrySnapshot s;
  s.tof_valid = true;
  s.tof_mm = 600;
  c.phase = wd::Active;
  c.mode = wd::Flight;
  c.thr_l_pm = c.thr_r_pm = 770;
  inner.stepControl400Hz(c, s, 100, 0.0025f);
  c.tick(250, true, true);
  assert(c.phase == wd::Failsafe);
  auto sample = [&](uint32_t ms, uint16_t range) {
    ++s.tof_seq;
    s.tof_mm = range;
    return inner.stepControl400Hz(c, s, 250 + ms, 0.0025f);
  };
  assert(!sample(0, 600).failsafe_landed);
  for (int i = 0; i < 4; ++i) assert(!sample(20 + 20*i, 78).failsafe_landed);
  assert(!inner.stepControl400Hz(c, s, 370, 0.0025f).failsafe_landed);
  inner.az_g = 0.4f;
  assert(!sample(140, 78).failsafe_landed);
  inner.az_g = 1.0f;

  // With the nose raised 15 degrees the rear lens is low while the feet are still clear.
  inner.qy = -sinf(7.5f * inner.kDeg2Rad);
  inner.qw = cosf(7.5f * inner.kDeg2Rad);
  for (int i = 0; i < 7; ++i) assert(!sample(160 + 20*i, 84).failsafe_landed);
  inner.qy = 0.0f;
  inner.qw = 1.0f;

  // A descending return moving 30 mm in 100 ms is not stationary.
  for (int i = 0; i < 6; ++i) assert(!sample(300 + 20*i, 82 - 6*i).failsafe_landed);
  for (int i = 0; i < 5; ++i) assert(!sample(420 + 20*i, 68).failsafe_landed);
  const auto touchdown = sample(520, 68);
  assert(touchdown.failsafe_landed && !touchdown.thr_l_pm && !touchdown.thr_r_pm);
}

static void testFailsafeResyncAndTimeout() {
  wd::Controller c;
  uint8_t seq = 254;
  uint32_t t = 0;
  armFlightActive(c, seq, t);
  uint8_t cmd[wd::kCmdLenV3], tlm[wd::kTlmLenV3];
  makeV3Cmd(cmd, seq++, true, wd::Flight, 700, 700, 0, 0);
  c.receive(cmd, sizeof(cmd), t += 20, true, true);
  for (int i = 0; i < 16; ++i) {
    makeV3Cmd(cmd, seq++, true, wd::Flight, 700, 700, 0, 0);
    cmd[11] ^= 1;
    c.receive(cmd, sizeof(cmd), t += 20, true, true);
  }
  makeV3Cmd(cmd, seq++, true, wd::Flight, 700, 700, 0, 0);
  c.receive(cmd, sizeof(cmd), t += 20, true, true);
  assert(c.phase == wd::Failsafe);
  c.packTelemetry(tlm, wd::TelemetrySnapshot{});
  makeV3Cmd(cmd, tlm[2] + 1, true, wd::Flight, 710, 710, 0, 0);
  c.receive(cmd, sizeof(cmd), t += 20, true, true);
  assert(c.phase == wd::Active && c.thr_l_pm == 710);
  c.tick(t += wd::kFailsafeTimeoutMs, true, true);
  assert(c.phase == wd::Failsafe);
  c.tick(t + wd::kFailsafeMaxMs, true, true);
  assert(c.phase == wd::Locked && !c.escEnabled());
}
// N5: a collective step arriving on a very short command-triggered tick must not inject a yaw spike.
static void testYawFeedforwardNoSpikeOnShortTick() {
  wd::Controller c;
  wd::F405InnerLoop inner;
  wd::TelemetrySnapshot snap;
  snap.imu_ok = true;
  snap.interlock_closed = true;
  uint8_t seq = 1;
  uint32_t t = 100;
  armFlightActive(c, seq, t);

  uint8_t cmd[wd::kCmdLenV3];
  t += 20;
  makeV3Cmd(cmd, seq++, true, wd::Flight, 600, 600, 30, -30);
  c.receive(cmd, sizeof(cmd), t, true, true);
  for (int i = 0; i < 40; ++i) inner.stepControl400Hz(c, snap, t, 0.0025f);

  t += 20;
  makeV3Cmd(cmd, seq++, true, wd::Flight, 700, 700, 30, -30);  // +100 permille collective step
  c.receive(cmd, sizeof(cmd), t, true, true);
  const wd::InnerLoopOutput o = inner.stepControl400Hz(c, snap, t, 0.0003f);
  const int yaw_ddeg = (o.tilt_l_ddeg - o.tilt_r_ddeg) / 2;
  // Feedforward ships disabled; even when enabled the spool-model derivative is bounded and smooth.
  assert(wd::F405InnerLoop::kYawSpinupFfGain == 0.0f);
  assert(yaw_ddeg == 30);
}

static void testButterworthAntiAliasing1kHz() {
  wd::BiquadLpf lpf;
  lpf.configure(1000.0f, 35.0f);
  // Inject 250 Hz EDF rotor vibration (amplitude 1.0) -> must attenuate > 25 dB (< 0.06)
  float max_out = 0.0f;
  for (int i = 0; i < 400; ++i) {
    const float x = sinf(2.0f * 3.14159265f * 250.0f * (static_cast<float>(i) * 0.001f));
    const float y = lpf.step(x);
    if (i >= 200 && fabsf(y) > max_out) max_out = fabsf(y);
  }
  assert(max_out < 0.05f);
}

static void testCrsfKillSwitch() {
  wd::CrsfKillReceiver rx;
  uint8_t frame[26] = {0};
  frame[0] = 0xC8;
  frame[1] = 24;
  frame[2] = 0x16;
  auto send = [&](uint16_t ch5, uint32_t now_ms) {
    const uint32_t word = static_cast<uint32_t>(ch5) << 4;
    frame[8] = static_cast<uint8_t>(word);
    frame[9] = static_cast<uint8_t>(word >> 8);
    uint8_t crc = 0;
    for (int i = 2; i < 25; ++i) {
      crc ^= frame[i];
      for (int b = 0; b < 8; ++b)
        crc = (crc & 0x80u) ? static_cast<uint8_t>((crc << 1) ^ 0xD5u) : static_cast<uint8_t>(crc << 1);
    }
    frame[25] = crc;
    bool ok = false;
    for (uint8_t b : frame) ok = rx.feed(b, now_ms);
    assert(ok && rx.ch5Raw() == ch5);
  };
  send(1800, 1000);
  assert(rx.allowArmed(1500) && !rx.allowArmed(1501));
  send(1100, 1600);
  assert(rx.allowArmed(1600));
  send(1099, 1620);
  assert(!rx.allowArmed(1620));
}

static void testMicolinkParser() {
  wd::MicolinkParser p;
  wd::MicolinkSample s;
  uint8_t frame[27] = {0};
  frame[0] = 0xEF;
  frame[1] = 0x0F;
  frame[3] = 0x51;
  frame[4] = 1;
  frame[5] = 20;
  frame[10] = 0xA4;
  frame[11] = 0x01;
  frame[16] = 1;
  wd::write_i16_le(frame + 18, -15);
  wd::write_i16_le(frame + 20, 22);
  frame[22] = 180;
  frame[23] = 1;
  uint8_t sum = 0;
  for (size_t i = 0; i < 26; ++i) sum = static_cast<uint8_t>(sum + frame[i]);
  frame[26] = sum;
  bool parsed = false;
  for (size_t i = 0; i < sizeof(frame); ++i) parsed = p.feed(frame[i], 1000, s);
  assert(parsed && s.tofValid(1050) && s.distance_mm == 420 && s.flow_vel_x == -15 && s.flow_vel_y == 22);

  s.distance_mm = 19;
  assert(!s.tofValid(1050));
  s.distance_mm = 6000;
  assert(s.tofValid(1120) && !s.tofValid(1121));
  s.distance_mm = 6001;
  assert(!s.tofValid(1050));

  // Also test factory AUTO / MSP v2 ("$X<", 0x1F01 rangefinder + 0x1F02 optic flow) captured from real MTF-02P!
  wd::MicolinkParser pm;
  wd::MicolinkSample sm;
  const uint8_t msp_flow[] = {0x24, 0x58, 0x3C, 0x00, 0x02, 0x1F, 0x09, 0x00,
                              0x63, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x11};
  const uint8_t msp_range[] = {0x24, 0x58, 0x3C, 0x00, 0x01, 0x1F, 0x05, 0x00,
                               0xFF, 0x14, 0x00, 0x00, 0x00, 0xFF};
  bool got_flow = false, got_range = false;
  for (uint8_t b : msp_flow) got_flow |= pm.feed(b, 2000, sm);
  for (uint8_t b : msp_range) got_range |= pm.feed(b, 2001, sm);
  assert(got_flow && got_range);
  assert(sm.tofValid(2050) && sm.distance_mm == 20);
  assert(sm.flowValid(2050) && sm.flow_quality == 0x63 && sm.flow_vel_x == 0 && sm.flow_vel_y == 0);
}

static void testInnerLoopRespectsThrottleCeiling() {
  wd::Controller c;
  wd::F405InnerLoop inner;
  wd::TelemetrySnapshot snap;
  snap.imu_ok = true;
  snap.interlock_closed = true;
  uint8_t seq = 1;
  uint32_t t = 100;
  armFlightActive(c, seq, t);

  // Inject large roll rate (-4.0 rad/s -> +65 permille roll damping on left duct!)
  for (int i = 0; i < 60; ++i) {
    inner.updateImu1kHz(-2300, 0, 0, 0, 0, 1000, 0.001f);
  }
  uint8_t cmd[wd::kCmdLenV3];
  // 1. Default Flight cap = 950 permille: commanding 950/950 + roll disturbance MUST NOT exceed 950!
  t += 20;
  makeV3Cmd(cmd, seq++, true, wd::Flight, 950, 950, 0, 0, false, 0);
  c.receive(cmd, sizeof(cmd), t, true, true);
  const wd::InnerLoopOutput o95 = inner.stepControl400Hz(c, snap, t, 0.0025f);
  assert(o95.thr_l_pm <= 950 && o95.thr_r_pm <= 950);
  assert(o95.thr_l_pm > o95.thr_r_pm);  // Roll authority preserved by pulling right side down!

  // 2. Host dynamic cap_code = 11 -> 200 + 11*50 = 750 permille: MUST NEVER exceed 750!
  t += 20;
  makeV3Cmd(cmd, seq++, true, wd::Flight, 750, 750, 0, 0, false, 11);
  c.receive(cmd, sizeof(cmd), t, true, true);
  assert(c.effectiveThrottleCapPm() == 750);
  const wd::InnerLoopOutput o75 = inner.stepControl400Hz(c, snap, t, 0.0025f);
  assert(o75.thr_l_pm <= 750 && o75.thr_r_pm <= 750);
  assert(o75.thr_l_pm > o75.thr_r_pm);

  // 3. Bench-only build (allow_flight_modes=false) MUST reject Flight mode cleanly!
  wd::Controller cb;
  cb.allow_flight_modes = false;
  makeV3Cmd(cmd, 1, false, wd::Flight, 0, 0, 0, 0);
  cb.receive(cmd, sizeof(cmd), 100, true, true);
  assert(cb.phase == wd::Locked && cb.fault == wd::Range);
  makeV3Cmd(cmd, 2, false, wd::BenchSafe, 0, 0, 0, 0);
  cb.receive(cmd, sizeof(cmd), 120, true, true);
  assert(cb.phase == wd::Idle && cb.mode == wd::BenchSafe);

  makeV3Cmd(cmd, 3, false, wd::BenchCalib, 0, 0, 0, 0);
  cb.receive(cmd, sizeof(cmd), 140, true, true);
  assert(cb.phase == wd::Locked && cb.fault == wd::Range);

  // 4. Audit #8: Failsafe at 25.2 V after 950 pm climb MUST cap below hover (<=710 pm, no 1820 us climb!)
  wd::Controller cfs;
  wd::F405InnerLoop ifs;
  wd::TelemetrySnapshot sfs;
  sfs.imu_ok = true;
  sfs.interlock_closed = true;
  sfs.vbat_mv = 25200;
  uint8_t sq = 1;
  uint32_t tf = 100;
  armFlightActive(cfs, sq, tf);
  tf += 20;
  makeV3Cmd(cmd, sq++, true, wd::Flight, 950, 950, 0, 0);
  cfs.receive(cmd, sizeof(cmd), tf, true, true);
  ifs.stepControl400Hz(cfs, sfs, tf, 0.0025f);
  cfs.tick(tf + 160, true, true, false);
  assert(cfs.phase == wd::Failsafe);
  const wd::InnerLoopOutput ofs25 = ifs.stepControl400Hz(cfs, sfs, tf + 165, 0.0025f);
  assert(!ofs25.failsafe_landed && ofs25.thr_l_pm <= 710 && ofs25.thr_r_pm <= 710);
}

static void testBenchZeroAndTimeout() {
  uint8_t cmd[wd::kCmdLenV3], tlm[wd::kTlmLenV3];
  for (bool bench : {false, true}) {
    wd::Controller ctl;
    ctl.allow_flight_modes = !bench;
    ctl.packTelemetry(tlm, wd::TelemetrySnapshot{});
    assert(bool(tlm[3] & 0x80) == bench);
    for (int i=0; i<=105; ++i) {
      makeV3Cmd(cmd, i, i>0, wd::BenchSafe, 0, 0, 0, 0);
      ctl.receive(cmd, sizeof(cmd), i*20, true, true);
    }
    makeV3Cmd(cmd, 106, true, wd::BenchSafe, 0, 0, 100, -100);
    ctl.receive(cmd, sizeof(cmd), 2120, true, true);
    assert(ctl.phase == wd::Active && ctl.tilt_l_ddeg == 100 && ctl.tilt_r_ddeg == -100);
    makeV3Cmd(cmd, 107, true, wd::BenchSafe, 1, 0, 0, 0);
    ctl.receive(cmd, sizeof(cmd), 2140, true, true);
    assert(!ctl.escEnabled() && !ctl.thr_l_pm && !ctl.thr_r_pm);
  }
  wd::Controller ctl;
  uint8_t seq=0;
  uint32_t ms=100;
  armFlightActive(ctl,seq,ms);
  makeV3Cmd(cmd,seq,true,wd::Flight,700,700,0,0);
  for (int i=0; i<=8; ++i) ctl.receive(cmd,sizeof(cmd),ms+i*20,true,true);
  assert(ctl.phase == wd::Failsafe);
  wd::VoltageFilter adc;
  assert(adc.sample(22200)==22200 && adc.sample(21000)==22020);
}

static void testImpactNeedsDescentAndRest() {
  wd::F405InnerLoop imu;
  wd::TelemetrySnapshot s;
  wd::Controller c;
  c.phase=wd::Active;
  c.mode=wd::Flight;
  c.thr_l_pm=c.thr_r_pm=800;
  s.tof_valid=true;
  s.tof_mm=207;
  s.tof_seq=1;
  imu.stepControl400Hz(c,s,100,0.0025f);
  s.tof_valid=false;
  c.enterFailsafe(120,wd::Timeout);
  for (uint32_t ms=120;ms<500;ms+=5) {
    assert(!imu.stepControl400Hz(c,s,ms,.005f).failsafe_landed);
  }
  imu.az_g=.80f;
  for (uint32_t ms=500;ms<870;ms+=5) {
    assert(!imu.stepControl400Hz(c,s,ms,.005f).failsafe_landed);
  }
  imu.az_g=2.85f;
  for (uint32_t ms=870;ms<910;ms+=5) {
    assert(!imu.stepControl400Hz(c,s,ms,.005f).failsafe_landed);
  }
  imu.az_g=1;
  for (uint32_t ms=910;ms<960;ms+=5)
    assert(!imu.stepControl400Hz(c,s,ms,.005f).failsafe_landed);
  auto a=imu.stepControl400Hz(c,s,970,.015f);
  assert(a.failsafe_landed && !a.thr_l_pm && !a.thr_r_pm);
}

static void testUsbCdcFramingAndCoexistence() {
  wd::Controller c;
  wd::TelemetrySnapshot snap;
  snap.imu_ok = true;
  snap.interlock_closed = true;
  snap.vbat_mv = 23100;
  snap.tof_valid = true;
  snap.tof_mm = 320;
  snap.servo_l_ok = true;
  snap.servo_r_ok = true;
  snap.servo_l_ddeg = 12;
  snap.servo_r_ddeg = -14;

  wd::UsbStreamParser p;

  // 1. ASCII commands containing 'U' (0x55) MUST NEVER falsely trigger binary mode!
  const char *ascii1 = "BOOTDFU\r\nFLOWDUMP\nKILL\r\n";
  int ascii_hits = 0;
  for (size_t i = 0; ascii1[i] != '\0'; ++i) {
    const auto ev = p.feed(static_cast<uint8_t>(ascii1[i]), 100);
    assert(ev != wd::UsbEvent::CommandFrame && ev != wd::UsbEvent::TelemetryPoll);
    if (ev == wd::UsbEvent::AsciiLine) {
      ++ascii_hits;
      if (ascii_hits == 1) assert(strcmp(p.ascii_buf, "BOOTDFU") == 0);
      if (ascii_hits == 2) assert(strcmp(p.ascii_buf, "FLOWDUMP") == 0);
      if (ascii_hits == 3) assert(strcmp(p.ascii_buf, "KILL") == 0);
    }
  }
  assert(ascii_hits == 3);

  // 2. Stray 0xAA before ASCII KILL\n MUST NOT swallow KILL!
  assert(p.feed(0xAA, 120) == wd::UsbEvent::None);
  const char *kill_after_aa = "KILL\n";
  bool saw_kill = false;
  for (size_t i = 0; kill_after_aa[i] != '\0'; ++i) {
    if (p.feed(static_cast<uint8_t>(kill_after_aa[i]), 121) == wd::UsbEvent::AsciiLine) {
      assert(strcmp(p.ascii_buf, "KILL") == 0);
      saw_kill = true;
    }
  }
  assert(saw_kill);

  // 3. Framed v3 command [0xAA, 0x55] + 12B followed immediately by poll [0xAA, 0x55, 0xD3, 0x5A]
  uint8_t burst[1 + wd::kUsbCmdFrameLen + wd::kUsbPollFrameLen];
  burst[0] = 0xAA;  // repeated sync prefix resynchronization test
  burst[1] = wd::kUsbSync0;
  burst[2] = wd::kUsbSync1;
  makeV3Cmd(burst + 3, 7, false, wd::BenchSafe, 0, 0, 0, 0, true, 0);
  burst[15] = wd::kUsbSync0;
  burst[16] = wd::kUsbSync1;
  burst[17] = wd::kUsbPollMagic;
  burst[18] = wd::kUsbPollTag;

  bool got_cmd = false, got_poll = false;
  uint8_t usb_tlm[wd::kUsbTlmFrameLen] = {0};
  for (size_t i = 0; i < sizeof(burst); ++i) {
    const auto ev = p.feed(burst[i], 200);
    if (ev == wd::UsbEvent::CommandFrame) {
      got_cmd = true;
      assert(p.cmd_len == wd::kCmdLenV3);
      c.receive(p.cmd_buf, p.cmd_len, 200, true, true);
      assert(c.phase == wd::Idle && c.mode == wd::BenchSafe && c.seq == 7);
    } else if (ev == wd::UsbEvent::TelemetryPoll) {
      got_poll = true;
      c.packUsbTelemetry(usb_tlm, snap);
    }
  }
  assert(got_cmd && got_poll);
  assert(usb_tlm[0] == wd::kUsbSync0 && usb_tlm[1] == wd::kUsbSync1);
  assert(usb_tlm[2] == wd::kTlmMagic && usb_tlm[3] == wd::kProtoVersion && usb_tlm[4] == 7);
  assert(wd::crc8(usb_tlm + 2, wd::kTlmLenV3 - 1) == usb_tlm[wd::kUsbTlmFrameLen - 1]);

  // 4. Truncated binary frame times out cleanly after kUsbFrameTimeoutMs and accepts next ASCII KILL
  assert(p.feed(wd::kUsbSync0, 300) == wd::UsbEvent::None);
  assert(p.feed(wd::kUsbSync1, 300) == wd::UsbEvent::None);
  assert(p.feed(wd::kCmdMagicV3, 300) == wd::UsbEvent::None);
  assert(p.feed(0x01, 301) == wd::UsbEvent::None);
  bool saw_kill2 = false;
  for (size_t i = 0; kill_after_aa[i] != '\0'; ++i) {
    if (p.feed(static_cast<uint8_t>(kill_after_aa[i]), 350) == wd::UsbEvent::AsciiLine) {
      assert(strcmp(p.ascii_buf, "KILL") == 0);
      saw_kill2 = true;
    }
  }
  assert(saw_kill2);
}

static void testSpl06BaroAndUsbV4Telemetry() {
  // 1. SPL06 sign-extension & compensation math
  assert(wd::spl06::signExtend(0xFFFu, 12) == -1);
  assert(wd::spl06::signExtend(0x800u, 12) == -2048);
  assert(wd::spl06::signExtend(0xFFFFFu, 20) == -1);
  assert(wd::spl06::signExtend(0xFFFFFFu, 24) == -1);

  wd::spl06::Calib cal;
  cal.c0 = 200;
  cal.c1 = -250;
  cal.c00 = 80000;
  cal.c10 = -60000;
  cal.c01 = -2000;
  cal.c11 = 1000;
  cal.c20 = -10000;
  cal.c21 = 0;
  cal.c30 = 0;
  cal.valid = true;

  // Raw pressure = -0.35 * 7864320 (~101 kPa), temp = 0.0
  const int32_t rp = -2752512;
  const uint8_t raw6[6] = {
      static_cast<uint8_t>((rp >> 16) & 0xFF),
      static_cast<uint8_t>((rp >> 8) & 0xFF),
      static_cast<uint8_t>(rp & 0xFF),
      0, 0, 0,
  };
  float p0 = 0.0f, t0 = 0.0f;
  cal.compensate(raw6, p0, t0);
  assert(p0 > 95000.0f && p0 < 105000.0f && fabsf(t0 - 100.0f) < 0.1f);

  // 2. AltitudeFilter: 16 baseline samples at 101325 Pa -> drop ~12.0 Pa (~+1.00 m climb)
  wd::spl06::AltitudeFilter filt;
  for (int i = 0; i < 16; ++i) assert(filt.update(101325.0f, 25.0f));
  assert(filt.ready && filt.altMm() == 0);
  for (int i = 0; i < 40; ++i) assert(filt.update(101313.0f, 25.0f));
  assert(filt.altMm() > 900 && filt.altMm() < 1100);
  assert(!filt.update(5000.0f, 25.0f));  // Reject out-of-range pressure spike

  // 3. USB v4 poll + 36-byte framed telemetry carrying baro_alt_mm & baro_ok
  wd::UsbStreamParser p;
  const uint8_t poll_v4[4] = {wd::kUsbSync0, wd::kUsbSync1, wd::kUsbPollMagicV4, wd::kUsbPollTag};
  wd::UsbEvent last = wd::UsbEvent::None;
  for (uint8_t b : poll_v4) last = p.feed(b, 500);
  assert(last == wd::UsbEvent::TelemetryPollV4);

  wd::Controller c;
  wd::TelemetrySnapshot s;
  s.imu_ok = true;
  s.baro_ok = true;
  s.baro_alt_mm = 1234;
  uint8_t frame[wd::kUsbTlmFrameLenV4] = {0};
  c.packUsbTelemetryV4(frame, s);
  assert(frame[0] == wd::kUsbSync0 && frame[1] == wd::kUsbSync1);
  assert(frame[2] == wd::kTlmMagicV4 && frame[3] == wd::kProtoVersionV4);
  assert(wd::read_i16_le(frame + 2 + 31) == 1234);
  assert((frame[2 + 33] & 0x01u) == 0x01u);
  assert(wd::crc8(frame + 2, wd::kTlmLenV4 - 1) == frame[wd::kUsbTlmFrameLenV4 - 1]);

  // 4. Broadcast SYNC_WRITE (0xFE, 0x83) for dual servos
  uint8_t sw[32] = {0};
  const uint8_t dl[7] = {0, 0x00, 0x08, 0, 0, 0, 0};
  const uint8_t dr[7] = {0, 0x10, 0x08, 0, 0, 0, 0};
  const size_t sw_len = hx::buildSyncWrite2(sw, hx::kRegAccel, hx::kLeftId, dl, hx::kRightId, dr, 7);
  assert(sw_len == 24 && sw[0] == 0xFF && sw[1] == 0xFF && sw[2] == 0xFE && sw[3] == 20 && sw[4] == 0x83);
  unsigned sum = 0;
  for (size_t i = 2; i < sw_len; ++i) sum += sw[i];
  assert((sum & 0xFFu) == 0xFFu);
}

// Failsafe pitch must settle with the late HX-08LCM pods (dead time + 30 ms lag) and carry the CG trim.
static void testFailsafePitchStableWithServoDelay() {
  for (int delay_ms : {20, 50, 60}) {
    wd::Controller c;
    wd::F405InnerLoop loop;
    wd::TelemetrySnapshot s;
    s.imu_ok = s.tof_valid = true;
    s.vbat_mv = 21500;
    s.tof_mm = 600;
    c.phase = wd::Active;
    c.mode = wd::Flight;
    c.thr_l_pm = c.thr_r_pm = 700;
    c.tilt_l_ddeg = c.tilt_r_ddeg = -20;
    uint32_t us = 1000000;
    for (int i = 0; i < 1600; ++i, us += 2500) loop.stepControl400Hz(c, s, us / 1000, 0.0025f);

    const float trim = -20.0f / wd::F405InnerLoop::kRad2Ddeg;
    float pitch = 0.0f, rate = 0.5f, tilt = trim, peak = 0.0f, late = 0.0f;
    float line[64];
    const int n = delay_ms * 2 / 5;
    for (float &x : line) x = trim;
    c.phase = wd::Failsafe;
    c.failsafe_since_ms = us / 1000;
    for (int i = 0; i < 1200; ++i, us += 2500) {
      loop.qw = cosf(0.5f * pitch);
      loop.qy = sinf(0.5f * pitch);
      loop.gy_rad_s = rate;
      const wd::InnerLoopOutput o = loop.stepControl400Hz(c, s, us / 1000, 0.0025f);
      assert(!o.failsafe_landed);
      const float cmd = line[i % n];
      line[i % n] = 0.5f * (o.tilt_l_ddeg + o.tilt_r_ddeg) / wd::F405InnerLoop::kRad2Ddeg;
      tilt += (cmd - tilt) * 0.0025f / 0.030f;
      rate += 142.0f * (tilt - trim) * 0.0025f;  // m*g*h/Iyy
      pitch += rate * 0.0025f;
      peak = fmaxf(peak, fabsf(pitch));
      if (i > 800) late = fmaxf(late, fabsf(pitch + trim));
    }
    assert(peak < 0.20f && late < 0.02f);
  }
}

int main() {
  testFailsafePitchStableWithServoDelay();
  testSpl06BaroAndUsbV4Telemetry();
  testUsbCdcFramingAndCoexistence();
  testBenchZeroAndTimeout();
  testImpactNeedsDescentAndRest();
  testBmi088ScalingAndRotation();
  testHxBusEchoAndNoEcho();
  testFaultTolerantProtocolAndFailsafe();
  testFailsafeGroundIdleCutsImmediately();
  testAirborneLowThrottleTimeout();
  testFreshTouchdownWithSensorOffset();
  testFailsafeResyncAndTimeout();
  testYawFeedforwardNoSpikeOnShortTick();
  testInnerLoopRespectsThrottleCeiling();
  testButterworthAntiAliasing1kHz();
  testCrsfKillSwitch();
  testMicolinkParser();
  printf("ALL MicoAir405v2 v3.1 fault-tolerant + 400Hz inner-loop C++ tests PASSED!\n");
  return 0;
}
#endif  // !ARDUINO && !STM32F4xx
