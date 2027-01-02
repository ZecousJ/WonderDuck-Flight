#pragma once
#include <math.h>
#include <stdint.h>

#include "protocol_v3.h"

namespace wd {

// 2nd-order Butterworth low-pass biquad filter (direct form II transposed).
// Attenuates EDF vibration before 400 Hz control and 50 Hz telemetry.
struct BiquadLpf {
  float b0 = 1.0f, b1 = 0.0f, b2 = 0.0f, a1 = 0.0f, a2 = 0.0f;
  float z1 = 0.0f, z2 = 0.0f;
  bool initialized = false;

  void configure(float fs_hz, float fc_hz) {
    const float k = tanf(3.14159265f * fc_hz / fs_hz);
    const float k2 = k * k;
    const float norm = 1.0f / (1.0f + 1.41421356f * k + k2);
    b0 = k2 * norm;
    b1 = 2.0f * b0;
    b2 = b0;
    a1 = 2.0f * (k2 - 1.0f) * norm;
    a2 = (1.0f - 1.41421356f * k + k2) * norm;
    reset(0.0f);
  }

  void reset(float x0 = 0.0f) {
    z1 = x0 * (1.0f - b0);
    z2 = x0 * (b2 - a2);
    initialized = true;
  }

  float step(float x) {
    if (!initialized) reset(x);
    const float y = b0 * x + z1;
    z1 = b1 * x - a1 * y + z2;
    z2 = b2 * x - a2 * y;
    return y;
  }
};

struct InnerLoopOutput {
  uint16_t thr_l_pm = 0;
  uint16_t thr_r_pm = 0;
  int16_t tilt_l_ddeg = 0;
  int16_t tilt_r_ddeg = 0;
  bool failsafe_landed = false;
};

// Local attitude estimation, rate damping and host-loss descent.
class F405InnerLoop {
 public:
  static constexpr float kImuFsHz = 1000.0f;
  static constexpr float kGyroCutoffHz = 35.0f;
  static constexpr float kAccCutoffHz = 20.0f;
  static constexpr float kDeg2Rad = 0.01745329252f;
  static constexpr float kRad2Ddeg = 572.957795f;

  // Same trunk frame, HOME stance and ground tolerances as the RK3566 estimator.
  static constexpr float kSensorXmm = -85.6f;
  static constexpr float kSensorZmm = -43.5f;
  static constexpr float kTrunkToSoleMm = 111.848f;
  static constexpr float kGroundHeightMm = kTrunkToSoleMm + 15.0f;
  static constexpr float kGroundSpeedMmPerMs = 0.16f;
  static constexpr float kGroundIdlePm = 350.0f;
  static constexpr uint32_t kTouchdownSpanMs = 100;
  static constexpr uint32_t kMaxTofGapMs = 50;  // 50 Hz, one missed frame plus timing jitter.

  // Spin-up yaw feedforward. Disabled for the CW/CCW pair:
  // spin both ducts up together on a yaw-free stand and check the body yaw direction against the
  // differential tilt this term would add. Candidate magnitude: 0.012 ddeg per permille/s.
  static constexpr float kYawSpinupFfGain = 0.0f;
  static constexpr float kSpoolTauS = 0.06f;  // first-order EDF spool model used for the FF derivative

  // Failsafe attitude gains, output in ddeg of tilt. The HX-08LCM pods answer 50-90 ms late, so the
  // crossover has to stay near 12 rad/s; the previous 650/130 pitch PD crossed at ~34 rad/s and diverged.
  static constexpr float kFsPitchKp = 170.0f;  // per rad
  static constexpr float kFsPitchKd = 45.0f;   // per rad/s
  static constexpr float kFsYawKd = 24.0f;     // per rad/s
  // With the softer stiffness the CG offset is carried by the host's recent mean tilt, not by pitch error.
  static constexpr float kFsTrimTauS = 0.8f;
  static constexpr float kFsTrimMaxDdeg = 60.0f;

  // Filtered IMU state in body FLU frame
  float gx_rad_s = 0.0f, gy_rad_s = 0.0f, gz_rad_s = 0.0f;
  float ax_g = 0.0f, ay_g = 0.0f, az_g = 1.0f;

  // Local Mahony AHRS quaternion [w, x, y, z] (body -> world FLU)
  float qw = 1.0f, qx = 0.0f, qy = 0.0f, qz = 0.0f;

  F405InnerLoop() { reset(); }

  void reset() {
    for (int i = 0; i < 3; ++i) {
      gyro_lpf_[i].configure(kImuFsHz, kGyroCutoffHz);
      acc_lpf_[i].configure(kImuFsHz, kAccCutoffHz);
    }
    acc_lpf_[2].reset(1.0f);
    gx_rad_s = gy_rad_s = gz_rad_s = 0.0f;
    ax_g = ay_g = 0.0f;
    az_g = 1.0f;
    qw = 1.0f;
    qx = qy = qz = 0.0f;
    prev_col_pm_ = 0.0f;
    spool_col_pm_ = 0.0f;
    fs_col_start_pm_ = 0.0f;
    pitch_trim_ddeg_ = 0.0f;
    fs_active_ = false;
    airborne_ = false;
    airborne_col_pm_ = 0.0f;
    touchdown_samples_ = 0;
    last_tof_seq_ = 0;
    ground_ = {};
    resetTelemetryAccum();
  }

  // Feed one raw FLU IMU sample at 1 kHz (decideg/s and mg).
  void updateImu1kHz(int16_t gx_dd, int16_t gy_dd, int16_t gz_dd,
                     int16_t ax_mg, int16_t ay_mg, int16_t az_mg, float dt_s) {
    const float gx = gyro_lpf_[0].step(static_cast<float>(gx_dd) * 0.1f * kDeg2Rad);
    const float gy = gyro_lpf_[1].step(static_cast<float>(gy_dd) * 0.1f * kDeg2Rad);
    const float gz = gyro_lpf_[2].step(static_cast<float>(gz_dd) * 0.1f * kDeg2Rad);

    const float ax = acc_lpf_[0].step(static_cast<float>(ax_mg) * 1e-3f);
    const float ay = acc_lpf_[1].step(static_cast<float>(ay_mg) * 1e-3f);
    const float az = acc_lpf_[2].step(static_cast<float>(az_mg) * 1e-3f);

    gx_rad_s = gx;
    gy_rad_s = gy;
    gz_rad_s = gz;
    ax_g = ax;
    ay_g = ay;
    az_g = az;

    // Accumulate filtered samples for anti-aliased 50 Hz telemetry export
    tlm_gx_sum_ += gx * kRad2Ddeg;
    tlm_gy_sum_ += gy * kRad2Ddeg;
    tlm_gz_sum_ += gz * kRad2Ddeg;
    tlm_ax_sum_ += ax * 1000.0f;
    tlm_ay_sum_ += ay * 1000.0f;
    tlm_az_sum_ += az * 1000.0f;
    ++tlm_count_;

    // Local Mahony AHRS with smooth Gaussian |a|-1g weight decay (immune to thrust/vibration)
    const float a_norm = sqrtf(ax * ax + ay * ay + az * az);
    float wx = gx, wy = gy, wz = gz;
    if (a_norm > 0.25f) {
      const float err_g = a_norm - 1.0f;
      // w_acc = 1.0 at 1.0g, drops to ~0.37 at +/-0.20g, ~0.02 at +/-0.40g
      const float w_acc = expf(-(err_g * err_g) / (0.20f * 0.20f));
      if (w_acc > 0.01f) {
        const float inv_n = 1.0f / a_norm;
        const float au_x = ax * inv_n;
        const float au_y = ay * inv_n;
        const float au_z = az * inv_n;
        // Expected +Z_world in body frame = 3rd row of R^T = [r20, r21, r22]
        const float up_x = 2.0f * (qx * qz - qw * qy);
        const float up_y = 2.0f * (qy * qz + qw * qx);
        const float up_z = 1.0f - 2.0f * (qx * qx + qy * qy);
        // Use fast gravity alignment on the ground, but gentle gain airborne so tilted-duct
        // horizontal specific force cannot inject phantom pitch/roll bias before Failsafe.
        const float kp = (prev_col_pm_ > 150.0f ? 0.30f : 1.50f) * w_acc;
        wx += kp * (au_y * up_z - au_z * up_y);
        wy += kp * (au_z * up_x - au_x * up_z);
        wz += kp * (au_x * up_y - au_y * up_x);
      }
    }

    // Quaternion kinematics integration
    const float half_dt = 0.5f * dt_s;
    const float dw = (-qx * wx - qy * wy - qz * wz) * half_dt;
    const float dx = ( qw * wx + qy * wz - qz * wy) * half_dt;
    const float dy = ( qw * wy - qx * wz + qz * wx) * half_dt;
    const float dz = ( qw * wz + qx * wy - qy * wx) * half_dt;
    qw += dw;
    qx += dx;
    qy += dy;
    qz += dz;
    const float qn = sqrtf(qw * qw + qx * qx + qy * qy + qz * qz);
    if (qn > 1e-6f) {
      const float inv = 1.0f / qn;
      qw *= inv;
      qx *= inv;
      qy *= inv;
      qz *= inv;
    } else {
      qw = 1.0f;
      qx = qy = qz = 0.0f;
    }
  }

  // Export decimated, anti-aliased IMU averages into telemetry snapshot and reset window.
  void flushTelemetryAverages(TelemetrySnapshot &snap) {
    if (tlm_count_ == 0) return;
    const float inv = 1.0f / static_cast<float>(tlm_count_);
    snap.gx_ddeg_s = clampI16(tlm_gx_sum_ * inv);
    snap.gy_ddeg_s = clampI16(tlm_gy_sum_ * inv);
    snap.gz_ddeg_s = clampI16(tlm_gz_sum_ * inv);
    snap.ax_mg = clampI16(tlm_ax_sum_ * inv);
    snap.ay_mg = clampI16(tlm_ay_sum_ * inv);
    snap.az_mg = clampI16(tlm_az_sum_ * inv);
    resetTelemetryAccum();
  }

  // Extract body roll and pitch errors (rad) relative to world upright (+Z).
  void getRollPitch(float &roll_rad, float &pitch_rad, float &up_z) const {
    const float r20 = 2.0f * (qx * qz - qw * qy);
    const float r21 = 2.0f * (qy * qz + qw * qx);
    const float r22 = 1.0f - 2.0f * (qx * qx + qy * qy);
    up_z = r22;
    const float denom = r22 > 0.15f ? r22 : 0.15f;
    roll_rad = atan2f(r21, denom);
    pitch_rad = atan2f(-r20, denom);
  }

  // Compute 400 Hz actuator commands from host Controller setpoint + onboard IMU/ToF state.
  InnerLoopOutput stepControl400Hz(const Controller &ctrl, const TelemetrySnapshot &snap,
                                   uint32_t now_ms, float dt_s) {
    InnerLoopOutput out;
    if (!ctrl.escEnabled()) {
      ground_ = {};
      fs_active_ = false;
      airborne_ = false;
      airborne_col_pm_ = 0.0f;
      prev_col_pm_ = 0.0f;
      spool_col_pm_ = 0.0f;
      pitch_trim_ddeg_ = 0.0f;
      return out;
    }

    // BenchSafe / BenchCalib / Arming: pass host setpoints through cleanly with zero closed-loop interference.
    if (ctrl.phase == Arming || ctrl.mode != Flight) {
      fs_active_ = false;
      airborne_ = false;
      airborne_col_pm_ = 0.0f;
      out.thr_l_pm = ctrl.thr_l_pm;
      out.thr_r_pm = ctrl.thr_r_pm;
      out.tilt_l_ddeg = ctrl.tilt_l_ddeg;
      out.tilt_r_ddeg = ctrl.tilt_r_ddeg;
      prev_col_pm_ = 0.5f * static_cast<float>(out.thr_l_pm + out.thr_r_pm);
      spool_col_pm_ = prev_col_pm_;
      return out;
    }

    const Limits lim = ctrl.activeLimits();
    const uint16_t cap_pm = ctrl.effectiveThrottleCapPm();

    const float up_z = 1.0f - 2.0f * (qx * qx + qy * qy);
    const float up_x = 2.0f * (qx * qz - qw * qy);
    const bool have_height = snap.tof_valid && up_z > 0.72f;
    const float trunk_mm = (snap.tof_mm - kSensorZmm) * up_z - kSensorXmm * up_x;
    const bool above_ground = have_height && trunk_mm > kGroundHeightMm;
    const float up_y = 2.0f * (qy * qz + qw * qx);
    const float vertical_accel = 9.81f * (ax_g * up_x + ay_g * up_y + az_g * up_z - 1.0f);
    if (ctrl.phase == Active && !ctrl.thr_l_pm && !ctrl.thr_r_pm) ground_ = {};
    ground_.update(snap, have_height, trunk_mm, vertical_accel, up_z, now_ms, dt_s);

    if (ctrl.phase == Active) {
      fs_active_ = false;
      const float col_cmd = 0.5f * static_cast<float>(ctrl.thr_l_pm + ctrl.thr_r_pm);
      // The host sets both ducts to zero on landing. Positive low thrust is also
      // a normal AutoLand command in midair, including during a ToF dropout.
      airborne_ = col_cmd > 0.0f && (airborne_ || above_ground);
      if (!airborne_) airborne_col_pm_ = 0.0f;
      else if (above_ground && col_cmd >= kGroundIdlePm) airborne_col_pm_ = col_cmd;
      const float diff_cmd = 0.5f * static_cast<float>(ctrl.thr_l_pm - ctrl.thr_r_pm);
      const float pt_cmd = 0.5f * static_cast<float>(ctrl.tilt_l_ddeg + ctrl.tilt_r_ddeg);
      const float yt_cmd = 0.5f * static_cast<float>(ctrl.tilt_l_ddeg - ctrl.tilt_r_ddeg);

      // Equilibrium tilt for Failsafe. Learn only in confirmed free flight, outside large manoeuvres.
      if (!airborne_) {
        pitch_trim_ddeg_ = 0.0f;
      } else if (above_ground) {
        pitch_trim_ddeg_ += (1.0f - expf(-(dt_s > 0.0f ? dt_s : 0.0f) / kFsTrimTauS)) *
                            (clampF(pt_cmd, -kFsTrimMaxDdeg, kFsTrimMaxDdeg) - pitch_trim_ddeg_);
      }

      // Fast 400 Hz rate-damping inner stabilizer ONLY when ducts are producing meaningful lift (>15%).
      // Bounded authority so it augments (never fights) the 50 Hz RL/LQR outer loop, including flips!
      float diff_damp = 0.0f;
      float pt_damp = 0.0f;
      float yt_ff = 0.0f;
      if (col_cmd > 150.0f) {
        // Only damp moderate roll/pitch perturbations; smoothly fade out during intentional high-rate backflips (|gy|>3 rad/s)
        const float flip_fade = (fabsf(gy_rad_s) > 3.0f) ? 0.0f : 1.0f;
        diff_damp = clampF(-18.0f * gx_rad_s, -65.0f, 65.0f) * flip_fade;
        pt_damp = clampF(-42.0f * gy_rad_s, -80.0f, 80.0f) * flip_fade;
      }
      // Spool model: the rotor follows the 50 Hz collective staircase with a first-order lag, so its
      // acceleration is (cmd - spool) / tau. Unlike differentiating the raw command, this stays finite
      // and smooth no matter how short dt is (command-triggered ticks can be a few hundred microseconds).
      const float alpha = 1.0f - expf(-(dt_s > 0.0f ? dt_s : 0.0f) / kSpoolTauS);
      spool_col_pm_ += alpha * (col_cmd - spool_col_pm_);
      if (col_cmd > 150.0f) {
        const float spool_rate_pm_s = (col_cmd - spool_col_pm_) / kSpoolTauS;
        yt_ff = clampF(kYawSpinupFfGain * spool_rate_pm_s, -25.0f, 25.0f);
      }
      prev_col_pm_ = col_cmd;

      const float max_diff = clampF(0.5f * static_cast<float>(cap_pm), 0.0f, 480.0f);
      const float diff = clampF(diff_cmd + diff_damp, -max_diff, max_diff);
      const float col = clampF(col_cmd, fabsf(diff), static_cast<float>(cap_pm) - fabsf(diff));
      const float pt = clampF(pt_cmd + pt_damp, -static_cast<float>(lim.max_tilt_ddeg), static_cast<float>(lim.max_tilt_ddeg));
      const float yt = clampF(yt_cmd + yt_ff, -static_cast<float>(lim.max_tilt_ddeg), static_cast<float>(lim.max_tilt_ddeg));

      out.thr_l_pm = clampU16(col + diff, cap_pm);
      out.thr_r_pm = clampU16(col - diff, cap_pm);
      out.tilt_l_ddeg = clampTilt(pt + yt, lim.max_tilt_ddeg);
      out.tilt_r_ddeg = clampTilt(pt - yt, lim.max_tilt_ddeg);
      return out;
    }

    if (!fs_active_) {
      fs_active_ = true;
      touchdown_samples_ = 0;
      last_tof_seq_ = snap.tof_seq;
      airborne_ = airborne_ || above_ground;
      // The voltage-based collective is a descent estimate, bounded by the host cap.
      const float vbat_v = (snap.vbat_mv >= 12000u)
                               ? clampF(static_cast<float>(snap.vbat_mv) * 0.001f, 19.5f, 25.5f)
                               : 25.2f;
      const float vbat_descent_cap = clampF(710.0f * (25.2f / vbat_v), 680.0f, 835.0f);
      const float max_fs_col = (vbat_descent_cap < static_cast<float>(cap_pm))
                                   ? vbat_descent_cap
                                   : static_cast<float>(cap_pm);
      const bool clear_of_ground = airborne_ && (!have_height || above_ground);
      // Recover from the low-power AutoLand segment only up to a collective
      // previously commanded with confirmed clearance, never from ground idle.
      float col = prev_col_pm_ * 0.90f;
      if (clear_of_ground && airborne_col_pm_ > col) col = airborne_col_pm_;
      fs_col_start_pm_ = clampF(col, 0.0f, max_fs_col);
    }
    if (prev_col_pm_ == 0.0f || (!airborne_ && prev_col_pm_ < kGroundIdlePm)) {
      out.failsafe_landed = true;
      return out;
    }

    const uint32_t fs_elapsed = now_ms - ctrl.failsafe_since_ms;
    float roll, pitch, vertical;
    getRollPitch(roll, pitch, vertical);
    if (!snap.tof_valid && airborne_ && ground_.settled()) {
      out.failsafe_landed = true;
      return out;
    }
    const bool near_floor = have_height && !above_ground && az_g > 0.60f;
    if (!near_floor) touchdown_samples_ = 0;
    if (snap.tof_seq != last_tof_seq_) {
      last_tof_seq_ = snap.tof_seq;
      if (near_floor && confirmGround(trunk_mm, now_ms)) {
        out.failsafe_landed = true;
        return out;
      }
    }

    const float taper = clampF(1.0f - (static_cast<float>(fs_elapsed) / 4000.0f) * 0.38f, 0.55f, 1.0f);
    const float col_des = fs_col_start_pm_ * taper;

    // Local 400 Hz PD attitude stabilizer to keep WonderDuck upright during descent
    const float fs_max_diff = clampF(0.5f * static_cast<float>(cap_pm), 0.0f, 220.0f);
    const float diff = clampF(-(260.0f * roll + 55.0f * gx_rad_s), -fs_max_diff, fs_max_diff);
    const float col = clampF(col_des, fabsf(diff), static_cast<float>(cap_pm) - fabsf(diff));
    // Level thrust means body pitch = -trim, so the trimmed pods push straight up.
    const float pitch_err = pitch + pitch_trim_ddeg_ / kRad2Ddeg;
    const float pt = clampF(pitch_trim_ddeg_ - (kFsPitchKp * pitch_err + kFsPitchKd * gy_rad_s), -450.0f, 450.0f);
    const float yt = clampF(kFsYawKd * gz_rad_s, -150.0f, 150.0f);

    out.thr_l_pm = clampU16(col + diff, cap_pm);
    out.thr_r_pm = clampU16(col - diff, cap_pm);
    out.tilt_l_ddeg = clampTilt(pt + yt, lim.max_tilt_ddeg);
    out.tilt_r_ddeg = clampTilt(pt - yt, lim.max_tilt_ddeg);
    return out;
  }

 private:
  // Short inertial bridge following a recent valid range. A low estimate alone
  // cannot establish contact: require descent, an impact and subsequent rest.
  struct GroundTrack {
    uint32_t last_ms = 0, last_seq = 0;
    float z = 0, last_z = 0, vz = 0, rest_s = 0;
    bool falling = false, impact = false;

    void update(const TelemetrySnapshot &s, bool height_ok, float trunk_mm, float accel,
                float upright, uint32_t now, float dt) {
      const uint32_t age = now - last_ms;
      vz += accel * dt;
      z += vz * dt;
      if (height_ok && s.tof_seq != last_seq) {
        const float measured = trunk_mm * .001f;
        if (last_ms && age && age <= kMaxTofGapMs)
          vz += .22f * ((measured - last_z) * 1000.0f / age - vz);
        else
          vz = 0;
        z = last_z = measured;
        last_ms = now;
        last_seq = s.tof_seq;
        falling = impact = false;
        rest_s = 0;
        return;
      }
      if (!last_ms || age > 2200 || upright < .72f) {
        falling = impact = false;
        rest_s = 0;
        return;
      }
      if (vz < -.09f) falling = true;
      const bool low = z < (kTrunkToSoleMm + 25.0f) * .001f;
      if (falling && low && accel > 1.6f) impact = true;
      if (impact && low && fabsf(vz) < .08f && fabsf(accel) < .8f && upright > .965f)
        rest_s += dt;
      else
        rest_s = 0;
    }
    bool settled() const { return rest_s >= .06f; }
  } ground_;
  BiquadLpf gyro_lpf_[3];
  BiquadLpf acc_lpf_[3];
  float tlm_gx_sum_ = 0.0f, tlm_gy_sum_ = 0.0f, tlm_gz_sum_ = 0.0f;
  float tlm_ax_sum_ = 0.0f, tlm_ay_sum_ = 0.0f, tlm_az_sum_ = 0.0f;
  uint32_t tlm_count_ = 0;
  float prev_col_pm_ = 0.0f;
  float spool_col_pm_ = 0.0f;
  float fs_col_start_pm_ = 0.0f;
  float pitch_trim_ddeg_ = 0.0f;
  bool fs_active_ = false;
  bool airborne_ = false;
  float airborne_col_pm_ = 0.0f;
  uint32_t last_tof_seq_ = 0;
  uint32_t last_tof_ms_ = 0;
  uint32_t touchdown_start_ms_ = 0;
  float touchdown_start_mm_ = 0;
  uint8_t touchdown_samples_ = 0;

  bool confirmGround(float trunk_mm, uint32_t now_ms) {
    if (!touchdown_samples_ || now_ms - last_tof_ms_ > kMaxTofGapMs) {
      touchdown_samples_ = 0;
      touchdown_start_ms_ = now_ms;
      touchdown_start_mm_ = trunk_mm;
    }
    last_tof_ms_ = now_ms;
    ++touchdown_samples_;
    const uint32_t span_ms = now_ms - touchdown_start_ms_;
    if (touchdown_samples_ < 4 || span_ms < kTouchdownSpanMs) return false;
    if (fabsf(trunk_mm - touchdown_start_mm_) <= kGroundSpeedMmPerMs * span_ms) return true;
    touchdown_samples_ = 0;
    return false;
  }

  void resetTelemetryAccum() {
    tlm_gx_sum_ = tlm_gy_sum_ = tlm_gz_sum_ = 0.0f;
    tlm_ax_sum_ = tlm_ay_sum_ = tlm_az_sum_ = 0.0f;
    tlm_count_ = 0;
  }

  static float clampF(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }
  static int16_t clampI16(float v) {
    if (v < -32767.0f) return -32767;
    if (v > 32767.0f) return 32767;
    return static_cast<int16_t>(v + (v >= 0.0f ? 0.5f : -0.5f));
  }
  static uint16_t clampU16(float v, uint16_t hi) {
    if (v <= 0.0f) return 0;
    const uint32_t u = static_cast<uint32_t>(v + 0.5f);
    return u > hi ? hi : static_cast<uint16_t>(u);
  }
  static int16_t clampTilt(float v, int16_t lim) {
    const int32_t i = static_cast<int32_t>(v + (v >= 0.0f ? 0.5f : -0.5f));
    if (i < -lim) return static_cast<int16_t>(-lim);
    if (i > lim) return lim;
    return static_cast<int16_t>(i);
  }
};

}  // namespace wd
