"""50 Hz aerial/ground state estimator fusing IMU + MTF-02P LiDAR/Optical-Flow + servos.

Provides the full `FlightState` (`pos, quat, vel_world, omega_body, tilt_pos, tilt_vel,
act, foot_clearance`) required by `lqr_core`, `flight_controls`, `autoland_controls`,
`flip_controls`, and `air_recover_controls` without any MuJoCo oracle.
"""

from __future__ import annotations

import math
import numpy as np

from .constants import (
    CTRL_DT,
    GRAVITY,
    MIN_FLOW_TOF_M,
    MTF02P_MOUNT_OFFSET_X_M,
    MTF02P_MOUNT_OFFSET_Z_M,
    TRUNK_TO_FOOT_Z_M,
)
from .flight_feedback import FlightState, clip, quat_to_rotmat
from .hw_wonderduck import TrunkImuSample, quat_mul
from .pico_i2c import PicoTelemetry


def _quat_integrate(q: np.ndarray, omega_body: np.ndarray, dt: float) -> np.ndarray:
    wx, wy, wz = float(omega_body[0]), float(omega_body[1]), float(omega_body[2])
    dq = 0.5 * dt * quat_mul(q, np.array([0.0, wx, wy, wz], dtype=np.float64))
    qn = q + dq
    n = float(np.linalg.norm(qn))
    return qn / n if n > 1e-9 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def foot_heights(z: float, vertical: np.ndarray, joints: np.ndarray) -> tuple[float, float]:
    """Height of each foot site in the flat-floor frame of the flight MJCF."""
    def leg(side, q):
        x, y, u = vertical
        h = z + (.0175 * side + .000002488) * y - .0005 * u
        c, s = math.cos(q[0]), math.sin(q[0])
        x, y = c*x - s*y, s*x + c*y
        h += .000162453*x - .0118174*u
        c, s = math.cos(q[1]), math.sin(q[1])
        y, u = c*y + s*u, -s*y + c*u
        h += side * (.037537648 + .00281)*y
        angle = side*q[2]
        h -= .035782862*(math.cos(angle)*x - math.sin(angle)*u)
        h -= .022004439*(math.sin(angle)*x + math.cos(angle)*u)
        angle -= side*q[3]
        h += (-.008010064 if side == 1 else .008009991)*y
        h -= .042000005*(math.sin(angle)*x + math.cos(angle)*u)
        angle += side*q[4]
        return float(h - (.0239267395385 if side == 1 else .0239267332801)*(math.sin(angle)*x + math.cos(angle)*u))
    return leg(1, joints[:5]), leg(-1, joints[9:])


class FlightStateEstimator:
    """Sensor fusion estimator for real-hardware WonderDuck flight.

    Sensor hierarchy:
      - Attitude & gyro: Trunk I2C IMU (`/dev/i2c-5 0x50`) preferred; automatic fallback
        to Mahony complementary fusion on the backpack BMI088.
      - Altitude `z` & `vz`: 2-state Kalman filter fusing world-Z linear acceleration
        with tilt-compensated MTF-02P laser rangefinder (`tof_mm`). Naturally rides
        through brief laser dropouts during >60 deg tilts and 360 deg flips!
      - Horizontal `vx, vy` & local `x, y`: Fuses gyro-compensated MTF-02P optical flow
        with world-XY acceleration.
      - Tilt servo angles/rates: Hold the latest measured angle on loss of feedback.
    """

    def __init__(
        self,
        pico_imu_mount_rot: np.ndarray | None = None,
        flow_axis_sign: tuple[float, float] = (1.0, 1.0),
        flow_swap_xy: bool = False,
        flow_max_weight: float = 0.65,
        flow_gyro_gate_rad_s: float = 0.0,
        flow_rot_scale: float | None = None,
        flow_accel_bias_gain: float = 0.0,
        mahony_kp: float = 0.25,
        mahony_kp_ground: float = 1.6,
        mahony_ki: float = 0.05,
        use_baro: bool = True,
    ):
        # Default mapping from MicoAir405v2 FLU telemetry frame to robot trunk FLU frame.
        self.pico_imu_rot = (
            np.eye(3, dtype=np.float64)
            if pico_imu_mount_rot is None
            else np.asarray(pico_imu_mount_rot, dtype=np.float64).reshape(3, 3)
        )
        self.flow_axis_sign = flow_axis_sign
        self.flow_swap_xy = flow_swap_xy
        self.flow_max_weight = float(clip(flow_max_weight, 0.0, 0.95))
        self.flow_gyro_gate_rad_s = max(0.0, float(flow_gyro_gate_rad_s))
        # Scale that maps raw flow to body rotation; None = same as flow_axis_sign. The MTF-02P sees rotation at
        # almost full scale but under-reports translation, so the gyro compensation needs its own factor.
        self.flow_rot_gain = (1.0, 1.0) if flow_rot_scale is None else tuple(abs(s) / flow_rot_scale for s in flow_axis_sign)
        self.flow_accel_bias_gain = float(flow_accel_bias_gain)
        self.mahony_kp = mahony_kp
        self.mahony_kp_ground = mahony_kp_ground
        self.mahony_ki = mahony_ki
        self.use_baro = bool(use_baro)
        self.reset()

    def reset(self, z0: float = TRUNK_TO_FOOT_Z_M) -> None:
        self.pos = np.array([0.0, 0.0, float(z0)], dtype=np.float64)
        self.vel = np.zeros(3, dtype=np.float64)
        self.quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.omega = np.zeros(3, dtype=np.float64)
        self.accel_body = np.array([0.0, 0.0, GRAVITY], dtype=np.float64)
        self.tilt_pos = np.zeros(2, dtype=np.float64)
        self.tilt_vel = np.zeros(2, dtype=np.float64)
        self._tilt_error_s = np.zeros(2, dtype=np.float64)
        self.range_age_s = 0.0
        self.flow_age_s = 0.0
        self._az_bias = 0.0
        self._acc_bias_xy = np.zeros(2, dtype=np.float64)  # heading frame, m/s^2
        self._gyro_int = np.zeros(3, dtype=np.float64)
        self._att_initialized = False
        # 2x2 covariance for [z_world, vz] Kalman filter + terrain-offset separation
        self._P_z = np.diag([0.02, 0.10]).astype(np.float64)
        self.terrain_z = 0.0
        self.agl_z = float(z0)
        self._baro_bias: float | None = None
        self._baro_ok = False
        self._baro_alt_m = 0.0
        self._step_streak = 0
        self._step_cand_terrain = 0.0
        self.foot_clearance = max(0.0, float(z0) - TRUNK_TO_FOOT_Z_M)
        self.grounded_est = True

    def reset_xy_anchor(self) -> None:
        self.pos[0] = 0.0
        self.pos[1] = 0.0

    def reset_ground_origin(self) -> None:
        """Re-zero ground reference (terrain_z=0, pos[2]=agl_z, xy=0, vel=0) before arming/launch.

        Prevents carrying the robot between desk and bed/floor from leaving a huge negative
        terrain_z / pos[2] offset that would make tethered ceiling control overshoot wildly.
        """
        self.terrain_z = 0.0
        self.pos[0] = 0.0
        self.pos[1] = 0.0
        self.pos[2] = max(0.02, float(self.agl_z))
        self.vel[:] = 0.0
        self._acc_bias_xy[:] = 0.0
        self._az_bias = 0.0
        self._baro_bias = None
        self._step_streak = 0
        self._P_z = np.diag([0.02, 0.10]).astype(np.float64)

    def update(
        self,
        pico: PicoTelemetry | None,
        trunk_imu: TrunkImuSample | None,
        cmd_tilt_rad: tuple[float, float],
        act_est: np.ndarray,
        dt: float = CTRL_DT,
        joints_14: np.ndarray | None = None,
    ) -> FlightState:
        dt = max(1e-3, min(0.10, float(dt)))

        # The F405 already ages out a missing reply after 250 ms. Allow a moving
        # servo that much time to traverse an error beyond the inner loop's trim.
        prev_tilt = self.tilt_pos.copy()
        tilt_fault = False
        if pico is not None:
            for side, (online, measured) in enumerate((
                (pico.servo_l_ok, pico.tilt_l_rad), (pico.servo_r_ok, pico.tilt_r_rad)
            )):
                if not online or measured is None:
                    tilt_fault = True
                    continue
                self.tilt_pos[side] = measured
                if abs(measured - cmd_tilt_rad[side]) > math.radians(15.0):
                    self._tilt_error_s[side] += dt
                else:
                    self._tilt_error_s[side] = 0.0
                if self._tilt_error_s[side] >= 0.25:
                    tilt_fault = True
        raw_tvel = (self.tilt_pos - prev_tilt) / dt
        self.tilt_vel = 0.6 * self.tilt_vel + 0.4 * np.clip(raw_tvel, -12.0, 12.0)

        # 1. Attitude & body angular velocity
        if trunk_imu is not None:
            self.quat = trunk_imu.quat.copy()
            self.omega = trunk_imu.gyro.copy()
            self.accel_body = trunk_imu.accel_mps2.copy()
        elif pico is not None and pico.imu_ok:
            g_b = self.pico_imu_rot @ np.asarray(pico.gyro_rad_s, dtype=np.float64)
            a_b = self.pico_imu_rot @ np.asarray(pico.accel_mps2, dtype=np.float64)
            self.accel_body = a_b
            a_norm = float(np.linalg.norm(a_b))
            act_sum = float(np.sum(np.asarray(act_est, dtype=np.float64)))
            airborne = (not self.grounded_est) or act_sum > 2.0

            # One-shot stationary tilt alignment on the first valid ground sample so sloped starts
            # immediately lock to true vertical instead of waiting for slow airborne Mahony convergence.
            if (not self._att_initialized) and (not airborne) and abs(a_norm - GRAVITY) < 1.5 and a_b[2] > 5.0:
                ax_u, ay_u, az_u = a_b / a_norm
                roll0 = math.atan2(ay_u, az_u)
                pitch0 = math.atan2(-ax_u, math.hypot(ay_u, az_u))
                cr, sr = math.cos(0.5 * roll0), math.sin(0.5 * roll0)
                cp, sp = math.cos(0.5 * pitch0), math.sin(0.5 * pitch0)
                self.quat = np.array([cr * cp, sr * cp, cr * sp, -sr * sp], dtype=np.float64)
                self._att_initialized = True
            elif a_norm > 2.0:
                self._att_initialized = True

            # Mahony PI attitude fusion tailored for a tilt-duct bicopter (#12):
            #   - Grounded: fast alignment (mahony_kp_ground) + gyro-bias learning.
            #   - Airborne: gentle gain (mahony_kp) + tilted-duct horizontal thrust gate so duct
            #     pitch tilt (which shifts body a_x while |a| stays ~1g) does not induce a 3-5 deg
            #     phantom pitch bias and coupled horizontal hover oscillation.
            omega_unbiased = g_b + self._gyro_int
            omega_corr = omega_unbiased.copy()
            if a_norm > 2.0:
                w_acc = math.exp(-(((a_norm - GRAVITY) / 1.8) ** 2))
                if airborne:
                    mean_tilt = 0.5 * (self.tilt_pos[0] + self.tilt_pos[1])
                    w_acc *= math.exp(-((mean_tilt / 0.12) ** 2))
                if w_acc > 0.02:
                    a_unit = a_b / a_norm
                    rmat = quat_to_rotmat(self.quat)
                    # Expected specific force (+Z_world in body frame) is row 2 of R^T = [r6, r7, r8]
                    up_body = np.array([rmat[6], rmat[7], rmat[8]], dtype=np.float64)
                    err = np.cross(a_unit, up_body)
                    if self.mahony_ki > 0.0:
                        self._gyro_int = np.clip(
                            self._gyro_int + (self.mahony_ki * w_acc) * err * dt,
                            -0.15,
                            0.15,
                        )
                    kp_eff = self.mahony_kp if airborne else self.mahony_kp_ground
                    omega_unbiased = g_b + self._gyro_int
                    omega_corr = omega_unbiased + (kp_eff * w_acc) * err
            self.omega = omega_unbiased
            self.quat = _quat_integrate(self.quat, omega_corr, dt)

        rmat = quat_to_rotmat(self.quat).reshape(3, 3)
        up_z = float(rmat[2, 2])

        # 2. World-frame linear acceleration (specific force rotated to world minus gravity)
        acc_world = rmat @ self.accel_body - np.array([0.0, 0.0, GRAVITY], dtype=np.float64)
        az_w = float(acc_world[2]) - self._az_bias

        # 3. 2-state Kalman predict for absolute [z_world, vz] with surface-relative floor anti-windup
        F = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
        Q = np.array([[0.25 * dt**4, 0.5 * dt**3], [0.5 * dt**3, dt**2]], dtype=np.float64) * 3.5
        z_floor = self.terrain_z + 0.02
        z_pred = float(self.pos[2]) + float(self.vel[2]) * dt + 0.5 * az_w * dt * dt
        vz_pred = float(self.vel[2]) + az_w * dt
        if z_pred <= z_floor:
            self.pos[2] = z_floor
            self.vel[2] = max(0.0, vz_pred)
        else:
            self.pos[2] = z_pred
            self.vel[2] = clip(vz_pred, -15.0, 15.0)
        self._P_z = F @ self._P_z @ F.T + Q

        # 3a. SPL06-001 barometer absolute altitude anchor (disabled in indoor ToF hover mode because
        # enclosed-room / 7-inch propwash static pressure drops cause >1 m phantom baro jumps!)
        self._baro_ok = bool(self.use_baro and pico is not None and pico.baro_ok)
        if not self.use_baro:
            if self.terrain_z != 0.0:
                self.pos[2] = max(0.02, float(self.pos[2]) - self.terrain_z)
                self.terrain_z = 0.0
            self._baro_bias = None
            self._step_streak = 0
        if self._baro_ok and pico is not None:
            self._baro_alt_m = float(pico.baro_alt_m)
            if self._baro_bias is None:
                self._baro_bias = self._baro_alt_m - float(self.pos[2])
            z_baro = self._baro_alt_m - self._baro_bias
            innov_b = z_baro - float(self.pos[2])
            r_baro = 0.025  # ~16 cm std: rock-solid absolute anchor without propwash jitter
            Sb = self._P_z[0, 0] + r_baro
            Kb0 = self._P_z[0, 0] / Sb
            Kb1 = self._P_z[1, 0] / Sb
            zb_upd = float(self.pos[2]) + Kb0 * innov_b
            vzb_upd = float(self.vel[2]) + Kb1 * innov_b
            if zb_upd <= z_floor:
                self.pos[2] = z_floor
                self.vel[2] = max(0.0, vzb_upd)
            else:
                self.pos[2] = zb_upd
                self.vel[2] = clip(vzb_upd, -15.0, 15.0)
            self._P_z = (np.eye(2) - np.array([[Kb0, 0.0], [Kb1, 0.0]])) @ self._P_z

        # 3b. MTF-02P tilt-compensated laser update with terrain-step separation (z_world vs terrain_z):
        #   z_lens_agl = z_trunk_agl + R[2,0]*x_mtf + R[2,2]*z_mtf = tof_m * R[2,2]
        #   When flying off a table or over a box, ToF steps abruptly while SPL06 baro + IMU confirm
        #   zero vertical displacement -> absorb step into `terrain_z` so absolute `pos[2]` stays steady,
        #   while `agl_z` & `foot_clearance` track true clearance above the surface below for landing!
        act_sum = float(np.sum(np.asarray(act_est, dtype=np.float64)))
        launching_from_pad = self.grounded_est and act_sum > 2.0
        self.range_age_s += dt
        if pico is not None and pico.tof_valid and up_z > 0.52 and 0.015 <= pico.tof_m <= 6.0:
            self.range_age_s = 0.0
            lever_z = float(rmat[2, 0]) * MTF02P_MOUNT_OFFSET_X_M + up_z * MTF02P_MOUNT_OFFSET_Z_M
            z_agl_meas = max(0.02, pico.tof_m * up_z - lever_z)
            z_agl_pred = float(self.pos[2]) - self.terrain_z
            innov = z_agl_meas - z_agl_pred

            absorbed_terrain_step = False
            if (
                abs(innov) >= 0.12
                and self._baro_ok
                and (self._baro_bias is not None)
                and (not launching_from_pad)
            ):
                z_baro_now = self._baro_alt_m - self._baro_bias
                z_hold = float(self.pos[2])
                z_world_cand = self.terrain_z + z_agl_meas
                err_hold = abs(z_baro_now - z_hold)
                err_move = abs(z_baro_now - z_world_cand)
                baro_confirms_level = (err_hold < 0.18) and (err_hold + 0.04 < err_move)
                imu_confirms_level = abs(float(self.vel[2])) < 0.45 and abs(az_w) < 2.2
                if baro_confirms_level and imu_confirms_level:
                    cand_terrain = z_hold - z_agl_meas
                    if self._step_streak > 0 and abs(cand_terrain - self._step_cand_terrain) < 0.08:
                        self._step_streak += 1
                    else:
                        self._step_streak = 1
                        self._step_cand_terrain = cand_terrain
                    if self._step_streak >= 3:
                        # Confirmed terrain step (table edge / box): update terrain_z, hold z_world!
                        self.terrain_z = cand_terrain
                        self._step_streak = 0
                    absorbed_terrain_step = True
                else:
                    self._step_streak = 0
            else:
                self._step_streak = 0

            if not absorbed_terrain_step:
                z_world_meas = self.terrain_z + z_agl_meas
                innov_w = z_world_meas - float(self.pos[2])
                r_var = 0.0004 if abs(innov_w) < 0.35 else 0.004
                S = self._P_z[0, 0] + r_var
                K0 = self._P_z[0, 0] / S
                K1 = self._P_z[1, 0] / S
                z_upd = float(self.pos[2]) + K0 * innov_w
                vz_upd = float(self.vel[2]) + K1 * innov_w
                z_floor = self.terrain_z + 0.02
                if z_upd <= z_floor:
                    self.pos[2] = z_floor
                    self.vel[2] = max(0.0, vz_upd)
                else:
                    self.pos[2] = z_upd
                    self.vel[2] = clip(vz_upd, -15.0, 15.0)
                self._P_z = (np.eye(2) - np.array([[K0, 0.0], [K1, 0.0]])) @ self._P_z
                # Online-calibrate SPL06 baro bias against millimeter ToF on continuous flat surfaces
                if self._baro_ok and self._baro_bias is not None and abs(innov_w) < 0.08:
                    target_bias = self._baro_alt_m - float(self.pos[2])
                    self._baro_bias += 0.005 * (target_bias - self._baro_bias)
                # Slowly track vertical accel bias when upright and steady
                if up_z > 0.94 and abs(self.vel[2]) < 0.3:
                    self._az_bias = clip(self._az_bias - 0.02 * innov_w, -0.8, 0.8)
        else:
            self._step_streak = 0

        self.agl_z = max(0.02, float(self.pos[2]) - self.terrain_z)

        feet = foot_heights(self.agl_z, rmat[2], joints_14) if joints_14 is not None else None
        self.foot_clearance = max(0.0, min(feet) if feet else self.agl_z - TRUNK_TO_FOOT_Z_M)
        self.grounded_est = (
            self.range_age_s == 0.0
            and self.foot_clearance < 0.015
            and abs(float(self.vel[2])) < 0.16
            and up_z > 0.72
        )

        # HOME puts the sensor below its 80 mm optical-flow range. Avoid
        # integrating ground/bed rocking during spool-up into a fictitious launch velocity.
        grounded_below_flow_range = (
            self.grounded_est and pico is not None and (
                pico.tof_m < 0.045
                or (pico.tof_m < MIN_FLOW_TOF_M and sum(act_est) < 0.5)
            )
        )
        need_flow = pico is not None and pico.tof_valid and pico.tof_m >= MIN_FLOW_TOF_M and up_z > 0.65
        if need_flow:
            self.flow_age_s = 0.0 if pico.flow_valid else self.flow_age_s + dt
        elif self.grounded_est:
            self.flow_age_s = 0.0
        yaw = math.atan2(rmat[1, 0], rmat[0, 0])
        cy, sy = math.cos(yaw), math.sin(yaw)
        bx, by = float(self._acc_bias_xy[0]), float(self._acc_bias_xy[1])
        self.vel[0] += (float(acc_world[0]) - (cy * bx - sy * by)) * dt
        self.vel[1] += (float(acc_world[1]) - (sy * bx + cy * by)) * dt
        if grounded_below_flow_range:
            self.vel[:2] = 0.0
        elif need_flow and pico.flow_valid:
            # Micolink flow_vx / flow_vy are in cm/s @ 1 m (= 0.01 rad/s * 100 -> 0.01 * val = rad/s)
            raw_fx = pico.flow_vx_cms_at_1m * 0.01
            raw_fy = pico.flow_vy_cms_at_1m * 0.01
            if self.flow_swap_xy:
                raw_fx, raw_fy = raw_fy, raw_fx
            fx_rad_s = raw_fx * self.flow_axis_sign[0]
            fy_rad_s = raw_fy * self.flow_axis_sign[1]
            # Compensate body pitch/roll rotation apparent flow AND sensor lever-arm velocity (omega x p_mtf):
            # v_sensor = v_trunk + omega x [x_mtf, 0, z_mtf]
            h_slant = max(MIN_FLOW_TOF_M, pico.tof_m)
            wx, wy, wz = float(self.omega[0]), float(self.omega[1]), float(self.omega[2])
            vx_sensor_b = (fx_rad_s + self.flow_rot_gain[0] * wy) * h_slant
            vy_sensor_b = (fy_rad_s - self.flow_rot_gain[1] * wx) * h_slant
            vx_body_meas = vx_sensor_b - (wy * MTF02P_MOUNT_OFFSET_Z_M)
            vy_body_meas = vy_sensor_b - (wz * MTF02P_MOUNT_OFFSET_X_M - wx * MTF02P_MOUNT_OFFSET_Z_M)
            # Project body horizontal flow into world XY via yaw
            vx_w_meas = cy * vx_body_meas - sy * vy_body_meas
            vy_w_meas = sy * vx_body_meas + cy * vy_body_meas
            q_lo = min(0.02, self.flow_max_weight)
            q_weight = clip((pico.flow_quality - 30.0) / 140.0, q_lo, self.flow_max_weight)
            if self.flow_gyro_gate_rad_s > 0.0:
                wxy = math.hypot(wx, wy)
                q_weight *= math.exp(-((wxy / self.flow_gyro_gate_rad_s) ** 2))
            ex, ey = vx_w_meas - float(self.vel[0]), vy_w_meas - float(self.vel[1])
            self.vel[0] += q_weight * ex
            self.vel[1] += q_weight * ey
            # A 1 deg attitude error looks like 0.17 m/s^2 and would otherwise become a steady drift.
            if self.flow_accel_bias_gain > 0.0:
                k_bias = self.flow_accel_bias_gain * q_weight
                self._acc_bias_xy[0] = clip(bx - k_bias * (cy * ex + sy * ey), -0.5, 0.5)
                self._acc_bias_xy[1] = clip(by - k_bias * (cy * ey - sy * ex), -0.5, 0.5)
        else:
            # Gentle aerodynamic drag damping when optical flow is temporarily unavailable
            damp = math.exp(-0.35 * dt)
            self.vel[0] *= damp
            self.vel[1] *= damp

        self.pos[0] += float(self.vel[0]) * dt
        self.pos[1] += float(self.vel[1]) * dt

        return FlightState(
            pos=self.pos.copy(),
            quat=self.quat.copy(),
            vel_world=self.vel.copy(),
            omega_body=self.omega.copy(),
            tilt_pos=self.tilt_pos.copy(),
            tilt_vel=self.tilt_vel.copy(),
            act=np.asarray(act_est, dtype=np.float64).copy(),
            foot_clearance=self.foot_clearance,
            range_age_s=self.range_age_s,
            tilt_fault=tilt_fault,
            flow_age_s=self.flow_age_s,
            foot_z=feet,
            accel_body=self.accel_body.copy() if trunk_imu is not None or (pico and pico.imu_ok) else None,
            terrain_z=self.terrain_z,
            agl_z=self.agl_z,
        )
