"""Real-sensor-only causal aerial disturbance & roll-torque observer + Odd-Symmetric Wave Predictor (50 Hz).

Exact NumPy port of `microduck-simulator/app/src/game/flight-observer.js`.
Uses ONLY onboard measurable states: attitude R, gyro omega, velocity v, duct tilts (tL, tR),
modeled first-order thrust (fL, fR), and nominal mass + fixed CAD CoM lever arm.
"""

from __future__ import annotations

import math
from typing import Any
import numpy as np

COM_X = -0.03452
COM_Z = 0.04155
L1_V = 0.5775
L2_V = 6.125
L1_Z = 0.45
L2_Z = 3.20
L1_SLOW = 0.3276
L2_SLOW = 1.62
ROLL_TORQUE_GAIN = 5.24
DIFF_PER_ALPHA = -0.0954
N_HIST = 96
N_DAX = 16


def _clip(v: float, lo: float, hi: float) -> float:
    return hi if v > hi else (lo if v < lo else v)


class ParsedEsoWave:
    """Pre-parsed NumPy representation of `eso-wave.json` (`eso_split_wave`)."""

    def __init__(self, raw: dict[str, Any]):
        self.raw = raw
        self.mode = str(raw.get("mode", ""))
        self.n_hist = int(raw.get("nHist", N_HIST))
        self.scales = [float(s) for s in raw.get("scales", [0.38, 3.6])]
        self.axis_x = self._parse_axis(raw.get("axisX"))
        self.axis_y = self._parse_axis(raw.get("axisY"))
        self.lqr_scales = [float(s) for s in raw["lqrScales"]] if raw.get("lqrScales") else None
        self.lqr_axis_x = self._parse_axis(raw.get("lqrAxisX"))
        self.lqr_axis_y = self._parse_axis(raw.get("lqrAxisY"))
        self.com_x = float(raw["comX"]) if "comX" in raw else None
        self.com_z = float(raw["comZ"]) if "comZ" in raw else None
        self.roll_torque_gain = float(raw["rollTorqueGain"]) if "rollTorqueGain" in raw else None
        self.diff_per_alpha = float(raw["diffPerAlpha"]) if "diffPerAlpha" in raw else None

    def check(self) -> None:
        if self.n_hist != N_HIST or not self.lqr_scales:
            raise ValueError("eso-wave.json: 缺少 96 帧抗扰参数")
        for axis in (self.axis_x, self.axis_y, self.lqr_axis_x, self.lqr_axis_y):
            if not axis or not axis["layers"] or axis["fir"].shape != (N_HIST,):
                raise ValueError("eso-wave.json: 抗扰网络不完整")
            probe = np.linspace(-1., 1., N_HIST)
            result = _run_odd_mlp(axis["layers"], probe)
            if not np.isfinite(result).all() or not np.isfinite(axis["fir"]).all():
                raise ValueError("eso-wave.json: 抗扰网络输出无效")

    @staticmethod
    def _parse_axis(axis: dict[str, Any] | None) -> dict[str, Any] | None:
        if not axis:
            return None
        layers = [
            (
                np.asarray(layer["weights"], dtype=np.float64),
                np.asarray(layer["bias"], dtype=np.float64),
            )
            for layer in axis.get("layers", [])
        ]
        return {
            "fir": np.asarray(axis["fir"], dtype=np.float64),
            "layers": layers,
        }


def _run_silu(layers: list[tuple[np.ndarray, np.ndarray]], x: np.ndarray) -> np.ndarray:
    h = x
    last = len(layers) - 1
    for idx, (w, b) in enumerate(layers):
        u = w @ h + b
        if idx < last:
            uc = np.clip(u, -40.0, 40.0)
            h = u / (1.0 + np.exp(-uc))
        else:
            h = u
    return h


def _run_odd_mlp(layers: list[tuple[np.ndarray, np.ndarray]], x: np.ndarray, use_tanh: bool = False) -> np.ndarray:
    pos = _run_silu(layers, x)
    mir = _run_silu(layers, -x)
    v = 0.5 * (pos - mir)
    return np.tanh(v) if use_tanh else np.clip(v, -1.0, 1.0)


class FlightObserver:
    """Causal 2nd-order CoM-ESO + Roll-Torque ESO + Odd-Symmetric Wave Predictor (bit-for-bit with JS)."""

    def __init__(
        self,
        dt: float = 0.02,
        *,
        com_x: float | None = None,
        com_z: float | None = None,
        roll_torque_gain: float | None = None,
        diff_per_alpha: float | None = None,
    ):
        self.dt = float(dt)
        self.com_x = float(COM_X if com_x is None else com_x)
        self.com_z = float(COM_Z if com_z is None else com_z)
        self.roll_torque_gain = float(ROLL_TORQUE_GAIN if roll_torque_gain is None else roll_torque_gain)
        self.diff_per_alpha = float(DIFF_PER_ALPHA if diff_per_alpha is None else diff_per_alpha)
        self.init = False
        self.ticks = 0
        self.last_time: float | None = None
        self.v_hat = np.zeros(3, dtype=np.float64)
        self.d_hat = np.zeros(3, dtype=np.float64)
        self.d_prev = np.zeros(3, dtype=np.float64)
        self.j_filt = np.zeros(3, dtype=np.float64)
        self.wx_hat = 0.0
        self.d_ax = 0.0
        self.a_prev = np.zeros(3, dtype=np.float64)
        self.alpha_x_prev = 0.0
        self.hist_x = np.zeros(N_HIST, dtype=np.float64)
        self.hist_y = np.zeros(N_HIST, dtype=np.float64)
        self.d_ax_hist = np.zeros(N_DAX, dtype=np.float64)
        self.dc_wx = 0.0
        self.dc_wy = 0.0
        self.d_ax_slow = 0.0

    def reset(self) -> None:
        self.init = False
        self.ticks = 0
        self.last_time = None
        self.v_hat.fill(0.0)
        self.d_hat.fill(0.0)
        self.d_prev.fill(0.0)
        self.j_filt.fill(0.0)
        self.wx_hat = 0.0
        self.d_ax = 0.0
        self.a_prev.fill(0.0)
        self.alpha_x_prev = 0.0
        self.hist_x.fill(0.0)
        self.hist_y.fill(0.0)
        self.d_ax_hist.fill(0.0)
        self.dc_wx = 0.0
        self.dc_wy = 0.0
        self.d_ax_slow = 0.0

    def update(
        self,
        sim_time: float,
        rotmat: np.ndarray,
        vel_world: np.ndarray,
        omega_body: np.ndarray,
        tilt_pos: np.ndarray,
        act: np.ndarray,
        weight: float,
        active: bool,
    ) -> None:
        if not active:
            self.reset()
            return
        if self.last_time is not None and (sim_time <= self.last_time or sim_time - self.last_time > 1.8 * self.dt):
            self.reset()
        self.last_time = float(sim_time)

        r = rotmat
        wx, wy, wz = float(omega_body[0]), float(omega_body[1]), float(omega_body[2])
        ox = self.com_z * wy
        oy = -self.com_z * wx + self.com_x * wz
        oz = -self.com_x * wy
        vx_com = float(vel_world[0]) + r[0] * ox + r[1] * oy + r[2] * oz
        vy_com = float(vel_world[1]) + r[3] * ox + r[4] * oy + r[5] * oz
        vz_com = float(vel_world[2]) + r[6] * ox + r[7] * oy + r[8] * oz

        t_l, t_r = float(tilt_pos[0]), float(tilt_pos[1])
        f_l, f_r = float(act[0]), float(act[1])
        m = weight / 9.81

        c_l, s_l = math.cos(t_l), math.sin(t_l)
        c_r, s_r = math.cos(t_r), math.sin(t_r)
        fbx = f_l * s_l + f_r * s_r
        fbz = f_l * c_l + f_r * c_r
        ax_model = (r[0] * fbx + r[2] * fbz) / m
        ay_model = (r[3] * fbx + r[5] * fbz) / m
        az_model = (r[6] * fbx + r[8] * fbz) / m - 9.81
        alpha_x_model = self.roll_torque_gain * (f_l * c_l - f_r * c_r)

        if not self.init:
            self.v_hat[:] = [vx_com, vy_com, vz_com]
            self.d_hat.fill(0.0)
            self.d_prev.fill(0.0)
            self.j_filt.fill(0.0)
            self.wx_hat = wx
            self.d_ax = 0.0
            self.a_prev[:] = [ax_model, ay_model, az_model]
            self.alpha_x_prev = alpha_x_model
            self.hist_x.fill(0.0)
            self.hist_y.fill(0.0)
            self.d_ax_hist.fill(0.0)
            self.init = True
            self.ticks = 0
            return

        dt = self.dt
        a_mid_x = 0.5 * (self.a_prev[0] + ax_model)
        a_mid_y = 0.5 * (self.a_prev[1] + ay_model)
        a_mid_z = 0.5 * (self.a_prev[2] + az_model)
        alpha_mid = 0.5 * (self.alpha_x_prev + alpha_x_model)

        vpx = self.v_hat[0] + dt * (a_mid_x + self.d_hat[0])
        ex = vx_com - vpx
        self.v_hat[0] = vpx + L1_V * ex
        self.d_hat[0] = _clip(self.d_hat[0] + L2_V * ex, -3.5, 3.5)

        vpy = self.v_hat[1] + dt * (a_mid_y + self.d_hat[1])
        ey = vy_com - vpy
        self.v_hat[1] = vpy + L1_V * ey
        self.d_hat[1] = _clip(self.d_hat[1] + L2_V * ey, -3.5, 3.5)

        self.j_filt[0] += 0.28 * (_clip((self.d_hat[0] - self.d_prev[0]) / dt, -28.0, 28.0) - self.j_filt[0])
        self.j_filt[1] += 0.28 * (_clip((self.d_hat[1] - self.d_prev[1]) / dt, -28.0, 28.0) - self.j_filt[1])
        self.d_prev[0] = self.d_hat[0]
        self.d_prev[1] = self.d_hat[1]

        vpz = self.v_hat[2] + dt * (a_mid_z + self.d_hat[2])
        ez = vz_com - vpz
        self.v_hat[2] = vpz + L1_Z * ez
        self.d_hat[2] = _clip(self.d_hat[2] + L2_Z * ez, -2.5, 2.5)

        wxp = self.wx_hat + dt * (alpha_mid + self.d_ax)
        ew = wx - wxp
        self.wx_hat = wxp + L1_SLOW * ew
        self.d_ax = _clip(self.d_ax + L2_SLOW * ew, -26.0, 26.0)

        self.a_prev[:] = [ax_model, ay_model, az_model]
        self.alpha_x_prev = alpha_x_model

        self.hist_x[:-1] = self.hist_x[1:]
        self.hist_y[:-1] = self.hist_y[1:]
        self.hist_x[-1] = self.d_hat[0]
        self.hist_y[-1] = self.d_hat[1]
        self.d_ax_hist[:-1] = self.d_ax_hist[1:]
        self.d_ax_hist[-1] = self.d_ax
        self.ticks += 1

    def compute(
        self,
        eso_wave: ParsedEsoWave | None,
        yaw: float,
        upright: float,
        weight: float,
        available: float,
        use_flight_actor: bool = True,
        wz: float = 0.0,
        wave_scale: float = 1.0,
    ) -> dict[str, float] | None:
        if not self.init or self.ticks < 2:
            return None
        ramp = _clip((self.ticks - 1) / 4.0, 0.0, 1.0) * _clip((upright - 0.88) / 0.08, 0.0, 1.0)
        if ramp <= 1e-4:
            return None

        live_peak = 0.5 * available
        room = _clip((live_peak - 0.5 * weight - 0.4) / 0.8, 0.0, 1.0) * ramp
        m = weight / 9.81
        has_margin = available >= 1.03 * weight
        col_ff = _clip(-0.55 * m * self.d_hat[2], -2.2, 2.2) * ramp if has_margin else 0.0

        cy, sy = math.cos(yaw), math.sin(yaw)

        if eso_wave is not None:
            if eso_wave.com_x is not None:
                self.com_x = eso_wave.com_x
            if eso_wave.com_z is not None:
                self.com_z = eso_wave.com_z
            if eso_wave.roll_torque_gain is not None:
                self.roll_torque_gain = eso_wave.roll_torque_gain
            if eso_wave.diff_per_alpha is not None:
                self.diff_per_alpha = eso_wave.diff_per_alpha

        if eso_wave is not None and eso_wave.mode == "eso_split_wave" and eso_wave.axis_x and eso_wave.axis_y:
            d_ax_alpha = 0.42 if abs(self.d_ax - self.d_ax_slow) > 1.8 else 0.08
            self.d_ax_slow += d_ax_alpha * (self.d_ax - self.d_ax_slow)
            diff_weak = _clip(self.diff_per_alpha * self.d_ax_slow, -0.24 * live_peak, 0.24 * live_peak) * room
            d_mag_now = math.hypot(self.d_hat[0], self.d_hat[1])
            dc_alpha = 0.26 if d_mag_now < 0.16 else 0.025
            self.dc_wx += dc_alpha * (self.d_hat[0] - self.dc_wx)
            self.dc_wy += dc_alpha * (self.d_hat[1] - self.dc_wy)
            ws = _clip(wave_scale, 0.0, 1.0)
            dc_body_y = -sy * self.dc_wx + cy * self.dc_wy
            ex_ref = _clip(dc_body_y / 9.81, -0.16, 0.16) * room * ws

            use_lqr_loop = not use_flight_actor
            has_lqr_net = bool(eso_wave.lqr_axis_x and eso_wave.lqr_axis_y and eso_wave.lqr_scales)
            if ws <= 1e-4 or (use_lqr_loop and not has_lqr_net):
                return {"exRef": ex_ref, "eyRef": 0.0, "wxRef": 0.0, "tiltFf": 0.0, "diffBias": diff_weak, "colFf": col_ff}

            yaw_gate = _clip(1.0 - (abs(wz) - 0.45) / 0.85, 0.0, 1.0)
            win = min(N_HIST, eso_wave.n_hist)
            hx = self.hist_x[N_HIST - win :]
            hy = self.hist_y[N_HIST - win :]
            vx = cy * hx + sy * hy
            vy = -sy * hx + cy * hy
            ux = vx * 0.5
            uy = vy * 0.5
            conf_x = _clip((math.sqrt(float(np.mean(vx * vx))) - 0.04) / 0.10, 0.0, 1.0) * yaw_gate
            conf_y = _clip((math.sqrt(float(np.mean(vy * vy))) - 0.04) / 0.10, 0.0, 1.0) * yaw_gate
            net_x = eso_wave.lqr_axis_x if use_lqr_loop else eso_wave.axis_x
            net_y = eso_wave.lqr_axis_y if use_lqr_loop else eso_wave.axis_y
            sc = eso_wave.lqr_scales if use_lqr_loop else eso_wave.scales
            assert net_x is not None and net_y is not None and sc is not None

            out_x = 0.0
            if conf_x > 0.0:
                fir_x = float(np.dot(net_x["fir"], ux))
                mlp_x = float(_run_odd_mlp(net_x["layers"], ux, use_tanh=False)[0])
                out_x = _clip(fir_x + mlp_x, -1.0, 1.0)
            out_y = 0.0
            if conf_y > 0.0:
                fir_y = float(np.dot(net_y["fir"], uy))
                mlp_y = float(_run_odd_mlp(net_y["layers"], uy, use_tanh=False)[0])
                out_y = _clip(fir_y + mlp_y, -1.0, 1.0)

            tilt_gain = 1.00 if use_lqr_loop else 1.05
            tilt_cap = 0.22 if use_lqr_loop else 0.39
            tilt_ff = _clip(out_x * sc[0] * tilt_gain, -tilt_cap, tilt_cap) * conf_x * ramp * ws
            margin_headroom = live_peak - 0.5 * weight
            weak_guard = (
                _clip(1.0 - 0.48 * (abs(diff_weak) - 0.45), 0.15, 1.0)
                if (margin_headroom < 2.4 and abs(diff_weak) > 0.45)
                else 1.0
            )
            diff_cap = min(sc[1], (0.72 if use_lqr_loop else 0.85) * max(0.8, margin_headroom + 0.65)) * weak_guard
            diff_wave = _clip(out_y * sc[1] * conf_y * room * ws, -diff_cap, diff_cap)
            diff_bias = _clip(diff_wave + diff_weak, -0.42 * live_peak, 0.42 * live_peak)
            return {"exRef": ex_ref, "eyRef": 0.0, "wxRef": 0.0, "tiltFf": tilt_ff, "diffBias": diff_bias, "colFf": col_ff}

        # Fallback analytic ESO v2 if eso-wave.json is absent
        if self.ticks < 3 or room <= 1e-4:
            return None
        dx = cy * self.d_hat[0] + sy * self.d_hat[1]
        dy = -sy * self.d_hat[0] + cy * self.d_hat[1]
        jx = cy * self.j_filt[0] + sy * self.j_filt[1]
        jy = -sy * self.j_filt[0] + cy * self.j_filt[1]
        ey_ref = -0.35 * _clip((dx + 0.03 * jx) / 9.81, -0.16, 0.16) * room
        tilt_ff = -0.60 * _clip((dx + 0.055 * jx) / 9.81, -0.22, 0.22) * room
        ex_ref = _clip((dy + 0.085 * jy) / 9.81, -0.20, 0.20) * room
        wx_ref = 0.70 * _clip(jy / 9.81, -1.4, 1.4) * room
        diff_bias = _clip(self.diff_per_alpha * self.d_ax, -0.24 * live_peak, 0.24 * live_peak) * room
        return {"exRef": ex_ref, "eyRef": ey_ref, "wxRef": wx_ref, "tiltFf": tilt_ff, "diffBias": diff_bias, "colFf": col_ff}

    def calm(self) -> bool:
        return self.init and self.ticks >= 2 and math.hypot(self.d_hat[0], self.d_hat[1]) < 0.16
