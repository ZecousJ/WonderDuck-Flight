"""Voltage-compensated EDF thrust-to-throttle mapping, current estimator & spool observer."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import numpy as np

from .constants import (
    CTRL_DT,
    FULL_VBAT_V,
    PEAK_THRUST_N,
    THRUST_TAU_S,
    TWIN7_NOMINAL_BENCH_VBAT_V,
    TWIN7_PEAK_CURRENT_PER_MOTOR_A,
    TWIN7_PEAK_THRUST_N,
)


def normalize_thrust(thrust_n: float, voltage_v: float, reference_v: float, exponent: float) -> float:
    """Scale a measured thrust point to the LUT reference voltage."""
    if min(voltage_v, reference_v) <= 0 or exponent < 0:
        raise ValueError("voltages must be positive and voltage exponent must be non-negative")
    return float(thrust_n * (reference_v / voltage_v) ** exponent)


@dataclass
class ThrustCalibration:
    """Estimated 9-point 70mm Pro 12-blade 6S 2100KV thrust LUT.

    The default throttle points, 2.30 kgf peak, 0.90 installation factor and
    voltage exponent 1.95 are model assumptions. A matching partial-throttle
    dataset is pending. Source specifications and their conflicting motor
    labels are recorded in cad/analysis/推力数据.md. Load measured left and
    right curves with load() when available.
    """

    nominal_vbat_v: float = FULL_VBAT_V
    voltage_exp: float = 1.95
    min_spin_throttle: float = 0.04
    peak_current_per_motor_a: float = 70.0
    current_exp: float = 2.85
    throttle_points: tuple[float, ...] = (0.00, 0.05, 0.20, 0.35, 0.50, 0.65, 0.75, 0.85, 1.00)
    thrust_l_n: tuple[float, ...] = (0.00, 0.18, 0.95, 2.65, 5.20, 8.75, 11.65, 14.90, PEAK_THRUST_N)
    thrust_r_n: tuple[float, ...] = (0.00, 0.18, 0.95, 2.65, 5.20, 8.75, 11.65, 14.90, PEAK_THRUST_N)

    @classmethod
    def twin7_21700(cls) -> "ThrustCalibration":
        """iFlight XING2 2809 1250KV + Gemfan 7040 6S bench curve remapped to Hobbywing XRotor 40A OPTO (1100-1940 us, 15% start deadzone)."""
        curve = (0.00, 0.00, 0.12, 1.45, 5.67999, 7.78914, 10.73214, 14.04792, 16.89282, 20.50, TWIN7_PEAK_THRUST_N)
        cal = cls(
            nominal_vbat_v=TWIN7_NOMINAL_BENCH_VBAT_V,
            voltage_exp=1.95,
            min_spin_throttle=0.16,
            peak_current_per_motor_a=TWIN7_PEAK_CURRENT_PER_MOTOR_A,
            current_exp=2.65,
            throttle_points=(0.00, 0.14, 0.16, 0.324, 0.529, 0.612, 0.694, 0.776, 0.858, 0.940, 1.000),
            thrust_l_n=curve,
            thrust_r_n=curve,
        )
        cal.validate()
        return cal

    @classmethod
    def load(cls, path: str | Path) -> "ThrustCalibration":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        cal = cls(
            nominal_vbat_v=float(data.get("nominal_vbat_v", FULL_VBAT_V)),
            voltage_exp=float(data.get("voltage_exp", 1.95)),
            min_spin_throttle=float(data.get("min_spin_throttle", 0.04)),
            peak_current_per_motor_a=float(data.get("peak_current_per_motor_a", 70.0)),
            current_exp=float(data.get("current_exp", 2.85)),
            throttle_points=tuple(float(x) for x in data["throttle_points"]),
            thrust_l_n=tuple(float(x) for x in data["thrust_l_n"]),
            thrust_r_n=tuple(float(x) for x in data["thrust_r_n"]),
        )
        cal.validate()
        return cal

    def validate(self) -> None:
        """Reject tables that contain non-finite values or make the thrust map non-invertible."""
        for name, val in (
            ("nominal_vbat_v", self.nominal_vbat_v),
            ("voltage_exp", self.voltage_exp),
            ("min_spin_throttle", self.min_spin_throttle),
        ):
            if not math.isfinite(float(val)):
                raise ValueError(f"thrust LUT {name} must be finite (got {val})")
        if self.nominal_vbat_v <= 0.0 or self.voltage_exp <= 0.0 or not (0.0 <= self.min_spin_throttle < 1.0):
            raise ValueError("thrust LUT scalar parameters out of valid physical range")
        n = len(self.throttle_points)
        if n < 3 or len(self.thrust_l_n) != n or len(self.thrust_r_n) != n:
            raise ValueError("thrust LUT needs >= 3 points with matching throttle/thrust lengths")
        if any((not math.isfinite(float(x))) or x < 0.0 or x > 1.0 for x in self.throttle_points):
            raise ValueError("thrust LUT throttle_points must be finite and within [0, 1]")
        if any(b <= a for a, b in zip(self.throttle_points, self.throttle_points[1:])):
            raise ValueError("thrust LUT throttle_points must be strictly increasing")
        for side, f in (("L", self.thrust_l_n), ("R", self.thrust_r_n)):
            if any((not math.isfinite(float(x))) or x < 0.0 for x in f):
                raise ValueError(f"thrust LUT side {side} contains non-finite or negative value: {list(f)}")
            if any(b < a for a, b in zip(f, f[1:])):
                raise ValueError(f"thrust LUT side {side} is not monotonic (re-measure): {list(f)}")
            if f[-1] <= f[-2]:
                raise ValueError(f"thrust LUT side {side} has a flat last segment; cannot extrapolate")

    @property
    def max_calibrated_throttle(self) -> float:
        return float(self.throttle_points[-1])

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(
                {
                    "nominal_vbat_v": self.nominal_vbat_v,
                    "voltage_exp": self.voltage_exp,
                    "min_spin_throttle": self.min_spin_throttle,
                    "peak_current_per_motor_a": self.peak_current_per_motor_a,
                    "current_exp": self.current_exp,
                    "throttle_points": list(self.throttle_points),
                    "thrust_l_n": list(self.thrust_l_n),
                    "thrust_r_n": list(self.thrust_r_n),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def _vscale(self, vbat_v: float | None) -> float:
        if vbat_v is None or vbat_v < 12.0:
            return 1.0
        v_clamped = max(18.0, min(25.8, float(vbat_v)))
        return (v_clamped / self.nominal_vbat_v) ** self.voltage_exp

    def max_available_force(self, max_throttle: float = 1.0, vbat_v: float | None = None) -> float:
        """Lower estimated force of the two ducts at this voltage and throttle ceiling."""
        thr = max(0.0, min(float(max_throttle), self.max_calibrated_throttle))
        return min(
            self.throttle_to_force(thr, "L", vbat_v),
            self.throttle_to_force(thr, "R", vbat_v),
        )

    def estimate_current_a(self, thr_l: float, thr_r: float, vbat_v: float | None = None) -> float:
        """Estimate total dual-motor pack current scaled by voltage and throttle curve."""
        ref_v = self.nominal_vbat_v
        v = ref_v if (vbat_v is None or vbat_v < 12.0) else max(18.0, min(25.8, float(vbat_v)))
        v_factor = (v / ref_v) ** 1.45
        i_l = self.peak_current_per_motor_a * v_factor * (max(0.0, min(1.0, float(thr_l))) ** self.current_exp)
        i_r = self.peak_current_per_motor_a * v_factor * (max(0.0, min(1.0, float(thr_r))) ** self.current_exp)
        return float(i_l + i_r)

    def force_to_throttle(self, force_n: float, side: str, vbat_v: float | None = None) -> float:
        if (not math.isfinite(float(force_n))) or force_n <= 0.02:
            return 0.0
        vscale = self._vscale(vbat_v)
        f_nom = force_n / max(0.35, vscale)
        f_lut = self.thrust_l_n if side == "L" else self.thrust_r_n
        if f_nom >= f_lut[-1]:
            t0, t1 = self.throttle_points[-2], self.throttle_points[-1]
            f0, f1 = f_lut[-2], f_lut[-1]
            if f1 <= f0:
                return float(t1)
            thr = t1 + (f_nom - f1) * (t1 - t0) / (f1 - f0)
        else:
            thr = float(np.interp(f_nom, f_lut, self.throttle_points))
        return max(self.min_spin_throttle, min(1.0, thr))

    def throttle_to_force(self, thr: float, side: str, vbat_v: float | None = None) -> float:
        if thr <= 0.0:
            return 0.0
        f_lut = self.thrust_l_n if side == "L" else self.thrust_r_n
        thr = min(1.0, thr)
        t_last = self.throttle_points[-1]
        if thr > t_last:
            t0 = self.throttle_points[-2]
            f0, f1 = f_lut[-2], f_lut[-1]
            f_nom = f1 + (thr - t_last) * (f1 - f0) / (t_last - t0)
        else:
            f_nom = float(np.interp(thr, self.throttle_points, f_lut))
        return f_nom * self._vscale(vbat_v)


@dataclass
class SpoolObserver:
    """Tracks estimated real EDF thrust (N) given first-order spool lag `tau = 45 ms`."""

    tau_s: float = THRUST_TAU_S
    act: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))

    def reset(self) -> None:
        self.act.fill(0.0)

    def step(self, cmd_force_l: float, cmd_force_r: float, dt: float = CTRL_DT) -> np.ndarray:
        alpha = 1.0 - math.exp(-max(0.0, dt) / max(1e-4, self.tau_s))
        self.act[0] += alpha * (max(0.0, cmd_force_l) - self.act[0])
        self.act[1] += alpha * (max(0.0, cmd_force_r) - self.act[1])
        return self.act.copy()
