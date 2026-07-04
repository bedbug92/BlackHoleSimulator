"""时空度规抽象层：史瓦西 + 克尔（旋转）黑洞。

所有量使用几何单位制 G = c = 1，并以黑洞质量为单位（M = 1）。
克尔部分采用 Boyer-Lindquist 坐标，自旋 a = J/M ∈ [0, 1)。
"""
import math
from abc import ABC, abstractmethod

import numpy as np


class Metric(ABC):
    """黑洞度规公共接口。"""

    spin = 0.0   # 自旋 a/M（史瓦西恒为 0）

    @abstractmethod
    def horizon_radius(self) -> float:
        """事件视界半径（M 单位）。"""

    @abstractmethod
    def photon_sphere_radius(self, prograde=True) -> float:
        """（顺行）光子圆轨道半径。"""

    @abstractmethod
    def isco_radius(self, prograde=True) -> float:
        """（顺行）最内稳定圆轨道半径。"""

    @abstractmethod
    def equatorial_geodesic_rhs(self, r, ur, ut, uphi):
        """赤道面类时测地线方程右端项（对固有时 τ 求导）。

        球对称时空中任何测地线都位于过中心的平面内，因此史瓦西粒子
        可以在自己的轨道平面里按赤道面方程积分；克尔时空只有赤道面
        轨道是平面轨道，a ≠ 0 时粒子系统被限制在赤道面内。

        参数为同形状的 numpy 数组，返回 (dr, dphi, dt, dur, duphi, dut)。
        """

    @abstractmethod
    def circular_orbit(self, r):
        """半径 r 处顺行圆轨道的 (u^t, u^φ)。"""

    @abstractmethod
    def energy(self, r, ut, uphi=0.0):
        """守恒能量 E = -u_t（单位静质量）。克尔时依赖 u^φ（t-φ 交叉项）。"""

    @abstractmethod
    def angular_momentum(self, r, uphi, ut=0.0):
        """守恒角动量 L = u_φ（单位静质量）。克尔时依赖 u^t。"""

    @abstractmethod
    def normalize_ut(self, r, ur, uphi):
        """由类时归一化 u·u = -1 求 u^t（取未来向正根）。"""

    @abstractmethod
    def effective_potential(self, r, L):
        """有效势 V_eff(r)：E = V_eff 处为轨道转折点。"""


class SchwarzschildMetric(Metric):
    """史瓦西度规 ds² = -f dt² + f⁻¹ dr² + r² dΩ²，f = 1 - 2/r（M = 1）。"""

    def horizon_radius(self):
        return 2.0

    def photon_sphere_radius(self, prograde=True):
        return 3.0

    def isco_radius(self, prograde=True):
        return 6.0

    def equatorial_geodesic_rhs(self, r, ur, ut, uphi):
        f = 1.0 - 2.0 / r
        inv_r2 = 1.0 / (r * r)
        # 克氏符（M = 1，θ = π/2）：Γ^t_tr = 1/(r²f)，Γ^r_tt = f/r²，
        # Γ^r_rr = -1/(r²f)，Γ^r_φφ = -r f，Γ^φ_rφ = 1/r
        dut = -2.0 * inv_r2 / f * ut * ur
        dur = (-f * inv_r2 * ut * ut
               + inv_r2 / f * ur * ur
               + r * f * uphi * uphi)
        duphi = -2.0 / r * ur * uphi
        return ur, uphi, ut, dur, duphi, dut

    def circular_orbit(self, r):
        r = np.asarray(r, dtype=float)
        if np.any(r <= 3.0):
            raise ValueError("圆轨道只存在于 r > 3M（光子球之外）")
        omega = r ** -1.5                       # 开普勒角速度 Ω = √(M/r³)（精确）
        ut = 1.0 / np.sqrt(1.0 - 3.0 / r)
        return ut, omega * ut

    def energy(self, r, ut, uphi=0.0):
        return (1.0 - 2.0 / r) * ut

    def angular_momentum(self, r, uphi, ut=0.0):
        return r * r * uphi

    def normalize_ut(self, r, ur, uphi):
        f = 1.0 - 2.0 / r
        return np.sqrt((1.0 + ur * ur / f + r * r * uphi * uphi) / f)

    @staticmethod
    def effective_potential(r, L):
        """V_eff(r) = √(f(r)·(1 + L²/r²))。"""
        r = np.asarray(r, dtype=float)
        return np.sqrt((1.0 - 2.0 / r) * (1.0 + L * L / (r * r)))


class KerrMetric(Metric):
    """克尔（旋转）黑洞：Boyer-Lindquist 坐标赤道面动力学。

    采用守恒量形式而非克氏符：每次求 RHS 时由状态即时提取
    E = -u_t、L = u_φ，径向方程 (dr/dτ)² = R(r) 对 r 求导给出
    du^r/dτ = ½R'(r)；u^t(r; E,L)、u^φ(r; E,L) 的解析导数给出
    du^t、du^φ。对真实测地线这与克氏符积分完全等价，且 a → 0
    时化为史瓦西结果。

    赤道面度规分量（θ = π/2，M = 1）：
        g_tt = -(1 - 2/r)，g_tφ = -2a/r，g_φφ = r² + a² + 2a²/r，
        g_rr = r²/Δ，Δ = r² - 2r + a²。
    """

    def __init__(self, spin: float):
        if not 0.0 <= spin < 1.0:
            raise ValueError("自旋 a/M 须在 [0, 1) 内")
        self.spin = float(spin)

    # ---------- 特征半径（Bardeen 1972） ----------
    def horizon_radius(self):
        return 1.0 + math.sqrt(1.0 - self.spin * self.spin)

    @staticmethod
    def ergosphere_equatorial():
        """能层外边界在赤道面恒为 2M（静界）。"""
        return 2.0

    def photon_sphere_radius(self, prograde=True):
        s = -1.0 if prograde else 1.0
        return 2.0 * (1.0 + math.cos(2.0 / 3.0 * math.acos(s * self.spin)))

    def isco_radius(self, prograde=True):
        a = self.spin
        z1 = 1.0 + (1.0 - a * a) ** (1.0 / 3.0) * (
            (1.0 + a) ** (1.0 / 3.0) + (1.0 - a) ** (1.0 / 3.0))
        z2 = math.sqrt(3.0 * a * a + z1 * z1)
        s = -1.0 if prograde else 1.0
        return 3.0 + z2 + s * math.sqrt((3.0 - z1) * (3.0 + z1 + 2.0 * z2))

    # ---------- 守恒量 ----------
    def energy(self, r, ut, uphi=0.0):
        a = self.spin
        return (1.0 - 2.0 / r) * ut + (2.0 * a / r) * uphi

    def angular_momentum(self, r, uphi, ut=0.0):
        a = self.spin
        return -(2.0 * a / r) * ut + (r * r + a * a + 2.0 * a * a / r) * uphi

    # ---------- 测地线 ----------
    def equatorial_geodesic_rhs(self, r, ur, ut, uphi):
        a = self.spin
        E = self.energy(r, ut, uphi)
        L = self.angular_momentum(r, uphi, ut)
        delta = r * r - 2.0 * r + a * a
        K = (L - a * E) ** 2
        C2 = a * a * (E * E - 1.0) - L * L
        # (dr/dτ)² = R(r) = E² - 1 + 2/r + C2/r² + 2K/r³ → du^r/dτ = ½R'(r)
        dur = -1.0 / r ** 2 - C2 / r ** 3 - 3.0 * K / r ** 4
        # u^t = [(r²+a²+2a²/r)E - (2a/r)L]/Δ，u^φ = [(2a/r)E + (1-2/r)L]/Δ
        # 沿轨道链式求导（E、L 守恒）
        ddelta = 2.0 * r - 2.0
        dut_dr = (((2.0 * r - 2.0 * a * a / r ** 2) * E
                   + (2.0 * a / r ** 2) * L) - ut * ddelta) / delta
        duphi_dr = ((-(2.0 * a / r ** 2) * E + (2.0 / r ** 2) * L)
                    - uphi * ddelta) / delta
        return ur, uphi, ut, dur, duphi_dr * ur, dut_dr * ur

    def circular_orbit(self, r):
        """顺行圆轨道（Bardeen）：Ω = 1/(r^{3/2} + a)。"""
        a = self.spin
        r = np.asarray(r, dtype=float)
        sr = np.sqrt(r)
        v = r * sr - 3.0 * sr + 2.0 * a          # r^{3/2} - 3r^{1/2} + 2a
        if np.any(v <= 0.0):
            raise ValueError("顺行圆轨道只存在于光子圆轨道之外")
        ut = (r * sr + a) / (r ** 0.75 * np.sqrt(v))
        omega = 1.0 / (r * sr + a)
        return ut, omega * ut

    def normalize_ut(self, r, ur, uphi):
        a = self.spin
        delta = r * r - 2.0 * r + a * a
        A = -(1.0 - 2.0 / r)                              # g_tt
        B = 2.0 * (-(2.0 * a / r)) * uphi                 # 2 g_tφ u^φ
        C = ((r * r + a * a + 2.0 * a * a / r) * uphi * uphi
             + (r * r / delta) * ur * ur + 1.0)
        disc = np.sqrt(np.maximum(B * B - 4.0 * A * C, 0.0))
        u1 = (-B + disc) / (2.0 * A)
        u2 = (-B - disc) / (2.0 * A)
        return np.maximum(u1, u2)                         # 未来向正根

    def effective_potential(self, r, L):
        """由 R(r; E, L) = 0 解出的正能根 E₊(r)：转折点处 E = V_eff。"""
        a = self.spin
        r = np.asarray(r, dtype=float)
        alpha = 1.0 + a * a / r ** 2 + 2.0 * a * a / r ** 3
        beta = -4.0 * a * L / r ** 3
        gamma = -1.0 + 2.0 / r - (a * a + L * L) / r ** 2 + 2.0 * L * L / r ** 3
        disc = np.sqrt(np.maximum(beta * beta - 4.0 * alpha * gamma, 0.0))
        return (-beta + disc) / (2.0 * alpha)
