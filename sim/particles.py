"""测试粒子系统：投放、测地线步进、轨迹缓冲。

每个粒子在自己的轨道平面内积分（球对称时空中测地线是平面曲线），
平面由正交基 (e1, e2) 定义，世界坐标 = r·(cosφ·e1 + sinφ·e2)。
"""
import numpy as np

from .physics import constants as C
from .physics.geodesic import rk4_step
from .physics.metric import SchwarzschildMetric


class ParticleSystem:
    MAX = 300      # 粒子上限
    TRAIL = 56     # 轨迹缓冲长度（帧）

    def __init__(self, metric=None, rng=None):
        self.metric = metric or SchwarzschildMetric()
        self.rng = rng or np.random.default_rng(7)
        n = self.MAX
        self.alive = np.zeros(n, dtype=bool)
        self.r = np.full(n, 10.0)
        self.phi = np.zeros(n)
        self.t = np.zeros(n)
        self.ur = np.zeros(n)
        self.uphi = np.zeros(n)
        self.ut = np.ones(n)
        self.e1 = np.zeros((n, 3))
        self.e2 = np.zeros((n, 3))
        self.trail = np.zeros((n, self.TRAIL, 3), dtype=np.float32)
        self.swallowed = 0
        self.escaped = 0
        # 最近一次投放的守恒量与代表粒子（供有效势图使用）
        self.last_E = None
        self.last_L = None
        self.last_idx = None

    # ---------- 内部工具 ----------
    def _alloc(self, count):
        free = np.where(~self.alive)[0]
        if len(free) < count:
            # 满员时回收最早的存活粒子
            recycle = np.where(self.alive)[0][: count - len(free)]
            self.alive[recycle] = False
            free = np.where(~self.alive)[0]
        return free[:count]

    def _plane_basis(self, normal):
        n = np.asarray(normal, dtype=float)
        n = n / np.linalg.norm(n)
        ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
        e1 = np.cross(n, ref)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)   # 保证 e1 × e2 = n（uphi > 0 绕 n 右手旋转）
        return e1, e2

    def set_metric(self, metric):
        """切换时空度规（史瓦西 ↔ 克尔）。清空粒子——旧轨道状态在新度规下无意义。"""
        self.metric = metric
        self.clear()

    def _is_kerr(self):
        return self.metric.spin != 0.0

    def _normalize_ut(self, idx):
        """由类时归一化条件 u·u = -1 求 u^t（委托给度规）。"""
        self.ut[idx] = self.metric.normalize_ut(
            self.r[idx], self.ur[idx], self.uphi[idx])

    def _init_trail(self, idx):
        pos = self._world_pos(idx)
        self.trail[idx] = pos[:, None, :]

    def _world_pos(self, idx):
        c, s = np.cos(self.phi[idx]), np.sin(self.phi[idx])
        return (self.r[idx, None] * (c[:, None] * self.e1[idx] + s[:, None] * self.e2[idx])
                ).astype(np.float32)

    def _record_last(self, idx):
        i = idx[0]
        self.last_E = float(self.metric.energy(
            self.r[i], self.ut[i], self.uphi[i]))
        self.last_L = float(abs(self.metric.angular_momentum(
            self.r[i], self.uphi[i], self.ut[i])))
        self.last_idx = int(i)

    # ---------- 投放 ----------
    def spawn_circular(self, r0, count=1, normal=(0.0, 1.0, 0.0), jitter=0.0):
        """在半径 r0 投放（顺行）圆轨道粒子；jitter 为速度相对扰动。

        克尔时空只有赤道面轨道是平面轨道，a ≠ 0 时强制赤道面。
        """
        r0 = float(max(r0, self.metric.photon_sphere_radius() + 0.05))
        if self._is_kerr():
            normal = (0.0, 1.0, 0.0)
        idx = self._alloc(count)
        ut, uphi = self.metric.circular_orbit(r0)
        for i in idx:
            self.e1[i], self.e2[i] = self._plane_basis(normal)
        self.r[idx] = r0
        self.phi[idx] = self.rng.uniform(0.0, 2.0 * np.pi, size=len(idx))
        self.t[idx] = 0.0
        self.ur[idx] = 0.0
        self.uphi[idx] = uphi
        if jitter > 0.0:
            self.ur[idx] += self.rng.normal(0.0, jitter * 0.5, size=len(idx))
            self.uphi[idx] *= 1.0 + self.rng.normal(0.0, jitter, size=len(idx))
        self._normalize_ut(idx)
        self.alive[idx] = True
        self._init_trail(idx)
        self._record_last(idx)
        return idx

    def spawn_elliptic(self, ra, count=1, ratio=0.5, normal=(0.0, 1.0, 0.0)):
        """束缚椭圆轨道：远心点 ra、近心点 ratio·ra（用于观察近心点进动）。

        由两个转折点解守恒量：E² = f(r)·(1 + L²/r²) 在 rp、ra 同时成立。
        （转折点代数为史瓦西专用；克尔模式下退化为带扰动的圆轨道。）
        """
        if self._is_kerr():
            return self.spawn_circular(ra * 0.75, count=count, jitter=0.03)
        ra = float(max(ra, 8.0))
        rp = max(4.6, ratio * ra)
        fp, fa = 1.0 - 2.0 / rp, 1.0 - 2.0 / ra
        L2 = (fa - fp) / (fp / rp ** 2 - fa / ra ** 2)
        L = float(np.sqrt(L2))
        E = float(np.sqrt(fp * (1.0 + L2 / rp ** 2)))
        idx = self._alloc(count)
        for i in idx:
            self.e1[i], self.e2[i] = self._plane_basis(normal)
        self.r[idx] = ra
        self.phi[idx] = self.rng.uniform(0.0, 2.0 * np.pi, size=len(idx))
        self.t[idx] = 0.0
        self.ur[idx] = 0.0                      # 从远心点出发
        self.uphi[idx] = L / ra ** 2
        self.ut[idx] = E / fa
        self.alive[idx] = True
        self._init_trail(idx)
        self._record_last(idx)
        return idx

    def spawn_radial(self, r0, count=1):
        """在半径 r0 由静止释放（L = 0）自由下落。方向随机。

        克尔时空下限制在赤道面，且 L = 0 的粒子仍会获得 dφ/dτ ≠ 0
        ——参考系拖拽的直接演示（下落轨迹被拖成螺旋线）。
        """
        r0 = float(max(r0, self.metric.horizon_radius() + 0.55))
        idx = self._alloc(count)
        if self._is_kerr():
            for i in idx:
                self.e1[i], self.e2[i] = self._plane_basis((0.0, 1.0, 0.0))
            self.phi[idx] = self.rng.uniform(0.0, 2.0 * np.pi, size=len(idx))
        else:
            for i in idx:
                d = self.rng.normal(size=3)
                d /= np.linalg.norm(d)
                # e1 指向粒子方向，法向任取垂直于 e1 的向量
                ref = (np.array([0.0, 1.0, 0.0]) if abs(d[1]) < 0.9
                       else np.array([1.0, 0.0, 0.0]))
                n = np.cross(d, ref)
                n /= np.linalg.norm(n)
                e2 = np.cross(n, d)
                self.e1[i], self.e2[i] = d, e2
            self.phi[idx] = 0.0
        self.r[idx] = r0
        self.t[idx] = 0.0
        self.ur[idx] = 0.0
        if self._is_kerr():
            # 克尔的 L = 0 初值不是 u^φ = 0：由于 t-φ 交叉项，
            # L = g_φt u^t + g_φφ u^φ = 0 ⇒ u^φ = ω(r)·u^t（ZAMO 释放，
            # 粒子一出生就被时空拖着转）
            a = self.metric.spin
            gtt = -(1.0 - 2.0 / r0)
            gtp = -2.0 * a / r0
            gpp = r0 * r0 + a * a + 2.0 * a * a / r0
            k = -gtp / gpp
            ut = 1.0 / np.sqrt(-(gtt + 2.0 * gtp * k + gpp * k * k))
            self.ut[idx] = ut
            self.uphi[idx] = k * ut
        else:
            self.uphi[idx] = 0.0
            self._normalize_ut(idx)
        self.alive[idx] = True
        self._init_trail(idx)
        self._record_last(idx)
        return idx

    def spawn_cloud(self, r0, count=24):
        """在 r0 附近投放一团带扰动的近圆轨道粒子。

        史瓦西：轨道面轻微倾斜；克尔：全部压平到赤道面。
        """
        rmin = self.metric.photon_sphere_radius() + 0.15
        r0 = float(max(r0, rmin + 0.1))
        idx = self._alloc(count)
        radii = r0 * (1.0 + self.rng.uniform(-0.15, 0.15, size=len(idx)))
        radii = np.maximum(radii, rmin)
        for j, i in enumerate(idx):
            if self._is_kerr():
                normal = np.array([0.0, 1.0, 0.0])
            else:
                tilt = self.rng.normal(0.0, 0.18, size=3)
                normal = np.array([tilt[0], 1.0, tilt[2]])
            self.e1[i], self.e2[i] = self._plane_basis(normal)
        ut, uphi = self.metric.circular_orbit(radii)
        self.r[idx] = radii
        self.phi[idx] = self.rng.uniform(0.0, 2.0 * np.pi, size=len(idx))
        self.t[idx] = 0.0
        self.ur[idx] = self.rng.normal(0.0, 0.01, size=len(idx))
        self.uphi[idx] = uphi * (1.0 + self.rng.normal(0.0, 0.02, size=len(idx)))
        self._normalize_ut(idx)
        self.alive[idx] = True
        self._init_trail(idx)
        self._record_last(idx)
        return idx

    def clear(self):
        self.alive[:] = False
        self.swallowed = 0
        self.escaped = 0
        self.last_E = self.last_L = self.last_idx = None

    # ---------- 步进 ----------
    def step(self, dt_coord, substeps=2):
        """按坐标时推进 dt_coord（M 单位）：dτ = dt / u^t。"""
        r_guard = self.metric.horizon_radius() + 1e-4
        r_capture = self.metric.horizon_radius() + 0.05
        for _ in range(substeps):
            idx = np.where(self.alive)[0]
            if len(idx) == 0:
                break
            state = [self.r[idx], self.phi[idx], self.t[idx],
                     self.ur[idx], self.uphi[idx], self.ut[idx]]

            def rhs(r, phi, t, ur, uphi, ut):
                # 防止 RK4 中间级越过视界导致除零
                r = np.maximum(r, r_guard)
                return self.metric.equatorial_geodesic_rhs(r, ur, ut, uphi)

            dtau = (dt_coord / substeps) / np.maximum(state[5], 1.0)
            dtau = np.minimum(dtau, 2.0)
            new = rk4_step(rhs, state, dtau)

            r_new = new[0]
            bad = ~np.isfinite(r_new)
            captured = (r_new < r_capture) | bad
            escaped = r_new > C.R_ESCAPE
            keep = ~(captured | escaped)

            self.swallowed += int(np.count_nonzero(captured))
            self.escaped += int(np.count_nonzero(escaped))
            self.alive[idx[captured | escaped]] = False

            w = idx[keep]
            self.r[w] = new[0][keep]
            self.phi[w] = new[1][keep]
            self.t[w] = new[2][keep]
            self.ur[w] = new[3][keep]
            self.uphi[w] = new[4][keep]
            self.ut[w] = new[5][keep]

        # 更新轨迹环形缓冲（每帧一次）
        idx = np.where(self.alive)[0]
        if len(idx):
            self.trail[idx, 1:] = self.trail[idx, :-1]
            self.trail[idx, 0] = self._world_pos(idx)

    # ---------- 渲染数据 ----------
    def positions(self):
        """存活粒子世界坐标，(N, 3) float32。"""
        idx = np.where(self.alive)[0]
        if len(idx) == 0:
            return np.zeros((0, 3), dtype=np.float32)
        return self._world_pos(idx)

    def velocities(self):
        """存活粒子的坐标速度 dx/dt（世界系，c=1），与 positions() 同序。"""
        idx = np.where(self.alive)[0]
        if len(idx) == 0:
            return np.zeros((0, 3), dtype=np.float32)
        c, s = np.cos(self.phi[idx]), np.sin(self.phi[idx])
        rdir = c[:, None] * self.e1[idx] + s[:, None] * self.e2[idx]
        pdir = -s[:, None] * self.e1[idx] + c[:, None] * self.e2[idx]
        v = (self.ur[idx, None] * rdir
             + (self.r[idx] * self.uphi[idx])[:, None] * pdir) / self.ut[idx, None]
        return v.astype(np.float32)

    def frame_of(self, i):
        """粒子 i 的相机同步数据：(位置, 静态系 3-速度, γ, 轨道面法向)。

        局域静态观察者正交标架分量：u^0̂ = √f·u^t，u^r̂ = u^r/√f，
        u^φ̂ = r·u^φ；3-速度 v̂ = u^î/u^0̂，γ = u^0̂。仅视界外有效。
        """
        r = float(self.r[i])
        phi = float(self.phi[i])
        f = max(1.0 - 2.0 / r, 1e-6)
        sf = np.sqrt(f)
        c, s = np.cos(phi), np.sin(phi)
        rdir = c * self.e1[i] + s * self.e2[i]
        pdir = -s * self.e1[i] + c * self.e2[i]
        gamma = sf * float(self.ut[i])
        v_r = float(self.ur[i]) / sf / gamma
        v_p = r * float(self.uphi[i]) / gamma
        vel = v_r * rdir + v_p * pdir
        speed = np.linalg.norm(vel)
        if speed > 0.995:                     # 数值保护：接近视界时限速
            vel *= 0.995 / speed
        pos = r * rdir
        normal = np.cross(self.e1[i], self.e2[i])
        return pos, vel, gamma, normal

    def trail_vertices(self):
        """3D 轨迹线段顶点：(S, 4) float32，前三列位置，末列透明度。"""
        idx = np.where(self.alive)[0]
        if len(idx) == 0:
            return np.zeros((0, 4), dtype=np.float32)
        a = self.trail[idx, :-1]                     # (n, T-1, 3)
        b = self.trail[idx, 1:]
        n, m = a.shape[0], a.shape[1]
        seg = np.empty((n, m, 2, 4), dtype=np.float32)
        seg[:, :, 0, :3] = a
        seg[:, :, 1, :3] = b
        w = (1.0 - np.arange(m, dtype=np.float32) / m)
        seg[:, :, 0, 3] = w
        seg[:, :, 1, 3] = w
        return seg.reshape(-1, 4)

    def alive_count(self):
        return int(np.count_nonzero(self.alive))
