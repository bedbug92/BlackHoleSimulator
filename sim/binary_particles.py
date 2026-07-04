"""双黑洞间的测试粒子：Majumdar-Papapetrou 度规下的类时测地线。

每个粒子同时被两个黑洞牵引，做真实的三体式运动——绕双洞公转、
在两洞间弹跳、被某一洞捕获、进动的混沌轨道。状态为笛卡尔 (x, v)，
numpy 向量化 RK4 积分 sim.physics.binary.timelike_accel。

颜色按速度映射（慢=蓝，快=暖白），直观呈现粒子在势阱间加速/减速。
"""
import numpy as np

from .physics.binary import timelike_accel, timelike_energy

_SLOW = np.array([0.35, 0.60, 1.00], dtype=np.float32)   # 低速（远离/远心）
_FAST = np.array([1.00, 0.85, 0.55], dtype=np.float32)   # 高速（近洞掠过）


class BinaryParticles:
    MAX = 120
    TRAIL = 64

    def __init__(self, rng=None):
        self.rng = rng or np.random.default_rng(11)
        n = self.MAX
        self.x = np.zeros((n, 3))
        self.v = np.zeros((n, 3))
        self.E = np.ones(n)
        self.alive = np.zeros(n, dtype=bool)
        self.trail = np.zeros((n, self.TRAIL, 3), dtype=np.float32)
        self.captured = 0
        self.escaped = 0

    # ---------- 内部 ----------
    def _alloc(self, count):
        free = np.where(~self.alive)[0]
        if len(free) < count:
            recycle = np.where(self.alive)[0][: count - len(free)]
            self.alive[recycle] = False
            free = np.where(~self.alive)[0]
        return free[:count]

    def _activate(self, idx, x, v, centers, masses):
        self.x[idx] = x
        self.v[idx] = v
        self.E[idx] = timelike_energy(x, v, centers, masses)
        self.alive[idx] = True
        self.trail[idx] = x[:, None, :].astype(np.float32)

    # ---------- 投放 ----------
    def spawn_drop(self, centers, masses, count=8):
        """在两洞之间由静止释放：落向较近的洞，或在鞍点附近弹跳。"""
        c1, c2 = np.asarray(centers[0]), np.asarray(centers[1])
        mid = 0.5 * (c1 + c2)
        axis = c2 - c1
        half = 0.5 * np.linalg.norm(axis)
        axis = axis / (np.linalg.norm(axis) + 1e-9)
        idx = self._alloc(count)
        offs = self.rng.uniform(-0.55, 0.55, size=len(idx)) * half
        yz = self.rng.normal(0.0, 0.15 * half, size=(len(idx), 2))
        x = np.empty((len(idx), 3))
        for j in range(len(idx)):
            x[j] = mid + offs[j] * axis + np.array([0.0, yz[j, 0], yz[j, 1]])
        self._activate(idx, x, np.zeros((len(idx), 3)), centers, masses)
        return idx

    def spawn_orbit(self, centers, masses, count=16):
        """在盘面（xz）内绕质心公转的粒子束：到两洞距离沿轨道起伏，
        受双洞合力进动，画出玫瑰花瓣轨迹（俯视图清晰可见）。"""
        mtot = float(masses[0] + masses[1])
        sep = float(np.linalg.norm(np.asarray(centers[1]) - centers[0]))
        R = max(0.9 * sep, 6.0)
        idx = self._alloc(count)
        th = self.rng.uniform(0.0, 2.0 * np.pi, size=len(idx))
        rad = R * (1.0 + self.rng.uniform(-0.05, 0.05, size=len(idx)))
        x = np.stack([rad * np.cos(th), np.zeros_like(th), rad * np.sin(th)], axis=1)
        vmag = np.sqrt(mtot / rad) * self.rng.uniform(0.9, 1.02, size=len(idx))
        tang = np.stack([-np.sin(th), np.zeros_like(th), np.cos(th)], axis=1)
        v = vmag[:, None] * tang
        self._activate(idx, x, v, centers, masses)
        return idx

    def spawn_stream(self, centers, masses, count=14):
        """一束粒子横穿两洞之间，带初速——看双洞引力如何弹弓偏转。"""
        c1, c2 = np.asarray(centers[0]), np.asarray(centers[1])
        sep = float(np.linalg.norm(c2 - c1))
        idx = self._alloc(count)
        # 从连线一侧的远处平行射入，掠过间隙
        y0 = np.linspace(-0.4 * sep, 0.4 * sep, len(idx))
        x = np.stack([np.zeros_like(y0), y0, np.full_like(y0, -1.4 * sep)], axis=1)
        speed = np.sqrt((masses[0] + masses[1]) / (0.9 * sep)) * 0.9
        v = np.tile(np.array([0.0, 0.0, speed]), (len(idx), 1))
        self._activate(idx, x, v, centers, masses)
        return idx

    def clear(self):
        self.alive[:] = False
        self.captured = 0
        self.escaped = 0

    # ---------- 步进 ----------
    def step(self, dt_budget, centers, masses):
        """按固有时预算 dt_budget 推进；自适应子步，近洞处自动减小步长。"""
        centers = [np.asarray(c, dtype=float) for c in centers]
        masses = [float(m) for m in masses]
        remaining = float(dt_budget)
        guard = 0
        while remaining > 1e-6 and guard < 48:
            idx = np.where(self.alive)[0]
            if len(idx) == 0:
                break
            x, v, E = self.x[idx], self.v[idx], self.E[idx]

            dmin = np.inf
            for c, m in zip(centers, masses):
                dmin = min(dmin, float((np.linalg.norm(x - c, axis=-1) / m).min()))
            dtau = min(max(0.12 * dmin, 0.02), 0.4)
            dtau = min(dtau, remaining)

            def acc(xx, vv):
                return timelike_accel(xx, vv, E, centers, masses)

            k1x, k1v = v, acc(x, v)
            k2x, k2v = v + 0.5 * dtau * k1v, acc(x + 0.5 * dtau * k1x, v + 0.5 * dtau * k1v)
            k3x, k3v = v + 0.5 * dtau * k2v, acc(x + 0.5 * dtau * k2x, v + 0.5 * dtau * k2v)
            k4x, k4v = v + dtau * k3v, acc(x + dtau * k3x, v + dtau * k3v)
            x = x + dtau / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x)
            v = v + dtau / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)
            self.x[idx], self.v[idx] = x, v

            dnorm = np.full(len(idx), np.inf)
            for c, m in zip(centers, masses):
                dnorm = np.minimum(dnorm, np.linalg.norm(x - c, axis=-1) / m)
            bad = ~np.isfinite(dnorm)
            cap = (dnorm < 0.35) | bad
            esc = np.linalg.norm(x, axis=-1) > 250.0
            self.captured += int(np.count_nonzero(cap))
            self.escaped += int(np.count_nonzero(esc))
            self.alive[idx[cap | esc]] = False

            remaining -= dtau
            guard += 1

        idx = np.where(self.alive)[0]
        if len(idx):
            self.trail[idx, 1:] = self.trail[idx, :-1]
            self.trail[idx, 0] = self.x[idx].astype(np.float32)

    # ---------- 渲染数据 ----------
    def _colors(self, idx):
        speed = np.linalg.norm(self.v[idx], axis=-1)
        t = np.clip(speed / 0.45, 0.0, 1.0)[:, None].astype(np.float32)
        return (1.0 - t) * _SLOW + t * _FAST

    def alive_count(self):
        return int(np.count_nonzero(self.alive))

    def first_alive(self):
        """返回一个存活粒子索引（取中间一颗，视角更稳），无则 None。"""
        idx = np.where(self.alive)[0]
        return int(idx[len(idx) // 2]) if len(idx) else None

    def frame_of(self, i):
        """骑乘同步：(位置, 速度方向作参考, γ 占位, 法向占位)。

        双洞 MP 渲染不做粒子速度的光行差，速度仅用于默认视线朝向。
        """
        pos = self.x[i].astype(float).copy()
        vel = self.v[i].astype(float).copy()
        return pos, vel, 1.0, np.array([0.0, 1.0, 0.0])

    def head_vertices(self):
        """存活粒子头：(N, 6) = 位置(3) + 颜色(3)，float32。"""
        idx = np.where(self.alive)[0]
        if len(idx) == 0:
            return np.zeros((0, 6), dtype=np.float32)
        out = np.empty((len(idx), 6), dtype=np.float32)
        out[:, :3] = self.x[idx].astype(np.float32)
        out[:, 3:] = self._colors(idx)
        return out

    def trail_vertices(self):
        """轨迹线段：(S, 7) = 位置(3) + 透明度(1) + 颜色(3)，float32。"""
        idx = np.where(self.alive)[0]
        if len(idx) == 0:
            return np.zeros((0, 7), dtype=np.float32)
        col = self._colors(idx)                        # (n, 3)
        a = self.trail[idx, :-1]
        b = self.trail[idx, 1:]
        n, m = a.shape[0], a.shape[1]
        seg = np.empty((n, m, 2, 7), dtype=np.float32)
        seg[:, :, 0, :3] = a
        seg[:, :, 1, :3] = b
        w = (1.0 - np.arange(m, dtype=np.float32) / m)
        seg[:, :, 0, 3] = w
        seg[:, :, 1, 3] = w
        seg[:, :, 0, 4:] = col[:, None, :]
        seg[:, :, 1, 4:] = col[:, None, :]
        return seg.reshape(-1, 7)
