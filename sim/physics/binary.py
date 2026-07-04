"""双黑洞：Majumdar-Papapetrou（MP）度规的 CPU 参考实现。

MP 度规是多个「极端带电」黑洞静态平衡的精确爱因斯坦-麦克斯韦解
（电斥力恰好抵消引力）：

    ds² = -U⁻² dt² + U² (dx² + dy² + dz²)，
    U(x) = 1 + Σᵢ mᵢ / |x - xᵢ|      （各向同性笛卡尔坐标）

零测地线（E = -p_t 守恒，取 E = 1）：
    dx/dλ = p / U²，   dp/dλ = 2 U ∇U
零性约束 |p| = U²（沿光线守恒，可作积分器精度校验）。
静态观察者频移：ω(x) = E·U(x) ⇒ g = U_观察 / U_发射（精确）。

视界在各向同性坐标中收缩为坐标点 x = xᵢ（面积 4πmᵢ²）；
光线接近时 U 发散、坐标速度冻结，数值上以 |x-xᵢ| < ε·mᵢ 判捕获。

本模块是渲染着色器（blackhole.frag 中 binary_render）的
逐公式参考实现，供单元测试验证。
"""
import math

import numpy as np


def centers_of(params):
    """由界面参数计算两黑洞位置与质量：(x1, m1, x2, m2)。

    总质量固定为 2（与单黑洞 M=1 的画面尺度可比）；互绕开启时
    两心绕质心按开普勒频率 Ω = √(M_总/D³) 旋转（准静态近似——
    每帧在瞬时静态 MP 度规中渲染，不是含引力波的动力学解）。
    """
    mtot = 2.0
    m2 = mtot * params.binary_ratio / (1.0 + params.binary_ratio)
    m1 = mtot - m2
    ang = (math.sqrt(mtot / params.binary_sep ** 3) * params.sim_time
           if params.binary_orbit else 0.0)
    # 旋转方向与吸积盘/粒子约定一致（x → -z）
    ux = np.array([math.cos(ang), 0.0, -math.sin(ang)])
    x1 = -params.binary_sep * (m2 / mtot) * ux
    x2 = +params.binary_sep * (m1 / mtot) * ux
    return x1, m1, x2, m2


def potential(x, centers, masses):
    """U(x)。x: (..., 3)；centers: (N, 3)；masses: (N,)。"""
    u = 1.0
    for c, m in zip(centers, masses):
        u = u + m / np.linalg.norm(x - c, axis=-1)
    return u


def grad_potential(x, centers, masses):
    """∇U(x) = -Σ mᵢ (x - xᵢ)/|x - xᵢ|³。"""
    g = np.zeros(3)
    for c, m in zip(centers, masses):
        d = x - c
        g = g - m * d / np.linalg.norm(d) ** 3
    return g


def u_and_grad(x, centers, masses):
    """同时返回 U(x) 与 ∇U(x)，支持批量 x（..., 3）。"""
    x = np.asarray(x, dtype=float)
    u = np.ones(x.shape[:-1])
    g = np.zeros_like(x)
    for c, m in zip(centers, masses):
        d = x - c
        r = np.linalg.norm(d, axis=-1)
        u = u + m / r
        g = g - m * d / r[..., None] ** 3
    return u, g


def timelike_accel(x, v, E, centers, masses):
    """MP 度规类时测地线加速度 a = dv/dτ（笛卡尔，几何单位，支持批量）。

    由拉格朗日量 L = ½(-U⁻²ṫ² + U²|ẋ|²) 推得（t 循环坐标给守恒能量
    E = U⁻²ṫ，类时归一化给 ṫ = EU²、|v|² = E² - 1/U²）：

        a = (∇U/U)(E² + |v|²) - 2(∇U·v) v / U

    弱场（U → 1 + M/r）下退化为牛顿引力 a → -M r̂/r²。
    """
    x = np.asarray(x, dtype=float)
    v = np.asarray(v, dtype=float)
    u, g = u_and_grad(x, centers, masses)
    v2 = np.sum(v * v, axis=-1)
    gdotv = np.sum(g * v, axis=-1)
    return (g / u[..., None]) * (E * E + v2)[..., None] \
        - 2.0 * (gdotv / u)[..., None] * v


def timelike_energy(x, v, centers, masses):
    """守恒能量 E = √(|v|² + 1/U²)（单位静质量）。"""
    u, _ = u_and_grad(x, centers, masses)
    v2 = np.sum(np.asarray(v) ** 2, axis=-1)
    return np.sqrt(v2 + 1.0 / (u * u))


def trace_timelike(x0, v0, centers, masses, dtau=0.05, nsteps=4000,
                   capture_frac=0.3, r_escape=300.0):
    """CPU RK4 积分一条类时测地线（测试用）。

    返回 (轨迹数组, 最大能量漂移, 结局)；结局 ∈ {"captured","escaped","alive"}。
    """
    x = np.asarray(x0, dtype=float).copy()
    v = np.asarray(v0, dtype=float).copy()
    E = float(timelike_energy(x, v, centers, masses))

    def rhs(s):
        xx, vv = s[:3], s[3:]
        return np.concatenate([vv, timelike_accel(xx, vv, E, centers, masses)])

    s = np.concatenate([x, v])
    traj = [x.copy()]
    max_drift = 0.0
    outcome = "alive"
    for _ in range(nsteps):
        k1 = rhs(s)
        k2 = rhs(s + 0.5 * dtau * k1)
        k3 = rhs(s + 0.5 * dtau * k2)
        k4 = rhs(s + dtau * k3)
        s = s + (dtau / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        traj.append(s[:3].copy())
        E_now = float(timelike_energy(s[:3], s[3:], centers, masses))
        max_drift = max(max_drift, abs(E_now - E))
        dmin = min(np.linalg.norm(s[:3] - c) / m for c, m in zip(centers, masses))
        if dmin < capture_frac:
            outcome = "captured"
            break
        if np.linalg.norm(s[:3]) > r_escape:
            outcome = "escaped"
            break
    return np.array(traj), max_drift, outcome


def trace_photon(x0, d0, centers, masses, dt_target=0.05,
                 r_escape=400.0, max_steps=200000):
    """RK4 积分一条光线，返回 (出射方向或 None, 末位置, 最大零性违约)。

    None 表示被捕获（进入某个视界坐标点附近）。
    """
    x = np.asarray(x0, dtype=float)
    u0 = potential(x, centers, masses)
    p = np.asarray(d0, dtype=float)
    p = p / np.linalg.norm(p) * u0 * u0        # |p| = U²（E = 1）

    def rhs(state):
        xx, pp = state[:3], state[3:]
        uu = potential(xx, centers, masses)
        gg = grad_potential(xx, centers, masses)
        return np.concatenate([pp / (uu * uu), 2.0 * uu * gg])

    state = np.concatenate([x, p])
    max_viol = 0.0
    for _ in range(max_steps):
        xx = state[:3]
        d_near = min(np.linalg.norm(xx - c) / m
                     for c, m in zip(centers, masses))
        if d_near < 0.12:
            return None, xx, max_viol                  # 捕获
        uu = potential(xx, centers, masses)
        speed = np.linalg.norm(state[3:]) / (uu * uu)  # |dx/dλ|
        h = min(dt_target * min(d_near, 4.0), 1.0) / max(speed, 1e-9)

        k1 = rhs(state)
        k2 = rhs(state + 0.5 * h * k1)
        k3 = rhs(state + 0.5 * h * k2)
        k4 = rhs(state + h * k3)
        state = state + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

        uu = potential(state[:3], centers, masses)
        viol = abs(np.linalg.norm(state[3:]) / (uu * uu) - 1.0)
        max_viol = max(max_viol, viol)

        if (np.linalg.norm(state[:3]) > r_escape
                and np.dot(state[:3], state[3:]) > 0.0):
            return state[3:] / np.linalg.norm(state[3:]), state[:3], max_viol
    return None, state[:3], max_viol
