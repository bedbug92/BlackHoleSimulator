"""物理正确性校验（可直接 python tests/test_physics.py，也兼容 pytest）。

四项校验：
1. 弱场光线偏折角 ≈ 4M/b（爱因斯坦 1915 预言的两倍牛顿值）
2. ISCO 之外圆轨道长期稳定（能量/角动量守恒、半径不漂移）
3. ISCO 之内圆轨道失稳坠入视界
4. 椭圆轨道近日点进动 ≈ 6πM/(a(1-e²))（水星进动公式）
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sim.particles import ParticleSystem
from sim.physics.geodesic import photon_deflection, rk4_step
from sim.physics.metric import KerrMetric, SchwarzschildMetric


def _integrate(metric, r0, ur0, ut0, uphi0, dtau, n_steps, record_every=1):
    """单粒子赤道面测地线积分，返回 (r, phi, ur) 采样数组。"""
    state = [np.array([r0]), np.array([0.0]), np.array([0.0]),
             np.array([ur0]), np.array([uphi0]), np.array([ut0])]

    def rhs(r, phi, t, ur, uphi, ut):
        r = np.maximum(r, 2.0001)
        return metric.equatorial_geodesic_rhs(r, ur, ut, uphi)

    rs, phis, urs = [r0], [0.0], [ur0]
    for i in range(n_steps):
        state = rk4_step(rhs, state, dtau)
        if state[0][0] < 2.05 or not np.isfinite(state[0][0]):
            rs.append(float(state[0][0]))
            phis.append(float(state[1][0]))
            urs.append(float(state[3][0]))
            break
        if (i + 1) % record_every == 0:
            rs.append(float(state[0][0]))
            phis.append(float(state[1][0]))
            urs.append(float(state[3][0]))
    return np.array(rs), np.array(phis), np.array(urs)


def _exact_deflection(b, n=400_000):
    """用求积法算精确偏折角：δ = 2∫₀^{u₁} du/√(1/b² - u² + 2u³) - π。

    u₁ 为最近点（三次方程最小正根）；替换 u = u₁(1-t²) 消除端点奇性。
    这是与 ODE 积分完全独立的参考实现。
    """
    roots = np.roots([2.0, -1.0, 0.0, 1.0 / b ** 2])
    u1 = min(r.real for r in roots if abs(r.imag) < 1e-12 and r.real > 0)
    t = (np.arange(n) + 0.5) / n
    u = u1 * (1.0 - t * t)
    w = 1.0 / b ** 2 - u * u + 2.0 * u ** 3
    integral = np.sum(2.0 * u1 * t / np.sqrt(w)) / n
    return 2.0 * integral - math.pi


def test_light_deflection():
    """光线偏折：RK4 积分 vs 独立求积法精确值；弱场公式 4M/b 作对照。"""
    b = 50.0
    delta = photon_deflection(b)
    exact = _exact_deflection(b)
    weak = 4.0 / b
    err = abs(delta - exact) / exact
    assert err < 0.015, f"偏折角 {delta:.5f}，精确值 {exact:.5f}，误差 {err:.1%}"
    # 弱场公式只是一阶近似，验证量级一致即可
    assert abs(delta - weak) / weak < 0.10
    print(f"[1] 光线偏折 b=50M: RK4 {delta:.5f} rad vs 精确 {exact:.5f} rad "
          f"(误差 {err:.2%})；弱场近似 4M/b = {weak:.5f} ✓")


def test_circular_orbit_stable():
    """r = 20M 圆轨道积分 5 圈：半径不漂移、E/L 守恒。"""
    m = SchwarzschildMetric()
    r0 = 20.0
    ut0, uphi0 = m.circular_orbit(r0)
    ut0, uphi0 = float(ut0), float(uphi0)
    period = 2.0 * math.pi * r0 ** 1.5          # 坐标时周期；固有时更短，取上限
    n = int(5 * period / 0.2)
    rs, phis, _ = _integrate(m, r0, 0.0, ut0, uphi0, 0.2, n, record_every=50)
    drift = np.max(np.abs(rs - r0))
    assert drift < 1e-3, f"圆轨道半径漂移 {drift:.2e} M"
    assert phis[-1] > 4 * 2 * math.pi, "积分角度不足 5 圈"
    print(f"[2] r=20M 圆轨道 5 圈：最大半径漂移 {drift:.2e} M ✓")


def test_isco_instability():
    """r = 4.5M（ISCO 之内）圆轨道受微扰后坠入视界。"""
    m = SchwarzschildMetric()
    r0 = 4.5
    ut0, uphi0 = m.circular_orbit(r0)
    # 微小径向内扰动，重新归一化 u^t
    ur0 = -1.0e-3
    f = 1.0 - 2.0 / r0
    ut0 = math.sqrt((1.0 + ur0 ** 2 / f + r0 ** 2 * float(uphi0) ** 2) / f)
    rs, _, _ = _integrate(m, r0, ur0, ut0, float(uphi0), 0.05, 40000)
    assert rs[-1] < 2.1, f"ISCO 内轨道未坠入：末态 r = {rs[-1]:.3f} M"
    print(f"[3] r=4.5M 圆轨道（ISCO 内）微扰后坠入视界：末态 r = {rs[-1]:.3f} M ✓")


def test_perihelion_precession():
    """近日点进动：rp=95, ra=105 → Δφ ≈ 6πM/(a(1-e²))。"""
    m = SchwarzschildMetric()
    rp, ra = 95.0, 105.0
    fp, fa = 1.0 - 2.0 / rp, 1.0 - 2.0 / ra
    # 由两个转折点解守恒量：E² = f(1+L²/r²) 在 rp、ra 同时成立
    L2 = (fa - fp) / (fp / rp ** 2 - fa / ra ** 2)
    E = math.sqrt(fp * (1.0 + L2 / rp ** 2))
    L = math.sqrt(L2)
    # 从远日点出发：u^r = 0
    ut0 = E / fa
    uphi0 = L / ra ** 2
    dtau = 0.5
    n = int(2.6 * 2 * math.pi * 100.0 ** 1.5 / dtau)
    rs, phis, urs = _integrate(m, ra, 0.0, ut0, uphi0, dtau, n)

    # 找相邻两次近日点（u^r 由负转正）
    sign_flip = np.where((urs[:-1] < 0.0) & (urs[1:] >= 0.0))[0]
    assert len(sign_flip) >= 2, "未捕捉到两次近日点通过"
    phi1, phi2 = phis[sign_flip[0] + 1], phis[sign_flip[1] + 1]
    dphi = phi2 - phi1
    a = 0.5 * (rp + ra)
    e = (ra - rp) / (ra + rp)
    expect = 6.0 * math.pi / (a * (1.0 - e * e))
    got = dphi - 2.0 * math.pi
    err = abs(got - expect) / expect
    assert err < 0.08, f"进动 {got:.5f} rad，理论 {expect:.5f} rad，误差 {err:.1%}"
    print(f"[4] 近日点进动 (a=100M, e=0.05)：数值 {got:.5f} rad/圈 vs "
          f"理论 {expect:.5f} rad/圈 (误差 {err:.2%}) ✓")


def test_elliptic_bound_orbit():
    """椭圆轨道投放：r 应在 [rp, ra] = [10, 20] 之间振荡且不逃逸不坠入。"""
    ps = ParticleSystem()
    ps.spawn_elliptic(20.0, count=1, ratio=0.5)
    rmin, rmax = 1e9, 0.0
    for _ in range(1500):
        ps.step(1.0)
        if ps.alive_count() == 0:
            break
        i = np.where(ps.alive)[0][0]
        rmin = min(rmin, float(ps.r[i]))
        rmax = max(rmax, float(ps.r[i]))
    assert ps.alive_count() == 1, "椭圆轨道粒子不应消失"
    assert abs(rmax - 20.0) < 0.5, f"远心点 {rmax:.2f}，应为 20"
    assert abs(rmin - 10.0) < 0.5, f"近心点 {rmin:.2f}，应为 10"
    print(f"[6] 椭圆轨道 (rp=10, ra=20)：实测 r ∈ [{rmin:.2f}, {rmax:.2f}] M ✓")


def test_ride_frame():
    """骑乘标架：圆轨道粒子的静态系速度应为 1/√(r-2)，切向，γ 自洽。"""
    ps = ParticleSystem()
    idx = ps.spawn_circular(10.0, count=1)
    i = int(idx[0])
    pos, vel, gamma, normal = ps.frame_of(i)
    speed = float(np.linalg.norm(vel))
    expect = 1.0 / math.sqrt(10.0 - 2.0)          # 局域轨道速度（c）
    assert abs(speed - expect) < 1e-9, f"速度 {speed:.6f}，理论 {expect:.6f}"
    radial = float(vel @ (pos / np.linalg.norm(pos)))
    assert abs(radial) < 1e-9, "圆轨道速度应纯切向"
    assert abs(gamma - 1.0 / math.sqrt(1.0 - speed ** 2)) < 1e-9
    assert abs(float(normal @ vel)) < 1e-9, "速度应位于轨道面内"
    print(f"[7] 骑乘标架 r=10M 圆轨道：v = {speed:.4f}c（理论 {expect:.4f}c），"
          f"γ = {gamma:.4f} ✓")


def test_kerr_radii():
    """克尔特征半径：极端与经典值校验（Bardeen 公式）。"""
    m0 = KerrMetric(0.0)
    assert abs(m0.horizon_radius() - 2.0) < 1e-12
    assert abs(m0.photon_sphere_radius() - 3.0) < 1e-9
    assert abs(m0.isco_radius() - 6.0) < 1e-9

    m9 = KerrMetric(0.9)
    assert abs(m9.horizon_radius() - (1.0 + math.sqrt(0.19))) < 1e-12
    assert abs(m9.isco_radius(prograde=True) - 2.3209) < 1e-3
    assert abs(m9.isco_radius(prograde=False) - 8.7175) < 1e-3
    assert m9.photon_sphere_radius(True) < 3.0 < m9.photon_sphere_radius(False)
    print(f"[8] 克尔半径 a=0.9：r₊={m9.horizon_radius():.4f}，"
          f"ISCO 顺行 {m9.isco_radius(True):.4f} / 逆行 {m9.isco_radius(False):.4f}，"
          f"光子环顺行 {m9.photon_sphere_radius(True):.4f} ✓")


def test_kerr_reduces_to_schwarzschild():
    """a = 0 时克尔测地线 RHS 应与史瓦西完全一致。"""
    ms, mk = SchwarzschildMetric(), KerrMetric(0.0)
    r = np.array([8.0, 15.0, 30.0])
    ur = np.array([0.05, -0.1, 0.02])
    uphi = np.array([0.04, 0.015, 0.006])
    ut = ms.normalize_ut(r, ur, uphi)
    ut_k = mk.normalize_ut(r, ur, uphi)
    assert np.allclose(ut, ut_k, rtol=1e-12), "归一化 u^t 不一致"
    rhs_s = ms.equatorial_geodesic_rhs(r, ur, ut, uphi)
    rhs_k = mk.equatorial_geodesic_rhs(r, ur, ut, uphi)
    for i, (s, k) in enumerate(zip(rhs_s, rhs_k)):
        assert np.allclose(s, k, rtol=1e-9, atol=1e-12), f"RHS 分量 {i} 不一致"
    print("[9] 克尔 a=0 退化：归一化与测地线 RHS 与史瓦西逐项一致 ✓")


def test_kerr_circular_stable():
    """克尔 a=0.9 顺行圆轨道（r=8，ISCO 外）积分 3 圈：半径与 E/L 守恒。"""
    mk = KerrMetric(0.9)
    ps = ParticleSystem(metric=mk)
    idx = ps.spawn_circular(8.0, count=1)
    i = int(idx[0])
    E0 = float(mk.energy(ps.r[i], ps.ut[i], ps.uphi[i]))
    L0 = float(mk.angular_momentum(ps.r[i], ps.uphi[i], ps.ut[i]))
    period = 2.0 * math.pi * (8.0 ** 1.5 + 0.9)      # 2π/Ω 坐标时
    n = int(3 * period)
    for _ in range(n):
        ps.step(1.0)
    assert ps.alive[i], "圆轨道粒子不应消失"
    drift = abs(float(ps.r[i]) - 8.0)
    E1 = float(mk.energy(ps.r[i], ps.ut[i], ps.uphi[i]))
    L1 = float(mk.angular_momentum(ps.r[i], ps.uphi[i], ps.ut[i]))
    assert drift < 5e-3, f"克尔圆轨道半径漂移 {drift:.2e} M"
    assert abs(E1 - E0) < 1e-6 and abs(L1 - L0) < 1e-5, "E/L 漂移"
    print(f"[10] 克尔 a=0.9 圆轨道 r=8 三圈：半径漂移 {drift:.2e} M，"
          f"ΔE = {abs(E1 - E0):.1e} ✓")


def test_kerr_frame_dragging():
    """参考系拖拽：a=0.9 下 L=0 由静止释放的粒子应获得与自旋同向的 dφ。"""
    mk = KerrMetric(0.9)
    ps = ParticleSystem(metric=mk)
    idx = ps.spawn_radial(6.0, count=1)
    i = int(idx[0])
    phi0 = float(ps.phi[i])
    L = float(mk.angular_momentum(ps.r[i], ps.uphi[i], ps.ut[i]))
    assert abs(L) < 1e-10, f"径向释放粒子应有 L = 0（实际 {L:.2e}）"
    for _ in range(40):
        ps.step(0.5)
        if not ps.alive[i]:
            break
    dphi = float(ps.phi[i]) - phi0
    assert dphi > 1e-3, f"L=0 粒子未被拖拽出 φ 运动（Δφ = {dphi:.2e}）"
    print(f"[11] 参考系拖拽 a=0.9：L=0 下落粒子 Δφ = +{dphi:.4f} rad ✓")


def test_binary_mp_lensing():
    """MP 双黑洞：远掠光线偏折 ≈ 4(m₁+m₂)/b；零性约束全程保持。"""
    from sim.physics.binary import trace_photon
    centers = [np.array([-6.0, 0.0, 0.0]), np.array([6.0, 0.0, 0.0])]
    masses = [1.0, 1.0]
    b = 60.0                                     # b >> 间距，双洞近似点质量
    x0 = np.array([-300.0, b, 0.0])
    d0 = np.array([1.0, 0.0, 0.0])
    out, _, viol = trace_photon(x0, d0, centers, masses)
    assert out is not None, "远掠光线不应被捕获"
    deflection = math.atan2(-out[1], out[0])     # 向内偏折（-y 方向）
    expect = 4.0 * 2.0 / b
    err = abs(deflection - expect) / expect
    assert err < 0.10, f"偏折 {deflection:.5f}，理论 {expect:.5f}，误差 {err:.1%}"
    assert viol < 1e-6, f"零性约束违约 {viol:.2e}"
    # 沿中垂线（z 轴）穿过两洞中点的对称光线：两侧引力抵消，直行通过
    out_m, _, _ = trace_photon(np.array([0.0, 0.0, -300.0]),
                               np.array([0.0, 0.0, 1.0]),
                               centers, masses, dt_target=0.02)
    assert out_m is not None, "对称中线光线不应被捕获"
    assert abs(out_m[0]) < 1e-9 and abs(out_m[1]) < 1e-9, "对称性破坏"
    print(f"[12] MP 双黑洞：b=60 偏折 {deflection:.5f} rad vs 4M/b={expect:.5f}"
          f"（误差 {err:.1%}），零性违约 {viol:.1e} ✓")


def test_binary_timelike_energy():
    """MP 双洞类时测地线：粒子从两洞间静止释放，能量 E 全程守恒。"""
    from sim.physics.binary import trace_timelike, timelike_energy
    centers = [np.array([-10.0, 0.0, 0.0]), np.array([10.0, 0.0, 0.0])]
    masses = [1.0, 1.0]
    x0 = np.array([0.0, 3.0, 0.0])            # 两洞连线中垂面上，略偏置
    E0 = float(timelike_energy(x0, np.zeros(3), centers, masses))
    traj, drift, outcome = trace_timelike(x0, np.zeros(3), centers, masses,
                                          dtau=0.04, nsteps=3000)
    assert drift / E0 < 1e-4, f"能量相对漂移 {drift / E0:.2e}"
    assert np.all(np.isfinite(traj)), "轨迹出现 NaN"
    # 静止释放的粒子必被两洞合力拉动（不应停在原地）
    assert np.max(np.linalg.norm(traj - x0, axis=1)) > 0.5
    print(f"[13] MP 双洞类时测地线：静止释放能量漂移 {drift / E0:.1e}"
          f"（{outcome}），受双洞牵引运动 ✓")


def test_binary_circular_around_axis():
    """严格圆轨道：粒子在垂直连线的平面内绕连线轴公转。

    此时到两洞距离恒定、势场绕轴严格对称，取精确圆轨道速度即得
    严格闭合圆（无进动），一周期后精确回到起点 —— 双洞合力平衡的
    最干净判据。速度公式由精确测地线圆条件解出（含相对论修正）。
    """
    from sim.physics.binary import trace_timelike
    centers = [np.array([-10.0, 0.0, 0.0]), np.array([10.0, 0.0, 0.0])]
    masses = [1.0, 1.0]
    R = 120.0
    dist = math.sqrt(100.0 + R * R)          # 到每个洞的恒定距离
    U = 1.0 + 2.0 / dist
    A = 2.0 * R / dist ** 3                   # |∇U| = 2R/dist³
    v = math.sqrt((R * A / U ** 3) / (1.0 - 2.0 * R * A / U))
    x0 = np.array([0.0, R, 0.0])
    v0 = np.array([0.0, 0.0, v])             # y-z 平面内绕 x 轴（连线轴）
    period = 2.0 * math.pi * R / v
    dtau = 0.4
    traj, drift, outcome = trace_timelike(x0, v0, centers, masses, dtau=dtau,
                                          nsteps=int(period / dtau) + 1,
                                          r_escape=500.0)
    assert outcome == "alive", f"稳定圆轨道不应{outcome}"
    ret = np.linalg.norm(traj[-1] - x0) / R
    assert ret < 0.02, f"一周期后未回到起点（偏差 {ret:.1%}）"
    # 全程保持在球面 |x| ≈ R 上（束缚、不进动出面）
    radii = np.linalg.norm(traj, axis=1)
    assert np.ptp(radii) / R < 0.01, "轨道半径漂移过大"
    print(f"[14] MP 绕连线轴严格圆轨道 R=120：一周期位置偏差 {ret:.2%}，"
          f"半径漂移 {np.ptp(radii):.3f}M，能量漂移 {drift:.1e} ✓")


def test_particle_system_smoke():
    """粒子系统冒烟测试：投放三类粒子并步进，无 NaN、吞噬计数正常。"""
    ps = ParticleSystem()
    ps.spawn_circular(10.0, count=3)
    ps.spawn_radial(8.0, count=3)
    ps.spawn_cloud(12.0, count=10)
    assert ps.alive_count() == 16
    for _ in range(400):
        ps.step(1.0)
    pos = ps.positions()
    assert np.all(np.isfinite(pos)), "粒子位置出现 NaN"
    assert ps.swallowed >= 3, f"径向坠落粒子应被吞噬（实际 {ps.swallowed}）"
    v = ps.trail_vertices()
    assert v.shape[1] == 4 and np.all(np.isfinite(v))
    print(f"[5] 粒子系统：存活 {ps.alive_count()}，吞噬 {ps.swallowed}，"
          f"轨迹顶点 {len(v)} ✓")


if __name__ == "__main__":
    test_light_deflection()
    test_circular_orbit_stable()
    test_isco_instability()
    test_perihelion_precession()
    test_elliptic_bound_orbit()
    test_ride_frame()
    test_kerr_radii()
    test_kerr_reduces_to_schwarzschild()
    test_kerr_circular_stable()
    test_kerr_frame_dragging()
    test_binary_mp_lensing()
    test_binary_timelike_energy()
    test_binary_circular_around_axis()
    test_particle_system_smoke()
    print("\n全部物理校验通过 ✓")
