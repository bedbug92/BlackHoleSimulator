"""测地线数值积分器：向量化 RK4 + 光线（Binet 方程）积分。"""
import math


def rk4_step(rhs, state, dtau):
    """对 state（数组序列）做一步 RK4；dtau 可为标量或逐元素数组。"""
    k1 = rhs(*state)
    s2 = [s + 0.5 * dtau * d for s, d in zip(state, k1)]
    k2 = rhs(*s2)
    s3 = [s + 0.5 * dtau * d for s, d in zip(state, k2)]
    k3 = rhs(*s3)
    s4 = [s + dtau * d for s, d in zip(state, k3)]
    k4 = rhs(*s4)
    return [s + (dtau / 6.0) * (a + 2.0 * b + 2.0 * c + d)
            for s, a, b, c, d in zip(state, k1, k2, k3, k4)]


def photon_deflection(b, r0=1.0e6, dphi=1.0e-3):
    """积分光线 Binet 方程 u'' + u = 3Mu²（M = 1），返回总偏折角（弧度）。

    与渲染着色器使用同一方程，是着色器光线物理的参考实现。
    弱场极限应满足偏折角 δ ≈ 4M/b。撞击参数 b < 3√3 M 时光线被捕获。
    """
    u = 1.0 / r0
    up = math.sqrt(max(0.0, 1.0 / (b * b) - u * u + 2.0 * u ** 3))
    phi = 0.0
    u_start = u
    max_phi = 4.0 * math.pi
    escaped = False
    while phi < max_phi:
        # RK4：y = (u, u')，y' = (u', 3u² - u)
        k1u, k1p = up, 3.0 * u * u - u
        u2, p2 = u + 0.5 * dphi * k1u, up + 0.5 * dphi * k1p
        k2u, k2p = p2, 3.0 * u2 * u2 - u2
        u3, p3 = u + 0.5 * dphi * k2u, up + 0.5 * dphi * k2p
        k3u, k3p = p3, 3.0 * u3 * u3 - u3
        u4, p4 = u + dphi * k3u, up + dphi * k3p
        k4u, k4p = p4, 3.0 * u4 * u4 - u4
        u += dphi * (k1u + 2.0 * k2u + 2.0 * k3u + k4u) / 6.0
        up += dphi * (k1p + 2.0 * k2p + 2.0 * k3p + k4p) / 6.0
        phi += dphi
        if u > 0.5:
            raise ValueError(f"b = {b} 的光线被黑洞捕获（b_crit = 3√3 ≈ 5.196）")
        if up < 0.0 and u <= u_start:
            escaped = True
            break
    if not escaped:
        raise ValueError("光线未在 4π 内逃逸（过于接近光子球临界轨道）")
    # 无引力的直线在相同起止半径之间扫过的角度为 π - 2·asin(b·u0)
    return phi - (math.pi - 2.0 * math.asin(min(1.0, b * u_start)))
