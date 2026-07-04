"""粒子透镜求解器（lens_solve.vert）数值校验。

用 standalone OpenGL 上下文运行 GPU 求解器，与独立的 Python
参考实现（同一 RK4 格式 + 二分）对比视方向；并检查物理约束：
黑洞背后的源，其像必然出现在光影（临界撞击参数）之外。

需要 GPU；无 GL 环境时跳过（退出码 0，打印 SKIP）。
"""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SHADER = ROOT / "sim" / "render" / "shaders" / "lens_solve.vert"
STEPS = 64


def _integrate_py(u0, theta, psi):
    """Python 参考：与着色器完全相同的 RK4 积分。"""
    u = u0
    du = u0 * math.cos(theta) / math.sin(theta)
    h = psi / STEPS
    for _ in range(STEPS):
        k1u, k1d = du, 3 * u * u - u
        au, ad = u + 0.5 * h * k1u, du + 0.5 * h * k1d
        k2u, k2d = ad, 3 * au * au - au
        bu, bd = u + 0.5 * h * k2u, du + 0.5 * h * k2d
        k3u, k3d = bd, 3 * bu * bu - bu
        cu, cd = u + h * k3u, du + h * k3d
        k4u, k4d = cd, 3 * cu * cu - cu
        u += h * (k1u + 2 * k2u + 2 * k3u + k4u) / 6
        du += h * (k1d + 2 * k2d + 2 * k3d + k4d) / 6
        if u > 0.55:
            return 10.0
        if u < 1e-7:
            return 1e-7
    return u


def _solve_theta_py(rc, rs, psi):
    u0, ut = 1.0 / rc, 1.0 / rs
    lo, hi = 0.015, math.pi - 0.015
    for _ in range(18):
        th = 0.5 * (lo + hi)
        if _integrate_py(u0, th, psi) > ut:
            lo = th
        else:
            hi = th
    return 0.5 * (lo + hi)


def test_lens_solver_vs_reference():
    try:
        import moderngl
        ctx = moderngl.create_context(standalone=True)
    except Exception as e:  # noqa: BLE001
        print(f"SKIP：无法创建 standalone GL 上下文（{e}）")
        return

    prog = ctx.program(vertex_shader=SHADER.read_text(encoding="utf-8"),
                       varyings=["v_result"])

    cam = np.array([28.0, 0.0, 0.0])
    rc = 28.0

    # 测试配置：黑洞侧后方、正后方附近、侧面、相机同侧
    sources = np.array([
        [-10.0, 0.0, 3.0],     # 背后偏侧（强透镜区）
        [-12.0, 2.0, 1.5],     # 背后偏上
        [0.0, 0.0, 10.0],      # 正侧面
        [10.0, 4.0, 0.0],      # 相机同侧
        [-6.0, 0.0, 1.0],      # 背后很近（更强弯折）
    ])
    vels = np.zeros_like(sources)

    prog["u_cam_pos"].value = tuple(cam)
    prog["u_lensing"].value = 1.0
    src = np.concatenate([sources, vels], axis=1).astype(np.float32)
    src_buf = ctx.buffer(src.tobytes())
    dst_buf = ctx.buffer(reserve=len(sources) * 16)
    vao = ctx.vertex_array(prog, [(src_buf, "3f 3f", "in_pos", "in_vel")])
    vao.transform(dst_buf, mode=moderngl.POINTS, vertices=len(sources))
    res = np.frombuffer(dst_buf.read(), dtype=np.float32).reshape(-1, 4)

    # 光影临界视角：sinθ_crit = b_crit·√f_c / rc，b_crit = 3√3
    sin_crit = 3.0 * math.sqrt(3.0) * math.sqrt(1.0 - 2.0 / rc) / rc
    theta_crit = math.asin(sin_crit)

    ph = cam / rc
    for i, s in enumerate(sources):
        rs = float(np.linalg.norm(s))
        xh = s / rs
        psi = math.acos(float(np.clip(ph @ xh, -1, 1)))
        theta_ref = _solve_theta_py(rc, rs, psi)
        d = res[i, :3]
        theta_gpu = math.acos(float(np.clip(-d @ ph, -1, 1)))
        err = abs(theta_gpu - theta_ref)
        assert err < 2e-3, (f"源 {s}：GPU θ={theta_gpu:.5f} vs "
                            f"参考 θ={theta_ref:.5f}（差 {err:.1e}）")
        # 物理约束：任何外部源的主像都在光影之外
        assert theta_gpu > theta_crit - 1e-3, \
            f"源 {s} 的像落入光影内（θ={theta_gpu:.4f} < {theta_crit:.4f}）"
        # 频移因子应为有限正数
        assert 0.0 < res[i, 3] < 3.5
        print(f"[{i + 1}] 源 r={rs:5.1f}M ψ={math.degrees(psi):6.1f}° → "
              f"视角 θ={math.degrees(theta_gpu):6.2f}°"
              f"（参考 {math.degrees(theta_ref):6.2f}°，g={res[i, 3]:.3f}）✓")

    # 背后的源（ψ 大）应比无透镜时显著外移
    s = sources[0]
    rs = float(np.linalg.norm(s))
    psi = math.acos(float(np.clip(ph @ (s / rs), -1, 1)))
    d_straight = (s - cam) / np.linalg.norm(s - cam)
    theta_straight = math.acos(float(np.clip(-d_straight @ ph, -1, 1)))
    theta_gpu = math.acos(float(np.clip(-res[0, :3] @ ph, -1, 1)))
    assert theta_gpu > theta_straight * 1.5, "强透镜区视位置外移不明显，疑似未生效"
    print(f"[6] 强透镜外移：直线视角 {math.degrees(theta_straight):.2f}° → "
          f"透镜视角 {math.degrees(theta_gpu):.2f}° ✓")
    print("\n粒子透镜求解器校验通过 ✓")


if __name__ == "__main__":
    test_lens_solver_vs_reference()
