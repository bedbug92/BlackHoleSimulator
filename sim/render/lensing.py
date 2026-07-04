"""粒子引力透镜层：GPU 求解视位置 + 视路径轨迹 + 频移着色。

对每个存活粒子，用 transform feedback 顶点着色器（lens_solve.vert，
与场景着色器同一 Binet 方程物理）解出其光学视方向与频移因子 g，
粒子头与轨迹按视位置绘制——粒子经过黑洞背后时，像沿黑影边缘滑过；
坠向视界时因 g → 0 变红变暗（"冻结"）。

轨迹记录的是视位置历史：相机移动后旧轨迹点会平滑失效并被新点替换。
"""
from pathlib import Path

import moderngl
import numpy as np

from . import shader_dir

SHADER_DIR = shader_dir()

_RED = np.array([1.0, 0.30, 0.12], dtype=np.float32)     # g→0 红移端
_BASE = np.array([0.85, 0.93, 1.00], dtype=np.float32)   # g=1 本色
_BLUE = np.array([0.45, 0.65, 1.00], dtype=np.float32)   # g>1 蓝移端


class LensedParticleLayer:
    def __init__(self, ctx, max_particles, trail_len):
        self.ctx = ctx
        self.max = max_particles
        self.trail_len = trail_len
        src = (SHADER_DIR / "lens_solve.vert").read_text(encoding="utf-8")
        self.prog = ctx.program(vertex_shader=src, varyings=["v_result"])
        self.src_buf = ctx.buffer(reserve=max_particles * 6 * 4, dynamic=True)
        self.dst_buf = ctx.buffer(reserve=max_particles * 4 * 4, dynamic=True)
        self.vao = ctx.vertex_array(
            self.prog, [(self.src_buf, "3f 3f", "in_pos", "in_vel")])
        self.trail = np.zeros((max_particles, trail_len, 3), dtype=np.float32)
        self._had = np.zeros(max_particles, dtype=bool)

    def update(self, camera, particles, lensing_on):
        """求解并推进视位置轨迹。

        返回 (heads, trail_verts)：
        heads (N, 6)：视位置 + RGB 颜色；trail_verts (S, 7)：位置 + 透明度 + RGB。
        """
        idx = np.where(particles.alive)[0]
        if len(idx) == 0:
            self._had[:] = False
            return (np.zeros((0, 6), dtype=np.float32),
                    np.zeros((0, 7), dtype=np.float32))

        pos = particles.positions()
        vel = particles.velocities()
        n = len(idx)

        cam_pos = camera.position().astype(np.float32)
        self.prog["u_cam_pos"].value = tuple(cam_pos)
        self.prog["u_lensing"].value = 1.0 if lensing_on else 0.0
        src = np.concatenate([pos, vel], axis=1).astype(np.float32)
        self.src_buf.write(src.tobytes())
        self.vao.transform(self.dst_buf, mode=moderngl.POINTS, vertices=n)
        res = np.frombuffer(self.dst_buf.read(size=n * 16),
                            dtype=np.float32).reshape(n, 4)

        dirs = res[:, :3]
        g = np.clip(res[:, 3], 0.0, 3.0)

        # 视位置 = 相机 + 视方向 × 真实距离（透视点渲染只需方向与深度感）
        dist = np.linalg.norm(pos - cam_pos[None, :], axis=1)
        apparent = cam_pos[None, :] + dirs * dist[:, None]

        # 频移着色：g<1 向红、g>1 向蓝，亮度 ∝ g³（相对论集束）
        t_red = np.clip(1.0 - g, 0.0, 1.0)[:, None]
        t_blue = np.clip(g - 1.0, 0.0, 1.0)[:, None]
        color = _BASE[None, :] * (1.0 - t_red - t_blue) \
            + _RED[None, :] * t_red + _BLUE[None, :] * t_blue
        color *= np.clip(g ** 3, 0.05, 1.6)[:, None]
        color = color.astype(np.float32)

        # 视位置轨迹环形缓冲（新出生粒子整条初始化，避免拖出发射线）
        newborn = idx[~self._had[idx]]
        if len(newborn):
            sel = ~self._had[idx]
            self.trail[newborn] = apparent[sel][:, None, :]
        self.trail[idx, 1:] = self.trail[idx, :-1]
        self.trail[idx, 0] = apparent
        self._had[:] = False
        self._had[idx] = True

        heads = np.concatenate([apparent, color], axis=1).astype(np.float32)

        # 轨迹线段：位置 + 透明度 + 颜色（颜色随头部频移，历史统一着色即可）
        a = self.trail[idx, :-1]
        b = self.trail[idx, 1:]
        m = a.shape[1]
        seg = np.empty((n, m, 2, 7), dtype=np.float32)
        seg[:, :, 0, :3] = a
        seg[:, :, 1, :3] = b
        fade = 1.0 - np.arange(m, dtype=np.float32) / m
        seg[:, :, 0, 3] = fade
        seg[:, :, 1, 3] = fade
        seg[:, :, :, 4:] = color[:, None, None, :]
        return heads, seg.reshape(-1, 7)
