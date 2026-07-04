"""黑洞 3D 视口：QOpenGLWidget 承载 moderngl 渲染。

渲染流程（HDR 管线）：
1. 光线积分着色器 → 16F HDR 离屏 FBO（按分辨率缩放，保证帧率）
2. 亮部提取（1/4 分辨率）→ 两轮可分离高斯模糊 → 泛光贴图
3. 合成：场景 + 泛光 → 色调映射 → gamma → 抖动，输出到屏幕
4. 叠加粒子点与轨迹：经 LensedParticleLayer（transform feedback）
   解出引力透镜视位置与频移颜色后绘制，与背景透镜画面一致
"""
from pathlib import Path

import moderngl
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from ..physics.binary import centers_of
from . import shader_dir
from .lensing import LensedParticleLayer

SHADER_DIR = shader_dir()


def _load(name):
    return (SHADER_DIR / name).read_text(encoding="utf-8")


def _set(prog, name, value):
    """设置 uniform；被编译器优化掉的 uniform 静默跳过。"""
    try:
        prog[name].value = value
    except KeyError:
        pass


class BlackHoleWidget(QOpenGLWidget):
    def __init__(self, camera, particles, params, parent=None):
        super().__init__(parent)
        self.camera = camera
        self.particles = particles
        self.params = params
        self.ctx = None
        self._fbos = None
        self._fbo_size = (0, 0)
        self._last_mouse = None
        self.bloom_strength = 0.85
        self.binary_particles = None    # 由主窗口注入（双黑洞间测试粒子）
        self.setMinimumSize(480, 360)
        self.setFocusPolicy(Qt.ClickFocus)

    # ---------- OpenGL ----------
    def initializeGL(self):
        self.ctx = moderngl.create_context()
        self.scene_prog = self.ctx.program(
            vertex_shader=_load("fullscreen.vert"),
            fragment_shader=_load("blackhole.frag"))
        self.bright_prog = self.ctx.program(
            vertex_shader=_load("fullscreen.vert"),
            fragment_shader=_load("bright.frag"))
        self.blur_prog = self.ctx.program(
            vertex_shader=_load("fullscreen.vert"),
            fragment_shader=_load("blur.frag"))
        self.compose_prog = self.ctx.program(
            vertex_shader=_load("fullscreen.vert"),
            fragment_shader=_load("compose.frag"))
        quad = np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype=np.float32)
        self.quad_vbo = self.ctx.buffer(quad.tobytes())
        self.scene_vao = self.ctx.vertex_array(
            self.scene_prog, [(self.quad_vbo, "2f", "in_pos")])
        self.bright_vao = self.ctx.vertex_array(
            self.bright_prog, [(self.quad_vbo, "2f", "in_pos")])
        self.blur_vao = self.ctx.vertex_array(
            self.blur_prog, [(self.quad_vbo, "2f", "in_pos")])
        self.compose_vao = self.ctx.vertex_array(
            self.compose_prog, [(self.quad_vbo, "2f", "in_pos")])

        self.trail_prog = self.ctx.program(
            vertex_shader=_load("trail.vert"),
            fragment_shader=_load("trail.frag"))
        self.point_prog = self.ctx.program(
            vertex_shader=_load("particle.vert"),
            fragment_shader=_load("particle.frag"))
        self.trail_vbo = self.ctx.buffer(reserve=4 * 1024 * 1024, dynamic=True)
        self.point_vbo = self.ctx.buffer(reserve=128 * 1024, dynamic=True)
        self.trail_vao = self.ctx.vertex_array(
            self.trail_prog,
            [(self.trail_vbo, "3f 1f 3f", "in_pos", "in_alpha", "in_color")])
        self.point_vao = self.ctx.vertex_array(
            self.point_prog,
            [(self.point_vbo, "3f 3f", "in_pos", "in_color")])
        self.lens_layer = LensedParticleLayer(
            self.ctx, self.particles.MAX, self.particles.TRAIL)

    def _ensure_fbos(self, w, h):
        if self._fbo_size == (w, h) and self._fbos is not None:
            return
        if self._fbos is not None:
            for obj in self._fbos.values():
                obj.release()

        def hdr_target(tw, th):
            tex = self.ctx.texture((tw, th), 4, dtype="f2")
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            tex.repeat_x = tex.repeat_y = False
            return tex, self.ctx.framebuffer(color_attachments=[tex])

        bw, bh = max(8, w // 4), max(8, h // 4)
        f = {}
        f["scene_tex"], f["scene_fbo"] = hdr_target(w, h)
        f["bloom_a_tex"], f["bloom_a_fbo"] = hdr_target(bw, bh)
        f["bloom_b_tex"], f["bloom_b_fbo"] = hdr_target(bw, bh)
        self._fbos = f
        self._bloom_size = (bw, bh)
        self._fbo_size = (w, h)

    def paintGL(self):
        p = self.params
        dpr = self.devicePixelRatioF()
        w = max(16, int(self.width() * dpr))
        h = max(16, int(self.height() * dpr))
        sw = max(16, int(w * p.res_scale))
        sh = max(16, int(h * p.res_scale))
        self._ensure_fbos(sw, sh)
        f = self._fbos

        pos, right, up, fwd = self.camera.basis()
        prog = self.scene_prog
        _set(prog, "u_resolution", (float(sw), float(sh)))
        _set(prog, "u_cam_pos", tuple(pos))
        _set(prog, "u_cam_right", tuple(right))
        _set(prog, "u_cam_up", tuple(up))
        _set(prog, "u_cam_fwd", tuple(fwd))
        _set(prog, "u_tan_half_fov", self.camera.tan_half_fov)
        _set(prog, "u_time", p.sim_time)
        mode = {"orbit": 0, "infall": 1, "ride": 2}[self.camera.mode]
        # 运动相机可深入强场区，光线绕行更多，保证最低步数预算
        _set(prog, "u_max_steps", max(int(p.max_steps), 320) if mode
             else int(p.max_steps))
        _set(prog, "u_disk_inner", p.disk_inner)
        _set(prog, "u_disk_outer", p.disk_outer)
        _set(prog, "u_disk_bright", p.disk_bright)
        _set(prog, "u_lensing", 1.0 if p.lensing else 0.0)
        _set(prog, "u_doppler", 1.0 if p.doppler else 0.0)
        _set(prog, "u_redshift", 1.0 if p.redshift else 0.0)
        _set(prog, "u_disk_on", 1.0 if p.disk_on else 0.0)
        _set(prog, "u_spin", p.spin)
        _set(prog, "u_cam_mode", mode)
        _set(prog, "u_cam_v", self.camera.infall_speed if mode == 1 else 0.0)
        _set(prog, "u_cam_vel",
             tuple(self.camera.ride_vel) if mode == 2 else (0.0, 0.0, 0.0))
        # 双黑洞渲染只看 binary_on（骑乘时也走 MP 积分，从粒子位置看双洞）；
        # infall 对双洞无意义，UI 已禁用。
        binary = p.binary_on
        _set(prog, "u_binary", 1.0 if binary else 0.0)
        if binary:
            x1, m1, x2, m2 = centers_of(p)
            _set(prog, "u_bh1_pos", tuple(x1))
            _set(prog, "u_bh2_pos", tuple(x2))
            _set(prog, "u_bh1_m", m1)
            _set(prog, "u_bh2_m", m2)
            _set(prog, "u_binary_tidal", p.binary_tidal)
            _set(prog, "u_bh1_tint", tuple(p.binary_tint1))
            _set(prog, "u_bh2_tint", tuple(p.binary_tint2))
            # 外部观察（orbit）时把测试粒子送入着色器透镜；骑乘时不画
            # （你就是粒子，不画自己），置 0
            if p.show_particles and self.camera.mode == "orbit":
                self._set_binary_particles(prog)
            else:
                _set(prog, "u_bp_count", 0)
        else:
            _set(prog, "u_bp_count", 0)

        self.ctx.disable(moderngl.BLEND)

        # 1. HDR 场景
        f["scene_fbo"].use()
        self.scene_vao.render(moderngl.TRIANGLE_STRIP)

        # 2. 亮部提取 → 两轮可分离高斯模糊（1/4 分辨率）
        bw, bh = self._bloom_size
        f["bloom_a_fbo"].use()
        f["scene_tex"].use(0)
        _set(self.bright_prog, "u_tex", 0)
        self.bright_vao.render(moderngl.TRIANGLE_STRIP)
        _set(self.blur_prog, "u_tex", 0)
        for _ in range(2):
            f["bloom_b_fbo"].use()
            f["bloom_a_tex"].use(0)
            _set(self.blur_prog, "u_dir", (1.0 / bw, 0.0))
            self.blur_vao.render(moderngl.TRIANGLE_STRIP)
            f["bloom_a_fbo"].use()
            f["bloom_b_tex"].use(0)
            _set(self.blur_prog, "u_dir", (0.0, 1.0 / bh))
            self.blur_vao.render(moderngl.TRIANGLE_STRIP)

        # 3. 合成到屏幕：色调映射 + gamma + 抖动
        # （视口交给 use() 按帧缓冲真实尺寸设置，手工取整会差 1 像素留脏行）
        screen = self.ctx.detect_framebuffer(self.defaultFramebufferObject())
        screen.use()
        w, h = screen.size
        f["scene_tex"].use(0)
        f["bloom_a_tex"].use(1)
        _set(self.compose_prog, "u_scene", 0)
        _set(self.compose_prog, "u_bloom", 1)
        _set(self.compose_prog, "u_bloom_strength", self.bloom_strength)
        self.compose_vao.render(moderngl.TRIANGLE_STRIP)

        # 单黑洞粒子层（LensedParticleLayer，透镜视位置）；双黑洞的粒子
        # 已在着色器中作为发光球被 MP 光线积分透镜渲染，无需直线叠加。
        if p.show_particles and mode == 0 and not binary:
            self._draw_particles(w, h)

    def _draw_particles(self, w, h):
        # GPU 求解透镜视位置 + 频移颜色（与场景「引力透镜」开关联动）
        heads, trails = self.lens_layer.update(
            self.camera, self.particles, self.params.lensing)
        if len(heads) == 0:
            return
        mvp = self.camera.view_proj(w / h)
        mvp_bytes = mvp.T.copy().tobytes()      # 列主序上传

        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE)
        self.ctx.enable(moderngl.PROGRAM_POINT_SIZE)

        if len(trails):
            self.trail_prog["u_mvp"].write(mvp_bytes)
            data = trails.tobytes()
            if len(data) > self.trail_vbo.size:
                self.trail_vbo.orphan(len(data))
            self.trail_vbo.write(data)
            self.trail_vao.render(moderngl.LINES, vertices=len(trails))

        self.point_prog["u_mvp"].write(mvp_bytes)
        data = heads.tobytes()
        if len(data) > self.point_vbo.size:
            self.point_vbo.orphan(len(data))
        self.point_vbo.write(data)
        self.point_vao.render(moderngl.POINTS, vertices=len(heads))

        self.ctx.disable(moderngl.BLEND)

    def _set_binary_particles(self, prog):
        """把双洞测试粒子作为发光球上传给着色器（≤32，获完整 MP 透镜）。"""
        bp = self.binary_particles
        heads = bp.head_vertices() if bp is not None else np.zeros((0, 6))
        n = min(len(heads), 32)
        _set(prog, "u_bp_count", n)
        if n == 0:
            return
        pos = np.zeros((32, 3), dtype="f4")
        col = np.zeros((32, 3), dtype="f4")
        pos[:n] = heads[:n, :3]
        col[:n] = heads[:n, 3:]
        try:
            prog["u_bp_pos"].write(pos.tobytes())
            prog["u_bp_col"].write(col.tobytes())
        except KeyError:
            pass

    # ---------- 交互 ----------
    def mousePressEvent(self, ev):
        self._last_mouse = ev.position()

    def mouseMoveEvent(self, ev):
        if self._last_mouse is None:
            return
        d = ev.position() - self._last_mouse
        self._last_mouse = ev.position()
        if ev.buttons() & Qt.LeftButton:
            self.camera.rotate(d.x() * 0.008, d.y() * 0.008)
            self.update()

    def mouseReleaseEvent(self, ev):
        self._last_mouse = None

    def wheelEvent(self, ev):
        steps = ev.angleDelta().y() / 120.0
        self.camera.zoom(0.9 ** steps)
        self.update()
