"""主窗口：中央 3D 视口 + 左控制面板 + 右教学面板 + 底部轨道视图。"""
from PySide6.QtCore import QElapsedTimer, Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QDockWidget, QHBoxLayout, QMainWindow, QWidget)

from ..binary_particles import BinaryParticles
from ..params import SimParams
from ..particles import ParticleSystem
from ..physics.binary import centers_of
from ..physics.metric import KerrMetric, SchwarzschildMetric
from ..render.camera import OrbitCamera
from ..render.gl_widget import BlackHoleWidget
from .control_panel import ControlPanel
from .info_panel import InfoPanel
from .orbit_view import OrbitView, VeffPlot


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("黑洞模拟器 — 史瓦西时空")
        self.resize(1500, 950)

        self.params = SimParams()
        self.camera = OrbitCamera()
        self.particles = ParticleSystem()
        self.binary_particles = BinaryParticles()

        self.gl = BlackHoleWidget(self.camera, self.particles, self.params)
        self.gl.binary_particles = self.binary_particles
        self.setCentralWidget(self.gl)

        self.info = InfoPanel(self.params, self.camera)
        right = QDockWidget("教学面板", self)
        right.setWidget(self.info)
        right.setFeatures(QDockWidget.DockWidgetMovable
                          | QDockWidget.DockWidgetClosable)
        self.addDockWidget(Qt.RightDockWidgetArea, right)

        self.control = ControlPanel(self.params, self.particles,
                                    on_mass_change=self.info.refresh,
                                    on_infall=self._toggle_infall,
                                    on_ride=self._toggle_ride,
                                    on_spin=self._on_spin,
                                    on_binary=self._on_binary,
                                    on_binary_spawn=self._binary_spawn)
        self._ride_idx = None
        self._bride_idx = None      # 骑乘中的双洞粒子索引
        left = QDockWidget("控制面板", self)
        left.setWidget(self.control)
        left.setFeatures(QDockWidget.DockWidgetMovable
                         | QDockWidget.DockWidgetClosable)
        self.addDockWidget(Qt.LeftDockWidgetArea, left)

        bottom_body = QWidget()
        lay = QHBoxLayout(bottom_body)
        lay.setContentsMargins(2, 2, 2, 2)
        self.orbit_view = OrbitView(self.particles, params=self.params,
                                    binary_particles=self.binary_particles)
        self.veff_plot = VeffPlot(self.particles)
        lay.addWidget(self.orbit_view, 3)
        lay.addWidget(self.veff_plot, 2)
        bottom = QDockWidget("轨道视图", self)
        bottom.setWidget(bottom_body)
        bottom.setFeatures(QDockWidget.DockWidgetMovable
                           | QDockWidget.DockWidgetClosable)
        self.addDockWidget(Qt.BottomDockWidgetArea, bottom)

        # 初始演示场景：一团粒子云
        self.particles.spawn_cloud(11.0, count=20)

        # 快捷键：空格暂停 / R 重置视角
        QShortcut(QKeySequence(Qt.Key_Space), self,
                  activated=self.control.pause_btn.toggle)
        QShortcut(QKeySequence("R"), self, activated=self._reset_view)

        self.statusBar().showMessage("空格：暂停 ｜ R：重置视角 ｜ 左键拖拽旋转 ｜ 滚轮缩放")

        self._elapsed = QElapsedTimer()
        self._elapsed.start()
        self._frame = 0
        self._fps_acc = 0.0
        self._fps_n = 0
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._tick)
        self._timer.start()

    def _reset_view(self):
        if self.camera.mode == "infall":
            self._end_infall("已中止坠入，视角重置")
        elif self.camera.mode == "ride":
            self._end_ride("已退出粒子视角")
        self.camera.az, self.camera.el = 0.9, 0.20
        self.camera.dist = 28.0

    def _on_spin(self, a):
        """自旋改变：切换度规（清空粒子）、退出特殊视角、刷新 UI。"""
        if self.camera.mode == "infall":
            self._end_infall("克尔模式：坠入视角已退出")
        elif self.camera.mode == "ride":
            self._end_ride("克尔模式：粒子视角已退出")
        metric = SchwarzschildMetric() if a == 0.0 else KerrMetric(a)
        self.particles.set_metric(metric)
        self.control.set_kerr_ui(a > 0.0)
        self.info.refresh()

    def _on_binary(self, on):
        """双黑洞开关：退出特殊视角、清空粒子、刷新联动 UI。"""
        if self.camera.mode == "infall":
            self._end_infall("双黑洞模式：坠入视角已退出")
        elif self.camera.mode == "ride":
            self._end_ride("双黑洞模式：粒子视角已退出")
        self.particles.clear()
        self.binary_particles.clear()
        self.control.set_binary_ui(on)
        self.info.refresh()
        if on:
            self.statusBar().showMessage(
                "双黑洞——「测试粒子」组可投放同时受两洞引力的粒子", 8000)

    def _binary_spawn(self, kind):
        """投放/清空双洞间测试粒子。"""
        if kind == "clear":
            self.binary_particles.clear()
            return
        x1, m1, x2, m2 = centers_of(self.params)
        centers, masses = [x1, x2], [m1, m2]
        if kind == "drop":
            self.binary_particles.spawn_drop(centers, masses)
        elif kind == "orbit":
            self.binary_particles.spawn_orbit(centers, masses)
        elif kind == "stream":
            self.binary_particles.spawn_stream(centers, masses)

    def _toggle_infall(self):
        if self.params.binary_on:
            self.statusBar().showMessage("坠入视角不支持双黑洞模式", 5000)
            return
        if self.params.spin > 0.0:
            self.statusBar().showMessage("坠入视角暂只支持史瓦西（a = 0）", 5000)
            return
        if self.camera.mode == "ride":
            self._end_ride("已退出粒子视角")
        if self.camera.mode == "orbit":
            self.camera.start_infall()
            self.control.set_infall_ui(True)
            self.statusBar().showMessage(
                "坠入开始——拖拽环顾四周；R 或按钮中止")
        else:
            self._end_infall("已中止坠入，视角重置")

    def _end_infall(self, msg):
        self.camera.stop_infall()
        self.camera.dist = max(self.camera.MIN_DIST, min(28.0,
                                                         self.camera.MAX_DIST))
        self.control.set_infall_ui(False)
        self.statusBar().showMessage(msg, 6000)

    def _toggle_ride(self):
        if self.camera.mode == "ride":
            self._end_ride("已退出粒子视角")
            return
        if self.camera.mode == "infall":
            self._end_infall("已中止坠入")
        if self.params.binary_on:
            # 骑乘一颗双洞间测试粒子：相机置于粒子位置，从那里渲染双黑洞
            i = self.binary_particles.first_alive()
            if i is None:
                x1, m1, x2, m2 = centers_of(self.params)
                idx = self.binary_particles.spawn_orbit([x1, x2], [m1, m2],
                                                        count=12)
                i = int(idx[len(idx) // 2]) if len(idx) else None
            if i is None:
                self.statusBar().showMessage("无法投放骑乘粒子", 5000)
                return
            self._bride_idx = i
            self.camera.sync_ride(*self.binary_particles.frame_of(i))
            self.camera.start_ride()
            self.control.set_ride_ui(True)
            self.statusBar().showMessage(
                "骑乘双洞粒子——拖拽环顾四周；R 或按钮退出", 6000)
            return
        if self.params.spin > 0.0:
            self.statusBar().showMessage("粒子视角暂只支持史瓦西（a = 0）", 5000)
            return
        if self.camera.mode == "infall":
            self._end_infall("已中止坠入")
        i = self.particles.last_idx
        if i is None or not self.particles.alive[i]:
            # 没有可骑乘的粒子时投放一颗倾斜圆轨道粒子（避免整圈泡在盘内）
            idx = self.particles.spawn_circular(
                10.0, count=1, normal=(0.30, 1.0, 0.15))
            i = int(idx[0])
        self._ride_idx = i
        self.camera.sync_ride(*self.particles.frame_of(i))
        self.camera.start_ride()
        self.control.set_ride_ui(True)
        self.statusBar().showMessage(
            "粒子视角——拖拽环顾四周（默认朝向前方）；R 或按钮退出")

    def _end_ride(self, msg):
        self.camera.stop_ride()
        self._ride_idx = None
        self._bride_idx = None
        self.control.set_ride_ui(False)
        self.statusBar().showMessage(msg, 6000)

    def _tick(self):
        dt_real = min(self._elapsed.restart() / 1000.0, 0.1)
        self._fps_acc += dt_real
        self._fps_n += 1
        if not self.params.paused:
            dt_sim = dt_real * self.params.time_speed
            self.params.sim_time += dt_sim
            self.particles.step(dt_sim)
            if self.params.binary_on and self.binary_particles.alive_count():
                x1, m1, x2, m2 = centers_of(self.params)
                self.binary_particles.step(dt_sim, [x1, x2], [m1, m2])
            if self.camera.mode == "infall":
                # 固有时推进（限速，保证全程可观赏）
                dtau = dt_real * min(self.params.time_speed, 8.0)
                r = self.camera.step_infall(dtau)
                if r < 0.25:
                    self._end_infall("已抵达奇点——时空在此终结。视角已重置")
                else:
                    self.control.update_infall_status(
                        r, self.camera.infall_tau_to_singularity(r))

        if self.camera.mode == "ride":
            if self.params.binary_on:
                i = self._bride_idx
                if i is None or not self.binary_particles.alive[i]:
                    self._end_ride("乘坐的粒子已被黑洞吞噬——退出粒子视角")
                else:
                    self.camera.sync_ride(*self.binary_particles.frame_of(i))
            else:
                i = self._ride_idx
                if i is None or not self.particles.alive[i]:
                    self._end_ride("你乘坐的粒子已坠入视界——视角已回到轨道相机")
                else:
                    self.camera.sync_ride(*self.particles.frame_of(i))

        self.gl.update()
        self._frame += 1
        if self._frame % 2 == 0:            # 2D 视图 30fps 足够
            self.orbit_view.update()
            self.veff_plot.update()
        if self._frame % 30 == 0:           # 慢速刷新文字
            self.control.update_counts()
            if self.params.binary_on:
                self.control.set_binary_counts(
                    self.binary_particles.alive_count(),
                    self.binary_particles.captured)
            self.info.refresh()
            fps = self._fps_n / max(self._fps_acc, 1e-6)
            self._fps_acc = 0.0
            self._fps_n = 0
            self.statusBar().showMessage(
                f"FPS {fps:.0f} ｜ 空格：暂停 ｜ R：重置视角 ｜ "
                f"左键拖拽旋转 ｜ 滚轮缩放")
