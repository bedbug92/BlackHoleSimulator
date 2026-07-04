"""底部面板：2D 俯视轨道视图 + 有效势能曲线（QPainter 绘制）。

俯视视图展示粒子的准确测地线轨迹（不受 3D 视图透镜近似影响），
是教学上验证进动、坠入、稳定轨道的主要窗口。
"""
import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from ..physics import constants as C  # noqa: F401（保留：外部引用约定）
from ..physics.binary import centers_of

_BG = QColor(6, 7, 12)
_GRID = QColor(70, 80, 100)


class OrbitView(QWidget):
    """赤道面俯视图：视界/光子球/ISCO + 粒子轨迹（投影到 xz 平面）。"""

    def __init__(self, particles, params=None, binary_particles=None,
                 parent=None):
        super().__init__(parent)
        self.particles = particles
        self.params = params
        self.binary_particles = binary_particles
        self._view_r = 30.0
        self.setMinimumSize(320, 240)

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), _BG)
        w, h = self.width(), self.height()
        cx, cy = w * 0.5, h * 0.5

        if self.params is not None and self.params.binary_on:
            self._paint_binary(p, w, h, cx, cy)
            return

        # 自动缩放（平滑跟随最远粒子）
        pos = self.particles.positions()
        target = 30.0
        if len(pos):
            target = max(12.0, 1.25 * float(np.max(np.linalg.norm(pos, axis=1))))
        self._view_r += 0.05 * (target - self._view_r)
        scale = min(w, h) * 0.5 * 0.92 / self._view_r

        def circle(r_m, color, dash, label):
            pen = QPen(color, 1.2)
            if dash:
                pen.setStyle(Qt.DashLine)
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            rr = r_m * scale
            p.drawEllipse(QPointF(cx, cy), rr, rr)
            if rr > 26:
                p.drawText(QPointF(cx + rr * 0.7071 + 4, cy - rr * 0.7071 - 4), label)

        # 特征圈来自当前度规（克尔时随自旋变化）
        met = self.particles.metric
        r_h = met.horizon_radius()
        r_ph = met.photon_sphere_radius()
        r_isco = met.isco_radius()
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(0, 0, 0))
        p.drawEllipse(QPointF(cx, cy), r_h * scale, r_h * scale)
        circle(r_h, QColor(255, 90, 60), False, f"视界 {r_h:.2f}M")
        circle(r_ph, QColor(255, 200, 90), True, f"光子环 {r_ph:.2f}M")
        circle(r_isco, QColor(90, 200, 255), True, f"ISCO {r_isco:.2f}M")
        if met.spin > 0.0:
            circle(2.0, QColor(200, 130, 255), True, "能层 2M")

        # 轨迹（投影到 xz 平面，y 朝上为俯视）
        alive = np.where(self.particles.alive)[0]
        trail_pen = QPen(QColor(120, 170, 255, 90), 1.0)
        head_pen = QPen(QColor(235, 245, 255), 1.0)
        for i in alive:
            tr = self.particles.trail[i]
            poly = QPolygonF([QPointF(cx + t[0] * scale, cy + t[2] * scale)
                              for t in tr[::2]])
            p.setPen(trail_pen)
            p.setBrush(Qt.NoBrush)
            p.drawPolyline(poly)
            p.setPen(head_pen)
            p.setBrush(QColor(235, 245, 255))
            p.drawEllipse(QPointF(cx + tr[0, 0] * scale, cy + tr[0, 2] * scale),
                          2.2, 2.2)

        p.setPen(QPen(QColor(200, 210, 230)))
        p.drawText(10, 18, "俯视轨道视图（准确测地线）")
        p.drawText(10, h - 10,
                   f"视野半径 {self._view_r:.0f} M | "
                   f"存活 {self.particles.alive_count()} | "
                   f"已吞噬 {self.particles.swallowed}")
        p.end()

    def _paint_binary(self, p, w, h, cx, cy):
        """双黑洞俯视（xz 平面）：两洞位置 + 受双洞引力的测试粒子轨迹。"""
        x1, m1, x2, m2 = centers_of(self.params)
        bp = self.binary_particles

        # 自动缩放：兼顾双洞间距与粒子最远处
        ext = 0.7 * self.params.binary_sep + 4.0
        if bp is not None and bp.alive_count():
            pos = bp.head_vertices()[:, :3]
            ext = max(ext, 1.15 * float(np.max(np.hypot(pos[:, 0], pos[:, 2]))))
        self._view_r += 0.06 * (ext - self._view_r)
        scale = min(w, h) * 0.5 * 0.92 / max(self._view_r, 1.0)

        def proj(px, pz):
            return QPointF(cx + px * scale, cy + pz * scale)

        # 连线
        p.setPen(QPen(QColor(90, 95, 110), 1.0, Qt.DashLine))
        p.drawLine(proj(x1[0], x1[2]), proj(x2[0], x2[2]))

        # 粒子轨迹（投影 xz，逐粒子颜色）
        if bp is not None:
            alive = np.where(bp.alive)[0]
            for i in alive:
                tr = bp.trail[i]
                col = bp._colors(np.array([i]))[0]
                qc = QColor.fromRgbF(float(col[0]), float(col[1]), float(col[2]))
                tp = QColor(qc); tp.setAlpha(110)
                p.setPen(QPen(tp, 1.0))
                p.setBrush(Qt.NoBrush)
                p.drawPolyline(QPolygonF(
                    [proj(t[0], t[2]) for t in tr[::2]]))
                p.setPen(Qt.NoPen)
                p.setBrush(qc)
                p.drawEllipse(proj(tr[0, 0], tr[0, 2]), 2.4, 2.4)

        # 两个洞（半径按质量，色环用各自盘色调）
        for (c, m, tint, name) in ((x1, m1, self.params.binary_tint1, "洞1"),
                                   (x2, m2, self.params.binary_tint2, "洞2")):
            rr = max(m * scale * 0.6, 5.0)
            ring = QColor.fromRgbF(*tint)
            p.setPen(QPen(ring, 1.6))
            p.setBrush(QColor(0, 0, 0))
            p.drawEllipse(proj(c[0], c[2]), rr, rr)
            p.setPen(QPen(ring))
            p.drawText(proj(c[0], c[2]) + QPointF(rr + 3, -rr - 3),
                       f"{name} {m:.2f}M")

        p.setPen(QPen(QColor(200, 210, 230)))
        p.drawText(10, 18, "双黑洞俯视（粒子同时受两洞引力）")
        nlive = bp.alive_count() if bp is not None else 0
        ncap = bp.captured if bp is not None else 0
        p.drawText(10, h - 10,
                   f"视野半径 {self._view_r:.0f} M | 存活 {nlive} | 已吞噬 {ncap}")
        p.end()


class VeffPlot(QWidget):
    """最近一次投放粒子的有效势 V_eff(r) 与能级 E。

    E 与 V_eff 曲线的交点是轨道转折点；E 高于势垒顶则坠入/逃逸。
    """

    def __init__(self, particles, parent=None):
        super().__init__(parent)
        # 注意：QWidget 子类属性不能叫 metric（会遮蔽虚方法致 QPainter 崩溃），
        # 势能计算直接用 particles.metric（随自旋切换）
        self.particles = particles
        self.setMinimumSize(320, 240)

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), _BG)
        w, h = self.width(), self.height()
        p.setPen(QPen(QColor(200, 210, 230)))
        p.drawText(10, 18, "有效势 V_eff(r) 与能级 E")

        L = self.particles.last_L
        E = self.particles.last_E
        if L is None:
            p.setPen(QPen(QColor(140, 150, 170)))
            p.drawText(self.rect(), Qt.AlignCenter,
                       "投放粒子后，这里显示它的有效势能曲线")
            p.end()
            return

        mx0, mx1, my0, my1 = 46, w - 12, h - 28, 30
        r = np.linspace(2.05, 60.0, 400)
        v = self.particles.metric.effective_potential(r, L)
        vmin, vmax = float(np.min(v)), float(np.max(v[r < 40]))
        lo = min(vmin, E) - 0.01
        hi = max(vmax, E) + 0.01

        def sx(rv):
            return mx0 + (rv - 2.05) / (60.0 - 2.05) * (mx1 - mx0)

        def sy(vv):
            return my0 - (vv - lo) / max(hi - lo, 1e-9) * (my0 - my1)

        # 特征半径竖线（随当前度规变化）
        met = self.particles.metric
        for rv, color, label in (
                (met.horizon_radius(), QColor(255, 90, 60),
                 f"{met.horizon_radius():.2f}M"),
                (met.photon_sphere_radius(), QColor(255, 200, 90),
                 f"{met.photon_sphere_radius():.2f}M"),
                (met.isco_radius(), QColor(90, 200, 255),
                 f"{met.isco_radius():.2f}M")):
            pen = QPen(color, 1.0, Qt.DashLine)
            p.setPen(pen)
            x = sx(max(rv, 2.05))
            p.drawLine(QPointF(x, my1), QPointF(x, my0))
            p.drawText(QPointF(x - 8, my0 + 14), label)

        # 势能曲线
        p.setPen(QPen(QColor(120, 220, 160), 1.6))
        poly = QPolygonF([QPointF(sx(rr), sy(vv)) for rr, vv in zip(r, v)])
        p.drawPolyline(poly)

        # 能级线
        p.setPen(QPen(QColor(255, 150, 150), 1.2, Qt.DashLine))
        p.drawLine(QPointF(mx0, sy(E)), QPointF(mx1, sy(E)))
        p.setPen(QPen(QColor(255, 170, 170)))
        p.drawText(QPointF(mx1 - 90, sy(E) - 5), f"E = {E:.4f}")

        # 当前粒子位置标记（能级线上的点）
        i = self.particles.last_idx
        if i is not None and self.particles.alive[i]:
            rc = float(self.particles.r[i])
            if rc <= 60.0:
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(255, 240, 180))
                p.drawEllipse(QPointF(sx(rc), sy(E)), 3.5, 3.5)

        p.setPen(QPen(QColor(140, 150, 170)))
        p.drawText(QPointF(mx1 - 30, my0 + 14), "r/M")
        p.drawText(QPointF(6, my1 + 4), f"L={L:.3f}")
        p.end()
