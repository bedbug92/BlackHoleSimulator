"""左侧控制面板：黑洞参数、时间、吸积盘、相对论效应开关、粒子投放、画质。"""
import math

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QCheckBox, QColorDialog, QComboBox, QGridLayout,
                               QGroupBox, QHBoxLayout, QLabel, QPushButton,
                               QScrollArea, QSlider, QVBoxLayout, QWidget)

from ..physics import features


def _slider(lo, hi, val, cb):
    s = QSlider(Qt.Horizontal)
    s.setRange(lo, hi)
    s.setValue(val)
    s.valueChanged.connect(cb)
    return s


class ControlPanel(QScrollArea):
    def __init__(self, params, particles, on_mass_change=None,
                 on_infall=None, on_ride=None, on_spin=None,
                 on_binary=None, on_binary_spawn=None, parent=None):
        super().__init__(parent)
        self.params = params
        self.particles = particles
        self.on_mass_change = on_mass_change or (lambda: None)
        self.on_infall = on_infall or (lambda: None)
        self.on_ride = on_ride or (lambda: None)
        self.on_spin = on_spin or (lambda a: None)
        self.on_binary = on_binary or (lambda on: None)
        self.on_binary_spawn = on_binary_spawn or (lambda kind: None)

        body = QWidget()
        root = QVBoxLayout(body)
        root.setSpacing(8)

        root.addWidget(self._group_blackhole())
        root.addWidget(self._group_binary())
        root.addWidget(self._group_infall())
        root.addWidget(self._group_time())
        root.addWidget(self._group_disk())
        root.addWidget(self._group_effects())
        root.addWidget(self._group_particles())
        root.addWidget(self._group_quality())
        root.addStretch(1)

        self.setWidget(body)
        self.setWidgetResizable(True)
        self.setMinimumWidth(300)

    # ---------- 黑洞 ----------
    def _group_blackhole(self):
        g = QGroupBox("黑洞")
        lay = QVBoxLayout(g)
        self.mass_label = QLabel()
        lay.addWidget(self.mass_label)
        # 对数刻度：滑块值 v → 质量 10^(v/10) 太阳质量
        v0 = round(math.log10(self.params.mass_msun) * 10)
        self.mass_slider = _slider(0, 100, v0, self._on_mass)
        lay.addWidget(self.mass_slider)

        presets = QHBoxLayout()
        for name, m, tip in (
                ("恒星级", 10.0, "恒星坍缩形成的黑洞（约 10 倍太阳质量）"),
                ("Sgr A*", 4.3e6, "银河系中心超大质量黑洞"),
                ("M87*", 6.5e9, "事件视界望远镜首张照片的主角")):
            b = QPushButton(name)
            b.setToolTip(tip)
            b.setFocusPolicy(Qt.NoFocus)
            b.clicked.connect(lambda _, mm=m: self._set_mass(mm))
            presets.addWidget(b)
        lay.addLayout(presets)

        self.spin_label = QLabel()
        lay.addWidget(self.spin_label)
        self.spin_slider = _slider(0, 998, 0, self._on_spin)
        self.spin_slider.setToolTip(
            "克尔（旋转）黑洞自旋参数 a = J/M ∈ [0, 0.998]。\n"
            "自旋 > 0 时：黑影被参考系拖拽压成 D 形、顺行 ISCO 内移\n"
            "（吸积盘可以更贴近视界）、L=0 下落粒子被拖成螺旋。\n"
            "克尔时空只有赤道面轨道是平面轨道，粒子将被限制在赤道面；\n"
            "调整自旋会清空现有粒子。坠入/骑乘视角暂只支持史瓦西。")
        lay.addWidget(self.spin_slider)
        self._on_mass(v0)
        self.spin_label.setText("自旋 a/M = 0（史瓦西）")   # 初始不触发回调
        return g

    def _on_spin(self, v):
        a = v / 1000.0
        self.params.spin = a
        if a == 0.0:
            self.spin_label.setText("自旋 a/M = 0（史瓦西）")
        else:
            self.spin_label.setText(f"自旋 a/M = {a:.3f}（克尔）")
        self.on_spin(a)

    def _on_mass(self, v):
        self.params.mass_msun = 10.0 ** (v / 10.0)
        self.mass_label.setText(
            f"质量：{features.fmt_mass(self.params.mass_msun)}")
        self.on_mass_change()

    def _set_mass(self, m):
        """预设按钮：直接设精确质量，滑块跟随到最近刻度。"""
        self.mass_slider.blockSignals(True)
        self.mass_slider.setValue(round(math.log10(m) * 10))
        self.mass_slider.blockSignals(False)
        self.params.mass_msun = m
        self.mass_label.setText(f"质量：{features.fmt_mass(m)}")
        self.on_mass_change()

    # ---------- 双黑洞 ----------
    def _group_binary(self):
        g = QGroupBox("双黑洞")
        lay = QGridLayout(g)
        self.binary_check = QCheckBox("双黑洞模式")
        self.binary_check.setToolTip(
            "同屏两个黑洞：Majumdar-Papapetrou 精确度规（多个极端带电\n"
            "黑洞的静态平衡解），双黑影、双光子环，以及光在两洞之间\n"
            "来回弯折形成的「眉毛」次级黑影。互绕为准静态近似动画。\n"
            "双黑洞模式下自旋/粒子/坠入/骑乘暂不可用。")
        self.binary_check.toggled.connect(self._on_binary_toggle)
        lay.addWidget(self.binary_check, 0, 0, 1, 2)

        self.bratio_label = QLabel()
        lay.addWidget(self.bratio_label, 1, 0)
        self.bratio_slider = _slider(10, 100, round(self.params.binary_ratio * 100),
                                     self._on_bratio)
        lay.addWidget(self.bratio_slider, 1, 1)

        self.bsep_label = QLabel()
        lay.addWidget(self.bsep_label, 2, 0)
        # 间距 8~100 M：拉近到 8M 两盘几乎相触、潮汐剧烈；拉远则各自独立
        self.bsep_slider = _slider(80, 1000, round(self.params.binary_sep * 10),
                                   self._on_bsep)
        lay.addWidget(self.bsep_slider, 2, 1)

        self.btidal_label = QLabel()
        lay.addWidget(self.btidal_label, 3, 0)
        self.btidal_slider = _slider(0, 250, round(self.params.binary_tidal * 100),
                                     self._on_btidal)
        self.btidal_slider.setToolTip(
            "吸积盘受伴洞的潮汐影响强度：\n"
            "0 = 圆盘（关闭），1 = 物理尺度，>1 = 夸张放大。\n"
            "表现为洛希瓣截断、朝伴洞方向的花生形拉伸、\n"
            "近侧潮汐加热增亮、双臂潮汐旋臂。间距越近越明显。")
        lay.addWidget(self.btidal_slider, 3, 1)

        # 每洞独立吸积盘色调
        lay.addWidget(QLabel("盘色调"), 4, 0)
        crow = QHBoxLayout()
        self.tint1_btn = QPushButton("洞 1")
        self.tint1_btn.setFocusPolicy(Qt.NoFocus)
        self.tint1_btn.clicked.connect(lambda: self._pick_tint(1))
        self.tint2_btn = QPushButton("洞 2")
        self.tint2_btn.setFocusPolicy(Qt.NoFocus)
        self.tint2_btn.clicked.connect(lambda: self._pick_tint(2))
        crow.addWidget(self.tint1_btn)
        crow.addWidget(self.tint2_btn)
        cwrap = QWidget()
        cwrap.setLayout(crow)
        lay.addWidget(cwrap, 4, 1)

        self.borbit_check = QCheckBox("互绕（准静态动画）")
        self.borbit_check.setChecked(self.params.binary_orbit)
        self.borbit_check.toggled.connect(
            lambda on: setattr(self.params, "binary_orbit", on))
        lay.addWidget(self.borbit_check, 5, 0, 1, 2)

        # 两洞间测试粒子（MP 类时测地线，同时受两洞引力）
        lay.addWidget(QLabel("测试粒子（受双洞引力）"), 6, 0, 1, 2)

        def bspawn(text, kind, tip):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.setFocusPolicy(Qt.NoFocus)
            b.clicked.connect(lambda: self.on_binary_spawn(kind))
            return b

        srow1 = QHBoxLayout()
        srow1.addWidget(bspawn(
            "两洞间释放", "drop",
            "在两洞之间由静止释放一组粒子：\n"
            "落向较近的洞，或在中点鞍点附近被两洞来回拉扯而弹跳。"))
        srow1.addWidget(bspawn(
            "环双洞", "orbit",
            "在垂直连线的平面内绕质心公转的粒子束：\n"
            "轨道每半圈从两洞之间穿过，受双洞合力进动。"))
        lay.addLayout(srow1, 7, 0, 1, 2)

        srow2 = QHBoxLayout()
        srow2.addWidget(bspawn(
            "抛射束", "stream",
            "一束粒子从一侧平行射入、掠过两洞间隙：\n"
            "看双洞引力如何把它们弹弓偏转、聚焦、甩出。"))
        bclr = QPushButton("清空粒子")
        bclr.setFocusPolicy(Qt.NoFocus)
        bclr.clicked.connect(lambda: self.on_binary_spawn("clear"))
        srow2.addWidget(bclr)
        lay.addLayout(srow2, 8, 0, 1, 2)

        self.bcount_label = QLabel("存活 0 | 已吞噬 0")
        lay.addWidget(self.bcount_label, 9, 0, 1, 2)

        self._on_bratio(self.bratio_slider.value())
        self._on_bsep(self.bsep_slider.value())
        self._on_btidal(self.btidal_slider.value())
        self._update_tint_btn(1)
        self._update_tint_btn(2)
        return g

    def _on_binary_toggle(self, on):
        self.params.binary_on = on
        self.on_binary(on)

    def _on_bratio(self, v):
        self.params.binary_ratio = v / 100.0
        self.bratio_label.setText(f"质量比 {self.params.binary_ratio:.2f}")

    def _on_bsep(self, v):
        self.params.binary_sep = v / 10.0
        self.bsep_label.setText(f"间距 {self.params.binary_sep:.1f} M")

    def _on_btidal(self, v):
        self.params.binary_tidal = v / 100.0
        self.btidal_label.setText(f"潮汐 {self.params.binary_tidal:.2f}")

    def _pick_tint(self, which):
        cur = self.params.binary_tint1 if which == 1 else self.params.binary_tint2
        init = QColor.fromRgbF(*cur)
        col = QColorDialog.getColor(init, self, f"洞 {which} 吸积盘色调")
        if not col.isValid():
            return
        tint = (col.redF(), col.greenF(), col.blueF())
        if which == 1:
            self.params.binary_tint1 = tint
        else:
            self.params.binary_tint2 = tint
        self._update_tint_btn(which)

    def _update_tint_btn(self, which):
        tint = self.params.binary_tint1 if which == 1 else self.params.binary_tint2
        btn = self.tint1_btn if which == 1 else self.tint2_btn
        r, g, b = (int(c * 255) for c in tint)
        fg = "#000" if (r + g + b) > 380 else "#fff"
        btn.setStyleSheet(
            f"background-color: rgb({r},{g},{b}); color: {fg};")

    def set_binary_counts(self, alive, captured):
        self.bcount_label.setText(f"存活 {alive} | 已吞噬 {captured}")

    def set_binary_ui(self, active):
        """双黑洞模式下：禁用自旋/椭圆/坠入，但启用「粒子视角」（骑乘双洞粒子）。"""
        self.spin_slider.setEnabled(not active)
        self.elliptic_btn.setEnabled(not active and self.params.spin == 0.0)
        self.infall_btn.setEnabled(not active and self.params.spin == 0.0)
        if active:
            self.ride_btn.setEnabled(True)
            self.ride_btn.setText("粒子视角")
            self.infall_btn.setText("开始坠入（双黑洞下不可用）")
        else:
            self.set_kerr_ui(self.params.spin > 0.0)

    # ---------- 坠入黑洞 ----------
    def _group_infall(self):
        g = QGroupBox("坠入黑洞")
        lay = QVBoxLayout(g)
        self.infall_btn = QPushButton("开始坠入")
        self.infall_btn.setFocusPolicy(Qt.NoFocus)
        self.infall_btn.setToolTip(
            "从当前相机位置沿 E=1 径向自由落体测地线坠入黑洞：\n"
            "穿过事件视界，一路落到奇点（有限固有时内抵达）。\n"
            "渲染采用自由落体观察者的局域标架，在视界处完全正则，\n"
            "光行差与频移自动包含。坠入中可拖拽鼠标环顾四周。\n"
            "按 R 或再次点击按钮可随时中止。")
        self.infall_btn.clicked.connect(lambda: self.on_infall())
        lay.addWidget(self.infall_btn)
        self.infall_label = QLabel("落向视界时头顶的宇宙会红移变暗，\n"
                                   "穿过视界后身后只剩黑暗。")
        self.infall_label.setWordWrap(True)
        lay.addWidget(self.infall_label)
        return g

    def set_infall_ui(self, active):
        self.infall_btn.setText("中止坠入（R）" if active else "开始坠入")
        if not active:
            self.infall_label.setText("落向视界时头顶的宇宙会红移变暗，\n"
                                      "穿过视界后身后只剩黑暗。")

    def update_infall_status(self, r, tau_left):
        where = "视界之外" if r > 2.0 else "视界之内！"
        self.infall_label.setText(
            f"r = {r:.2f} M（{where}）\n"
            f"距奇点固有时 τ = {tau_left:.1f} M")

    # ---------- 时间 ----------
    def _group_time(self):
        g = QGroupBox("时间")
        lay = QVBoxLayout(g)
        self.pause_btn = QPushButton("暂停（空格）")
        self.pause_btn.setCheckable(True)
        self.pause_btn.setFocusPolicy(Qt.NoFocus)   # 避免与空格快捷键双触发
        self.pause_btn.toggled.connect(self._on_pause)
        lay.addWidget(self.pause_btn)
        self.speed_label = QLabel()
        lay.addWidget(self.speed_label)
        self.speed_slider = _slider(1, 300, int(self.params.time_speed),
                                    self._on_speed)
        lay.addWidget(self.speed_slider)
        self._on_speed(int(self.params.time_speed))
        return g

    def _on_pause(self, checked):
        self.params.paused = checked
        self.pause_btn.setText("继续（空格）" if checked else "暂停（空格）")

    def _on_speed(self, v):
        self.params.time_speed = float(v)
        self.speed_label.setText(f"时间流速：{v} M / 秒")

    # ---------- 吸积盘 ----------
    def _group_disk(self):
        g = QGroupBox("吸积盘")
        lay = QGridLayout(g)
        self.disk_check = QCheckBox("显示吸积盘")
        self.disk_check.setChecked(self.params.disk_on)
        self.disk_check.toggled.connect(self._on_disk_toggle)
        lay.addWidget(self.disk_check, 0, 0, 1, 2)

        self.din_label = QLabel()
        lay.addWidget(self.din_label, 1, 0)
        self.din_slider = _slider(22, 120, round(self.params.disk_inner * 10),
                                  self._on_disk_inner)
        self.din_slider.setToolTip("物理上吸积盘内缘位于 ISCO = 6M（3 r_s）；\n"
                                   "可向内拖动观察非物理内缘的视觉差异。")
        lay.addWidget(self.din_slider, 1, 1)

        self.dout_label = QLabel()
        lay.addWidget(self.dout_label, 2, 0)
        self.dout_slider = _slider(80, 300, round(self.params.disk_outer * 10),
                                   self._on_disk_outer)
        lay.addWidget(self.dout_slider, 2, 1)

        self.dbri_label = QLabel()
        lay.addWidget(self.dbri_label, 3, 0)
        self.dbri_slider = _slider(10, 300, round(self.params.disk_bright * 100),
                                   self._on_disk_bright)
        lay.addWidget(self.dbri_slider, 3, 1)

        self._on_disk_inner(self.din_slider.value())
        self._on_disk_outer(self.dout_slider.value())
        self._on_disk_bright(self.dbri_slider.value())
        return g

    def _on_disk_toggle(self, on):
        self.params.disk_on = on

    def _on_disk_inner(self, v):
        self.params.disk_inner = v / 10.0
        if self.params.disk_inner >= self.params.disk_outer - 1.0:
            self.dout_slider.setValue(round((self.params.disk_inner + 1.0) * 10))
        self.din_label.setText(f"内半径 {self.params.disk_inner:.1f} M")

    def _on_disk_outer(self, v):
        self.params.disk_outer = max(v / 10.0, self.params.disk_inner + 1.0)
        self.dout_label.setText(f"外半径 {self.params.disk_outer:.1f} M")

    def _on_disk_bright(self, v):
        self.params.disk_bright = v / 100.0
        self.dbri_label.setText(f"亮度 {self.params.disk_bright:.2f}")

    # ---------- 相对论效应 ----------
    def _group_effects(self):
        g = QGroupBox("相对论效应（逐项开关对比）")
        lay = QVBoxLayout(g)

        def check(text, attr, tip):
            c = QCheckBox(text)
            c.setChecked(getattr(self.params, attr))
            c.toggled.connect(lambda on, a=attr: setattr(self.params, a, on))
            c.setToolTip(tip)
            lay.addWidget(c)
            return c

        check("引力透镜", "lensing",
              "关闭后光线走直线：吸积盘变成平坦圆环。\n"
              "打开后盘的后半部分被弯折的光线「翻」到黑洞上下方。")
        check("多普勒集束", "doppler",
              "盘面朝向我们旋转的一侧因相对论集束显著变亮变蓝，\n"
              "远离的一侧变暗变红（《星际穿越》里被艺术性省略的效应）。")
        check("引力红移", "redshift",
              "从深引力势阱爬出的光损失能量：越靠内的盘面越偏红偏暗。")
        return g

    # ---------- 粒子 ----------
    def _group_particles(self):
        g = QGroupBox("测试粒子（轨道物理）")
        lay = QVBoxLayout(g)

        self.pr_label = QLabel()
        lay.addWidget(self.pr_label)
        self.pr_slider = _slider(32, 400, 100, self._on_pradius)
        lay.addWidget(self.pr_slider)

        def spawn_btn(text, kind, tip):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.setFocusPolicy(Qt.NoFocus)
            b.clicked.connect(lambda: self._spawn(kind))
            return b

        row1 = QHBoxLayout()
        row1.addWidget(spawn_btn(
            "圆轨道", "circular",
            "在指定半径投放圆轨道粒子（r > 3M 才存在圆轨道；\n"
            "3M < r < 6M 的圆轨道不稳定，微扰即坠入）"))
        self.elliptic_btn = spawn_btn(
            "椭圆（进动）", "elliptic",
            "远心点 = 投放半径、近心点 = 一半：\n"
            "观察近心点进动形成的玫瑰花瓣轨迹")
        row1.addWidget(self.elliptic_btn)
        lay.addLayout(row1)

        row2 = QHBoxLayout()
        row2.addWidget(spawn_btn(
            "径向坠落", "radial", "由静止释放，径向自由落体坠入视界"))
        row2.addWidget(spawn_btn(
            "粒子云 ×24", "cloud",
            "一团带扰动的近圆轨道粒子：近的进动、更近的坠入"))
        lay.addLayout(row2)

        row3 = QHBoxLayout()
        self.ride_btn = QPushButton("粒子视角")
        self.ride_btn.setFocusPolicy(Qt.NoFocus)
        self.ride_btn.setToolTip(
            "骑上最近投放的粒子，以它的第一视角沿测地线飞行：\n"
            "视线经洛伦兹光行差换到局域静态系再做光线积分，\n"
            "前方星空聚拢变蓝、后方变红变暗，黑影随轨道起伏。\n"
            "拖拽环顾四周（默认朝向运动前方）；R 或再次点击退出。\n"
            "粒子坠入视界时自动退出。")
        self.ride_btn.clicked.connect(lambda: self.on_ride())
        row3.addWidget(self.ride_btn)
        b_clear = QPushButton("清空")
        b_clear.setFocusPolicy(Qt.NoFocus)
        b_clear.clicked.connect(self._clear)
        row3.addWidget(b_clear)
        lay.addLayout(row3)

        self.show_check = QCheckBox("在 3D 视图叠加显示")
        self.show_check.setChecked(self.params.show_particles)
        self.show_check.setToolTip(
            "粒子按引力透镜后的视位置绘制（GPU 逐粒子解透镜方程，\n"
            "与背景画面同一套光线物理）：经过黑洞背后时像沿黑影边缘\n"
            "滑过；颜色随引力红移与多普勒频移变化，坠向视界时变红变暗。\n"
            "俯视轨道视图显示的是真实坐标轨迹。")
        self.show_check.toggled.connect(
            lambda on: setattr(self.params, "show_particles", on))
        lay.addWidget(self.show_check)

        self.count_label = QLabel("存活 0 | 已吞噬 0")
        lay.addWidget(self.count_label)
        self._on_pradius(self.pr_slider.value())
        return g

    def _on_pradius(self, v):
        self._spawn_r = v / 10.0
        note = ""
        if self._spawn_r < 6.0:
            note = "（ISCO 之内：圆轨道不稳定）"
        self.pr_label.setText(f"投放半径 {self._spawn_r:.1f} M {note}")

    def _spawn(self, kind):
        r = self._spawn_r
        if kind == "circular":
            self.particles.spawn_circular(r, count=1, jitter=0.002)
        elif kind == "elliptic":
            self.particles.spawn_elliptic(max(r, 8.0), count=1, ratio=0.5)
        elif kind == "radial":
            self.particles.spawn_radial(r, count=1)
        else:
            self.particles.spawn_cloud(r, count=24)

    def _clear(self):
        self.particles.clear()

    def update_counts(self):
        self.count_label.setText(
            f"存活 {self.particles.alive_count()} | 已吞噬 {self.particles.swallowed}")

    def set_ride_ui(self, active):
        self.ride_btn.setText("退出粒子视角（R）" if active else "粒子视角")

    def set_kerr_ui(self, kerr_active):
        """克尔模式下禁用仅支持史瓦西的功能。"""
        note = "（克尔时空下暂不可用）"
        self.elliptic_btn.setEnabled(not kerr_active)
        self.infall_btn.setEnabled(not kerr_active)
        self.ride_btn.setEnabled(not kerr_active)
        if kerr_active:
            self.infall_btn.setText("开始坠入" + note)
            self.ride_btn.setText("粒子视角" + note)
        else:
            self.infall_btn.setText("开始坠入")
            self.ride_btn.setText("粒子视角")

    # ---------- 画质 ----------
    def _group_quality(self):
        g = QGroupBox("画质")
        lay = QGridLayout(g)
        lay.addWidget(QLabel("渲染分辨率"), 0, 0)
        combo = QComboBox()
        combo.addItems(["50%", "75%", "100%"])
        combo.setCurrentIndex({0.5: 0, 0.75: 1, 1.0: 2}[self.params.res_scale])
        combo.currentIndexChanged.connect(
            lambda i: setattr(self.params, "res_scale", [0.5, 0.75, 1.0][i]))
        lay.addWidget(combo, 0, 1)

        self.steps_label = QLabel()
        lay.addWidget(self.steps_label, 1, 0)
        steps = _slider(96, 500, self.params.max_steps, self._on_steps)
        steps.setToolTip("光线积分步数：越高透镜细节越准（光子环需要 250+），\n"
                         "帧率越低。")
        lay.addWidget(steps, 1, 1)
        self._on_steps(self.params.max_steps)
        return g

    def _on_steps(self, v):
        self.params.max_steps = int(v)
        self.steps_label.setText(f"积分步数 {v}")
