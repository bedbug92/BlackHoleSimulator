"""右侧教学面板：实时特征量 + 概念讲解（全中文）。"""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QScrollArea, QVBoxLayout, QWidget

from ..physics import features
from ..physics.metric import KerrMetric

_EXPLAIN = """
<h3>你正在看什么？</h3>
<p><b>黑影（事件视界的像）</b> — 中央的黑色区域。任何光线一旦进入
r&nbsp;&lt;&nbsp;2M 就再也出不来。由于引力透镜，黑影的视直径约为视界
本身的 2.6 倍（≈5.2M）。</p>

<p><b>光子环</b> — 黑影边缘的细亮环。光在 r&nbsp;=&nbsp;3M（1.5&nbsp;r<sub>s</sub>）
可以绕黑洞转圈，但轨道不稳定：多绕几圈的光形成一圈比一圈细的
嵌套像。</p>

<p><b>吸积盘的「竖环」</b> — 盘其实是平的，但黑洞背后那半边盘发出
的光被引力弯折，从黑洞上方和下方绕过来进入你的眼睛——所以你
能同时看到盘的上表面（上方光弧）和下表面（下方光弧）。
试试关掉「引力透镜」对比。</p>

<p><b>左右不对称的亮度</b> — 盘内缘气体以约一半光速运动。朝你
冲来的一侧因多普勒集束变亮变蓝，远离的一侧变暗变红。
试试关掉「多普勒集束」。</p>

<h3>三个特征半径</h3>
<p><b>事件视界 r<sub>s</sub> = 2M</b> — 有去无回的边界；这里的时间
膨胀发散。</p>
<p><b>光子球 1.5 r<sub>s</sub> = 3M</b> — 光的不稳定圆轨道；
比它更近的圆轨道连光都维持不住。</p>
<p><b>ISCO 3 r<sub>s</sub> = 6M</b> — 最内稳定圆轨道。物质在
6M 之内没有稳定圆轨道，只能螺旋坠入——这就是吸积盘内缘
（试试在 6M 之内投放圆轨道粒子）。</p>

<h3>轨道进动</h3>
<p>广义相对论中椭圆轨道不闭合，近心点每圈前移
Δφ&nbsp;≈&nbsp;6πM/(a(1−e²))——水星近日点进动的放大版。
投放「粒子云」观察玫瑰花瓣状轨迹。</p>

<h3>坠入黑洞会看到什么？</h3>
<p>点「开始坠入」体验自由落体穿越视界：<b>落向视界时</b>，头顶的
宇宙红移变暗（视界处亮度恰好减半）而非蓝移——你在和光一起坠落。
<b>穿过视界一瞬无事发生</b>（视界不是实体，局域时空完全正常），
但从此身后只有黑暗：视界内没有任何光能从更深处追上你。
<b>临近奇点</b>，整个外部宇宙被压缩成一条越来越窄的亮带。
从 28M 落到奇点只需约 70M 的固有时——对 Sgr A* 是约 25 分钟，
对恒星级黑洞只有毫秒。</p>

<h3>骑上一颗粒子</h3>
<p>点「粒子视角」以粒子的共动参考系飞行。你的视线先经
<b>洛伦兹光行差</b>变换：运动方向上的星空被压缩、聚拢、蓝移增亮
（前灯效应），身后则稀疏、红移、变暗。r = 10M 圆轨道的速度已达
0.35c，越靠近黑洞越快——ISCO 处 0.5c。骑上一颗坠入中的粒子，
可以体验被黑影「吞没」的最后时刻。</p>

<h3>粒子的「视位置」</h3>
<p>3D 视图中的粒子画在光学视位置上：它发出的光被黑洞弯曲后
才到达你的眼睛。粒子转到黑洞背后时，它的像不会被挡住，而是
<b>沿黑影边缘滑过去</b>（每个外部点都有绕过黑洞的主像）。
粒子坠向视界时引力红移使它<b>变红变暗、渐渐"冻结"</b>。
俯视轨道视图显示的才是真实坐标位置——对比两个视图，
可以直观感受"看到的"与"实际的"之差。</p>
"""


class InfoPanel(QScrollArea):
    def __init__(self, params, camera, parent=None):
        super().__init__(parent)
        self.params = params
        self.camera = camera

        body = QWidget()
        lay = QVBoxLayout(body)

        self.stats = QLabel()
        self.stats.setTextFormat(Qt.RichText)
        self.stats.setWordWrap(True)
        lay.addWidget(self.stats)

        explain = QLabel(_EXPLAIN)
        explain.setTextFormat(Qt.RichText)
        explain.setWordWrap(True)
        lay.addWidget(explain)
        lay.addStretch(1)

        self.setWidget(body)
        self.setWidgetResizable(True)
        self.setMinimumWidth(320)
        self.refresh()

    def refresh(self):
        if self.params.binary_on:
            self._refresh_binary()
            return
        if self.params.spin > 0.0:
            self._refresh_kerr()
            return
        m = self.params.mass_msun
        r_cam = self.camera.radius()
        dil = features.time_dilation(r_cam)
        v_isco = features.circular_speed_c(6.0)
        t_isco = features.orbit_period_s(6.0, m)
        if t_isco >= 3600.0:
            t_str = f"{t_isco / 3600.0:.2f} 小时"
        elif t_isco >= 60.0:
            t_str = f"{t_isco / 60.0:.2f} 分钟"
        else:
            t_str = f"{t_isco:.3f} 秒"
        self.stats.setText(f"""
<h3>当前黑洞（{features.fmt_mass(m)}）</h3>
<table cellspacing="4">
<tr><td>事件视界 r<sub>s</sub></td><td><b>{features.fmt_km(features.rs_km(m))}</b></td></tr>
<tr><td>光子球 1.5 r<sub>s</sub></td><td><b>{features.fmt_km(features.photon_sphere_km(m))}</b></td></tr>
<tr><td>ISCO 3 r<sub>s</sub></td><td><b>{features.fmt_km(features.isco_km(m))}</b></td></tr>
<tr><td>ISCO 轨道速度</td><td><b>{v_isco:.2f} c</b></td></tr>
<tr><td>ISCO 轨道周期</td><td><b>{t_str}</b>（远处观察者）</td></tr>
</table>
<h3>相机位置（r = {r_cam:.1f} M）</h3>
<p>引力时间膨胀因子 √(1−2M/r) = <b>{dil:.4f}</b><br>
在这里悬停 1 年，远方流逝 <b>{1.0 / max(dil, 1e-6):.4f} 年</b></p>
""")

    def _refresh_binary(self):
        import math
        p = self.params
        mtot = 2.0
        m2 = mtot * p.binary_ratio / (1.0 + p.binary_ratio)
        m1 = mtot - m2
        t_orb = 2.0 * math.pi * math.sqrt(p.binary_sep ** 3 / mtot)
        self.stats.setText(f"""
<h3>双黑洞（Majumdar-Papapetrou 精确度规）</h3>
<table cellspacing="4">
<tr><td>质量</td><td><b>m₁ = {m1:.2f} M，m₂ = {m2:.2f} M</b></td></tr>
<tr><td>间距</td><td><b>{p.binary_sep:.1f} M</b></td></tr>
<tr><td>互绕周期（开普勒）</td><td><b>{t_orb:.0f} M</b></td></tr>
</table>
<p><b>这是精确解</b>——MP 度规描述多个「极端带电」黑洞的静态平衡
（电斥力恰好抵消引力），是少数能写出双黑洞的爱因斯坦方程精确解。
真实天体双黑洞（不带电、互绕并合、辐射引力波）需要数值相对论；
这里的互绕动画是准静态近似。</p>
<p><b>找找「眉毛」</b>——每个黑影旁靠近另一个洞的一侧，有一道细长的
次级黑影：那是先绕过一个洞、又落进另一个洞的光线族。眉毛内还有
更细的高阶眉毛，无穷嵌套——双黑洞光学的分形结构。</p>
<p><b>双重透镜</b>——背景星空被两个洞先后弯折，两影之间的天区被
挤压复制成多重像。拖动「间距」观察两影接近时眉毛增强。</p>
""")

    def _refresh_kerr(self):
        m = self.params.mass_msun
        a = self.params.spin
        mk = KerrMetric(a)
        r_cam = self.camera.radius()
        dil = features.time_dilation(r_cam)

        def km(r_geo):
            return features.fmt_km(features.radius_km(r_geo, m))

        self.stats.setText(f"""
<h3>克尔黑洞（{features.fmt_mass(m)}，a = {a:.3f}）</h3>
<table cellspacing="4">
<tr><td>事件视界 r₊</td><td><b>{mk.horizon_radius():.3f} M = {km(mk.horizon_radius())}</b></td></tr>
<tr><td>能层外界（赤道）</td><td><b>2 M = {km(2.0)}</b></td></tr>
<tr><td>ISCO 顺行</td><td><b>{mk.isco_radius(True):.3f} M = {km(mk.isco_radius(True))}</b></td></tr>
<tr><td>ISCO 逆行</td><td><b>{mk.isco_radius(False):.3f} M = {km(mk.isco_radius(False))}</b></td></tr>
<tr><td>光子环 顺行/逆行</td><td><b>{mk.photon_sphere_radius(True):.3f} / {mk.photon_sphere_radius(False):.3f} M</b></td></tr>
</table>
<p><b>参考系拖拽</b>——自旋把周围时空拖着一起转：顺行轨道更「省力」，
ISCO 内移（吸积盘可以更贴近视界，辐射效率更高）；黑影被压成 D 形
（顺行侧光子能更近地掠过）；在能层内（r &lt; 2M 赤道）任何物体都
无法保持静止。试试「径向坠落」——L = 0 的粒子会被拖成螺旋线。</p>
<h3>相机位置（r = {r_cam:.1f} M）</h3>
<p>静态观察者时间膨胀 √(1−2M/r) = <b>{dil:.4f}</b></p>
""")
