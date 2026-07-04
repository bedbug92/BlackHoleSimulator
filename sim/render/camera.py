"""轨道相机：绕黑洞中心旋转 + 缩放，并生成与光线着色器一致的投影矩阵。"""
import math

import numpy as np


class OrbitCamera:
    MIN_DIST = 2.4     # 不允许进入视界（r_s = 2）
    MAX_DIST = 400.0

    def __init__(self):
        self.az = 0.9        # 方位角（弧度）
        self.el = 0.20       # 仰角：略高于吸积盘面，电影感视角
        self.dist = 28.0     # 距离（M 单位）
        self.fov_deg = 62.0
        # 坠入模式：沿 E=1 径向自由落体测地线（dr/dτ = -√(2/r)），
        # 该观察者的局域标架在视界处完全正则，可一路渲染到奇点附近
        self.mode = "orbit"                       # "orbit" | "infall" | "ride"
        self.infall_r = 0.0                       # 当前半径（M）
        self.infall_dir = np.array([1.0, 0.0, 0.0])   # 径向单位向量（位置方向）
        self.look_tilt = 1.15                     # 视线与「正对黑洞」方向的夹角
        self.look_yaw = 0.0
        # 骑乘模式：相机附着在一颗测地线粒子上（每帧由粒子系统同步）
        self.ride_pos = np.array([10.0, 0.0, 0.0])
        self.ride_vel = np.zeros(3)               # 静态观察者测得的 3-速度（世界系）
        self.ride_gamma = 1.0
        self.ride_normal = np.array([0.0, 1.0, 0.0])  # 轨道面法向

    @property
    def tan_half_fov(self):
        return math.tan(math.radians(self.fov_deg) * 0.5)

    def position(self):
        if self.mode == "infall":
            return self.infall_dir * self.infall_r
        if self.mode == "ride":
            return self.ride_pos
        ce, se = math.cos(self.el), math.sin(self.el)
        ca, sa = math.cos(self.az), math.sin(self.az)
        return np.array([self.dist * ce * ca,
                         self.dist * se,
                         self.dist * ce * sa])

    def radius(self):
        """相机当前史瓦西半径（M）。"""
        if self.mode == "infall":
            return self.infall_r
        if self.mode == "ride":
            return float(np.linalg.norm(self.ride_pos))
        return self.dist

    def basis(self):
        """返回 (pos, right, up, fwd)，与着色器光线生成使用同一组基。"""
        pos = self.position()
        if self.mode == "orbit":
            fwd = -pos / np.linalg.norm(pos)      # 轨道模式：看向黑洞中心
            up_ref = np.array([0.0, 1.0, 0.0])
        else:
            fwd = self._look_fwd()
            up_ref = pos / np.linalg.norm(pos)
        right = np.cross(fwd, up_ref)
        n = np.linalg.norm(right)
        if n < 1e-6:                              # 视线与参考轴平行时退化
            right = np.array([1.0, 0.0, 0.0])
        else:
            right /= n
        up = np.cross(right, fwd)
        return pos, right, up, fwd

    def _look_fwd(self):
        """坠入/骑乘视线：以「正对黑洞」为极轴的球面环顾（tilt/yaw 可拖拽）。

        yaw = 0 的横向参考方向：骑乘模式取运动方向（前方即所向），
        坠入模式取任意固定参考。
        """
        pos = self.position()
        down = -pos / np.linalg.norm(pos)
        if self.mode == "ride" and np.linalg.norm(self.ride_vel) > 1e-6:
            ea = self.ride_vel - (self.ride_vel @ down) * down
            n = np.linalg.norm(ea)
            if n > 1e-6:
                ea = ea / n
            else:
                ea = None
        else:
            ea = None
        if ea is None:
            ref = (np.array([0.0, 1.0, 0.0]) if abs(down[1]) < 0.9
                   else np.array([1.0, 0.0, 0.0]))
            ea = np.cross(down, ref)
            ea /= np.linalg.norm(ea)
        eb = np.cross(down, ea)
        t, y = self.look_tilt, self.look_yaw
        return (down * math.cos(t)
                + (ea * math.cos(y) + eb * math.sin(y)) * math.sin(t))

    # ---------- 坠入模式 ----------
    def start_infall(self):
        self.mode = "infall"
        self.infall_r = self.dist
        self.infall_dir = np.array([
            math.cos(self.el) * math.cos(self.az),
            math.sin(self.el),
            math.cos(self.el) * math.sin(self.az)])
        self.look_tilt = 1.15
        self.look_yaw = 0.0

    def stop_infall(self):
        self.mode = "orbit"

    # ---------- 骑乘模式 ----------
    def start_ride(self):
        self.mode = "ride"
        self.look_tilt = 0.9      # 默认视角：黑洞与前进方向同框
        self.look_yaw = 0.0

    def stop_ride(self):
        self.mode = "orbit"

    def sync_ride(self, pos, vel, gamma, normal):
        """每帧由粒子系统同步骑乘粒子的运动学状态。"""
        self.ride_pos = np.asarray(pos, dtype=float)
        self.ride_vel = np.asarray(vel, dtype=float)
        self.ride_gamma = float(gamma)
        self.ride_normal = np.asarray(normal, dtype=float)

    def step_infall(self, dtau):
        """按固有时推进 E=1 径向自由落体（解析解），返回新半径。"""
        r32 = self.infall_r ** 1.5 - 1.5 * math.sqrt(2.0) * dtau
        self.infall_r = max(r32, 1e-9) ** (2.0 / 3.0)
        return self.infall_r

    @property
    def infall_speed(self):
        """壳层观察者测得的下落速度 √(2M/r)（视界内 > 1 亦为正则参量）。"""
        return math.sqrt(2.0 / max(self.infall_r, 1e-6))

    @staticmethod
    def infall_tau_to_singularity(r):
        """从半径 r 到奇点的剩余固有时 τ = (2/3)·r^{3/2}/√2。"""
        return (2.0 / 3.0) * r ** 1.5 / math.sqrt(2.0)

    def rotate(self, d_az, d_el):
        if self.mode in ("infall", "ride"):
            self.look_yaw = (self.look_yaw + d_az) % (2.0 * math.pi)
            self.look_tilt = max(0.06, min(3.08, self.look_tilt + d_el))
            return
        self.az = (self.az + d_az) % (2.0 * math.pi)
        self.el = max(-1.45, min(1.45, self.el + d_el))

    def zoom(self, factor):
        if self.mode != "orbit":
            return
        self.dist = max(self.MIN_DIST, min(self.MAX_DIST, self.dist * factor))

    def view_proj(self, aspect, near=0.1, far=5000.0):
        """列向量约定的 P @ V，返回 float32（上传前转列主序）。"""
        pos, right, up, fwd = self.basis()
        view = np.eye(4)
        view[0, :3], view[0, 3] = right, -right @ pos
        view[1, :3], view[1, 3] = up, -up @ pos
        view[2, :3], view[2, 3] = -fwd, fwd @ pos
        t = self.tan_half_fov
        proj = np.zeros((4, 4))
        proj[0, 0] = 1.0 / (aspect * t)
        proj[1, 1] = 1.0 / t
        proj[2, 2] = -(far + near) / (far - near)
        proj[2, 3] = -2.0 * far * near / (far - near)
        proj[3, 2] = -1.0
        return (proj @ view).astype(np.float32)
