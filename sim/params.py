"""模拟器全局参数（控制面板与渲染器共享的单一状态对象）。"""
from dataclasses import dataclass


@dataclass
class SimParams:
    # 黑洞
    mass_msun: float = 4.3e6     # 默认：银河系中心 Sgr A* 量级
    spin: float = 0.0            # 预留：克尔自旋 a/M（本版恒为 0）

    # 时间
    time_speed: float = 40.0     # 模拟时间流速（每真实秒多少 M）
    paused: bool = False
    sim_time: float = 0.0        # 累计模拟时间（M 单位，驱动吸积盘旋转）

    # 吸积盘
    disk_on: bool = True
    disk_inner: float = 6.0      # 内半径（M），物理上为 ISCO
    disk_outer: float = 16.0
    disk_bright: float = 1.0

    # 相对论效应开关（教学对比用）
    lensing: bool = True
    doppler: bool = True
    redshift: bool = True

    # 粒子
    show_particles: bool = True

    # 双黑洞（Majumdar-Papapetrou 精确度规：极端带电、静态平衡；
    # 互绕为准静态近似动画）
    binary_on: bool = False
    binary_ratio: float = 1.0     # 质量比 m2/m1 ∈ [0.1, 1]
    binary_sep: float = 30.0      # 间距（M 单位，总质量固定为 2）
    binary_orbit: bool = True     # 互绕动画（开普勒频率，准静态）
    binary_tidal: float = 1.0     # 潮汐效应强度（0 关闭，1 物理尺度，>1 夸张）
    binary_tint1: tuple = (1.0, 1.0, 1.0)      # 洞 1 吸积盘色调
    binary_tint2: tuple = (0.72, 0.84, 1.0)    # 洞 2 吸积盘色调（默认偏蓝以示区分）

    # 画质
    res_scale: float = 0.75      # 渲染分辨率缩放
    max_steps: int = 260         # 光线积分步数上限
