"""教学面板使用的特征量换算（几何单位 → 物理单位）。"""
import math

from . import constants as C


def radius_km(r_over_m, mass_msun):
    """任意几何半径（M 单位）换算为公里。"""
    return C.GEO_M_SUN_KM * r_over_m * mass_msun


def rs_km(mass_msun):
    """事件视界（史瓦西半径）r_s = 2GM/c²，单位：公里。"""
    return 2.0 * C.GEO_M_SUN_KM * mass_msun


def photon_sphere_km(mass_msun):
    """光子球半径 1.5 r_s，单位：公里。"""
    return 3.0 * C.GEO_M_SUN_KM * mass_msun


def isco_km(mass_msun):
    """最内稳定圆轨道 ISCO = 3 r_s，单位：公里。"""
    return 6.0 * C.GEO_M_SUN_KM * mass_msun


def time_dilation(r_over_m):
    """静止观察者的引力时间膨胀因子 √(1 - 2M/r)。"""
    return math.sqrt(max(0.0, 1.0 - 2.0 / r_over_m))


def circular_speed_c(r_over_m):
    """静态观察者测得的圆轨道速度（以 c 为单位）：v = 1/√(r/M - 2)。

    在 ISCO（r = 6M）处恰为 0.5c。
    """
    if r_over_m <= 3.0:
        return float("nan")
    return 1.0 / math.sqrt(r_over_m - 2.0)


def orbit_period_s(r_over_m, mass_msun):
    """远处观察者测得的圆轨道周期 T = 2π·√(r³/M)（坐标时），单位：秒。"""
    t_geo = 2.0 * math.pi * r_over_m ** 1.5     # 以 M 为单位
    return t_geo * C.GEO_M_SUN_S * mass_msun


def fmt_mass(mass_msun):
    """把太阳质量数格式化为中文可读字符串。"""
    if mass_msun < 1.0e4:
        return f"{mass_msun:,.1f} 倍太阳质量"
    if mass_msun < 1.0e8:
        return f"{mass_msun / 1.0e4:.2f} 万倍太阳质量"
    return f"{mass_msun / 1.0e8:.2f} 亿倍太阳质量"


def fmt_km(km):
    """公里数格式化（大数用万/亿公里，更大用光年）。"""
    ly = 9.4607e12
    if km >= 0.1 * ly:
        return f"{km / ly:.3f} 光年"
    if km >= 1.0e8:
        return f"{km / 1.0e8:.2f} 亿公里"
    if km >= 1.0e4:
        return f"{km / 1.0e4:.2f} 万公里"
    return f"{km:,.1f} 公里"
