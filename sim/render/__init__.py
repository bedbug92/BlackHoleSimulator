"""渲染子包：着色器资源定位（兼容开发与 PyInstaller 打包）。"""
import sys
from pathlib import Path


def shader_dir():
    """返回 shaders 目录。

    PyInstaller onefile 会把数据解压到 sys._MEIPASS；此时源码 __file__
    的相对结构不保证可用，改从 _MEIPASS/sim/render/shaders 定位。
    开发运行则用本文件旁的 shaders/。
    """
    base = getattr(sys, "_MEIPASS", None)
    if base:
        return Path(base) / "sim" / "render" / "shaders"
    return Path(__file__).resolve().parent / "shaders"
