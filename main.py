"""黑洞模拟器入口。

用法：
    python main.py                      正常启动
    python main.py --screenshot out.png 启动 2 秒后截图保存并退出（验证用）
"""
import sys

from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QColor, QPalette, QSurfaceFormat
from PySide6.QtWidgets import QApplication


def _dark_palette(app):
    app.setStyle("Fusion")
    p = QPalette()
    bg = QColor(30, 32, 38)
    base = QColor(22, 24, 28)
    text = QColor(225, 228, 235)
    p.setColor(QPalette.Window, bg)
    p.setColor(QPalette.WindowText, text)
    p.setColor(QPalette.Base, base)
    p.setColor(QPalette.AlternateBase, bg)
    p.setColor(QPalette.Text, text)
    p.setColor(QPalette.Button, bg)
    p.setColor(QPalette.ButtonText, text)
    p.setColor(QPalette.ToolTipBase, base)
    p.setColor(QPalette.ToolTipText, text)
    p.setColor(QPalette.Highlight, QColor(70, 120, 200))
    p.setColor(QPalette.HighlightedText, QColor(255, 255, 255))
    p.setColor(QPalette.PlaceholderText, QColor(140, 145, 155))
    p.setColor(QPalette.Disabled, QPalette.Text, QColor(120, 125, 135))
    p.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(120, 125, 135))
    app.setPalette(p)


def main():
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.CoreProfile)
    fmt.setSwapInterval(1)
    QSurfaceFormat.setDefaultFormat(fmt)

    app = QApplication(sys.argv)
    _dark_palette(app)

    from sim.ui.main_window import MainWindow
    win = MainWindow()
    win.show()

    if "--screenshot" in sys.argv:
        out = sys.argv[sys.argv.index("--screenshot") + 1]

        def capture():
            img = win.gl.grabFramebuffer()
            img.save(out)
            win.grab().save(out.replace(".png", "_ui.png"))
            print(f"截图已保存: {out}")
            app.quit()

        QTimer.singleShot(2500, capture)

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
