"""Launch just the floating recorder. The Web console is optional."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


if __name__ == "__main__":
    from tkinter import messagebox

    try:
        from src.ui.overlay import Overlay
        window = Overlay()
        try:
            window.mainloop()
        finally:
            window.close()
    except Exception as exc:
        messagebox.showerror("爪印录制球 · 启动失败", str(exc))
        raise
