"""A non-activating, draggable recorder capsule. No browser or model at startup."""

import ctypes
import sys
import tkinter as tk
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Thread
from time import monotonic

from src.common.schema import load_config
from .jobs import Conflict, Jobs

ROOT = Path(__file__).resolve().parents[2]
BG, KEY = "#172232", "#ff00ff"
TEXT, BLUE, GOLD = "#f5f8ff", "#9fc2e3", "#ffd064"
RED, DIM_RED = "#ff444f", "#c62836"
FONT = ("Microsoft YaHei UI", -13)
WDA_EXCLUDEFROMCAPTURE = 0x00000011


def clock_text(seconds):
    minutes, seconds = divmod(seconds, 60)
    return f"{minutes:02}:{seconds:02}"


def _window_handle(window):
    # Tk's winfo_id is the client. Windows display affinity belongs to its wrapper.
    user = ctypes.windll.user32
    user.GetParent.restype = ctypes.c_void_p
    client = window.winfo_id()
    return ctypes.c_void_p(user.GetParent(ctypes.c_void_p(client)) or client)


def exclude_from_capture(window):
    """Keep the floating recorder visible locally and out of supported captures."""
    if sys.platform != "win32":
        return False
    try:
        hwnd = _window_handle(window)
        return bool(hwnd and ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE))
    except (AttributeError, OSError, tk.TclError):
        return False


def no_activate(window):
    """Change only our own Tk wrapper's extended style. No foreground switch on clicks."""
    if sys.platform == "win32":
        user = ctypes.windll.user32
        hwnd = _window_handle(window)
        style = user.GetWindowLongW(hwnd, -20)  # GWL_EXSTYLE
        user.SetWindowLongW(hwnd, -20, style | 0x08000000)  # WS_EX_NOACTIVATE


def button(parent, text, command, color="#304257"):
    widget = tk.Button(parent, text=text, command=command, font=FONT, takefocus=False,
                       bg=color, fg=TEXT, activebackground="#496783", activeforeground="white",
                       disabledforeground="#8ca0b6", relief="flat", bd=0, padx=8, pady=2, cursor="hand2")
    widget.pack(side="left", padx=2)
    return widget


class Overlay(tk.Tk):
    def __init__(self, root=ROOT):
        super().__init__()
        self.withdraw()
        self.title("爪印录制球")
        self.overrideredirect(True)
        self.attributes("-topmost", True)
        if sys.platform == "win32":
            self.attributes("-transparentcolor", KEY)
        self.configure(bg=KEY)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.jobs = Jobs(Path(root))
        self.closed = self.opening = False
        self.messages = SimpleQueue()
        self.notice = ""
        self.notice_until = 0
        self.last = self.press = None
        self.mini = True
        self.tick_id = None
        keys = load_config()["capture"]["hotkeys"]
        self.toggle = keys["toggle_record"].upper()
        self.hints = (f"{self.toggle} 暂停/继续    {keys['new_episode'].upper()} 分局    "
                      f"{keys['mark_highlight'].upper()} 高光    {keys['emergency_stop'].upper()} 停止保存")
        self._build_capsule()
        self._build_strip()
        self.ball.pack()
        self.update_idletasks()
        self._place(self.winfo_screenwidth() - 110, 18)
        self.update_idletasks()
        no_activate(self)
        self.deiconify()
        self.update_idletasks()
        exclude_from_capture(self)
        self._tick()

    def _build_capsule(self):
        self.ball = tk.Canvas(self, width=94, height=32, bg=KEY, bd=0, highlightthickness=0, cursor="hand2")
        for x in (0, 62):
            self.ball.create_oval(x, 0, x+32, 32, fill=BG, outline="")
        self.ball.create_rectangle(16, 0, 78, 32, fill=BG, outline="")
        self.dot = self.ball.create_oval(9, 10, 21, 22, fill=BLUE, outline="")
        self.counter = self.ball.create_text(48, 16, fill=TEXT, font=("Microsoft YaHei UI", -13, "bold"))
        self.frame_count = self.ball.create_text(48, 24, fill=BLUE, font=("Microsoft YaHei UI", -10))
        self.star = self.ball.create_text(80, 16, fill=GOLD, font=("Microsoft YaHei UI", -15))
        self._draggable(self.ball)

    def _build_strip(self):
        self.strip = tk.Frame(self, bg=BG, padx=6, pady=5)
        head = tk.Frame(self.strip, bg=BG)
        head.pack(fill="x", padx=2)
        self.light = tk.Label(head, font=FONT, text="●", bg=BG)
        self.light.pack(side="left")
        self.status = tk.Label(head, bg=BG, fg=TEXT, font=FONT, anchor="w", width=1)
        self.status.pack(side="left", expand=True, fill="x", padx=4)
        for widget in (self.light, self.status):
            self._draggable(widget)
        button(head, "缩成悬浮球", lambda: self.set_mini(True))
        button(head, "×", self.close)
        line = tk.Frame(self.strip, bg=BG)
        line.pack(pady=3)
        self.record_button = button(line, "开始录制", self.toggle_record, "#a82c3d")
        self.record_button.configure(width=7)
        self.stop_button = button(line, "停止保存", self.stop)
        self.episode_button = button(line, "新一局", lambda: self.command("new_episode"))
        self.highlight_button = button(line, "高光", lambda: self.command("mark_highlight"))
        self.highlight_button.configure(width=5)
        self.web_button = button(line, "打开训练台(浏览器)", self.open_web, "#165868")
        self.hint = tk.Label(self.strip, text=self.hints, bg=BG, fg=BLUE, anchor="w", width=1,
                             font=("Microsoft YaHei UI", -12))
        self.hint.pack(fill="x", padx=4)
        self._draggable(self.hint)

    def _draggable(self, widget):
        widget.bind("<ButtonPress-1>", self._down)
        widget.bind("<B1-Motion>", self._move)
        widget.bind("<ButtonRelease-1>", self._up)

    def _down(self, event):
        self.press = event.x_root, event.y_root, self.winfo_x(), self.winfo_y()
        self.dragged = False

    def _move(self, event):
        if not self.press:
            return
        x, y, left, top = self.press
        dx, dy = event.x_root - x, event.y_root - y
        if self.dragged or max(abs(dx), abs(dy)) >= 5:
            self.dragged = True
            self._place(left + dx, top + dy)

    def _up(self, event):
        if self.press:
            self._move(event)
            self.press = None
            if not self.dragged:
                self.set_mini(not self.mini)

    def _place(self, x, y):
        widget = self.ball if self.mini else self.strip
        w, h = widget.winfo_reqwidth(), widget.winfo_reqheight()
        x = max(0, min(x, self.winfo_screenwidth() - w))
        y = max(0, min(y, self.winfo_screenheight() - h))
        self.geometry(f"{w}x{h}+{x}+{y}")

    def set_mini(self, mini):
        if self.mini == mini:
            return
        x, y, width = self.winfo_x(), self.winfo_y(), self.winfo_width()
        previous, target = (self.strip, self.ball) if mini else (self.ball, self.strip)
        self.mini = mini
        previous.pack_forget()
        target.pack()
        self.update_idletasks()
        if x + width / 2 > self.winfo_screenwidth() / 2:
            x += width - target.winfo_reqwidth()
        self._place(x, y)
        self.update_idletasks()
        exclude_from_capture(self)

    def feedback(self, message, seconds=4):
        self.notice = message
        self.notice_until = monotonic() + seconds
        self.refresh_status()

    def toggle_record(self):
        self.notice = ""
        if self.jobs.process is not None:
            self.command("toggle_record")
            return
        try:
            self.jobs.start("record", ["scripts/record.py", "--autostart"])
            self.refresh_status()
        except (Conflict, OSError) as exc:
            self.feedback(str(exc))

    def command(self, name):
        try:
            self.jobs.record_command(name)
        except (Conflict, OSError) as exc:
            self.feedback(str(exc))

    def stop(self):
        try:
            self.jobs.stop("record")
        except Conflict:
            pass
        self.refresh_status()

    def open_web(self):
        if self.opening:
            return
        self.opening = True
        self.feedback("正在打开浏览器训练台…", 12)
        messages = self.messages

        def launch():
            try:
                from .launcher import open_console
                open_console()
                messages.put("已打开训练台。录像封尾后会出现在录像库。")
            except Exception as exc:
                messages.put(str(exc))

        Thread(target=launch, daemon=True).start()

    def _tick(self):
        try:
            self.notice = self.messages.get_nowait()
            self.notice_until = monotonic() + 6
            self.opening = False
        except Empty:
            pass
        self.refresh_status()
        self.tick_id = self.after(200, self._tick)

    def refresh_status(self):
        state = self.jobs.state()
        status = state["status"]
        active = status == "running"
        recording = active and state["recorded_seconds"] is not None
        ready = active and state["ready"]
        saved = state["saved_frames"]
        text, color, detail = "录", BLUE, "待机 · 点击开始录制"
        now = monotonic()
        hint = self.notice if self.notice and now < self.notice_until else self.hints
        if recording:
            text = clock_text(state["recorded_seconds"])
            color = RED if int(now * 2) % 2 else DIM_RED
            detail = f"录制中 {text}  ·  {state['frames']} 帧  ·  第{state['episode']}局"
            if state["highlight"]:
                detail += " ★ 高光"
        elif status == "stopping":
            text, color, detail = "保存中", GOLD, "正在停止，等待视频保存…"
        elif active and not ready:
            text, color, detail = "启动中", GOLD, "正在启动录制…"
        elif active and state["waiting_for_game"]:
            text, color, detail = "等待中", GOLD, "等待《猛兽派对》窗口…"
        elif active:
            text, color = "已暂停", BLUE
            detail = f"已暂停 · 已保存 {saved} 帧" if saved else "已暂停 · 点击继续录制"
        elif status == "failed":
            text, color, detail = "异常", GOLD, "录制失败 · 请检查游戏和录制环境"
            hint = state["logs"][-2] if len(state["logs"]) > 1 else hint
        elif saved:
            detail = f"已停止 · 最近一段已保存 {saved} 帧"
        elif status in ("stopped", "done"):
            detail = "已停止 · 没有新录像"
        mark = "★" if recording and state["highlight"] else ""
        display = text, color, detail, hint, mark, ready, status, self.opening
        if display == self.last:
            return
        self.last = display
        self.ball.itemconfigure(self.dot, fill=color)
        self.ball.coords(self.counter, 48, 9 if recording else 16)
        self.ball.itemconfigure(self.counter, text=text)
        self.ball.itemconfigure(self.frame_count, text=f"{state['frames']} 帧" if recording else "")
        self.ball.itemconfigure(self.star, text=mark)
        self.light.configure(fg=color)
        self.status.configure(text=detail)
        self.hint.configure(text=hint)
        waiting = active and state["waiting_for_game"]
        action = "开始录制"
        if recording:
            action = "暂停"
        elif ready:
            action = "等待中" if waiting else "继续录制"
        disabled = status == "stopping" or (active and (not ready or waiting))
        self.record_button.configure(text=action, state="disabled" if disabled else "normal")
        self.stop_button.configure(state="normal" if active else "disabled")
        self.episode_button.configure(state="normal" if recording else "disabled")
        self.highlight_button.configure(state="normal" if recording else "disabled",
                                        fg=GOLD if mark else TEXT, text="高光 ★" if mark else "高光")
        self.web_button.configure(state="disabled" if self.opening else "normal")

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.tick_id is not None:
            self.after_cancel(self.tick_id)
        self.withdraw()
        self.jobs.close()
        self.destroy()
