"""Own one foreground job, its output stream and its temporary metrics file."""

import json
import os
import re
import subprocess
import sys
from collections import deque
from pathlib import Path
from threading import RLock, Thread
from time import monotonic


class Conflict(Exception):
    pass


RECORD_COMMANDS = {"toggle_record": "t", "new_episode": "e", "mark_highlight": "h"}


class Jobs:
    def __init__(self, root):
        self.root = root
        self.lock = RLock()
        self.process = None
        self.closed = False
        self.kind = None
        self.status = "idle"
        self.logs = deque(maxlen=120)
        self.metrics = deque(maxlen=1000)
        self.epochs = deque(maxlen=1000)
        self.offset = 0
        self.metrics_file = None
        self.reader = None
        self.revision = 0
        self.recorded_since = None
        self.ready = False
        self.waiting_for_game = False
        self.frames = self.saved_frames = 0
        self.episode = 0
        self.highlight = False
        self.driver = ""

    def require_idle(self):
        if self.closed or self.process is not None:
            raise Conflict("已有任务运行中，请先停止当前任务。")

    def start(self, kind, args, workspace=None, metrics_file=None):
        with self.lock:
            self.require_idle()
            command = [sys.executable, "-u", str(Path(__file__).with_name("runner.py")), *args]
            proc = subprocess.Popen(
                command, cwd=self.root, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            self.process = proc
            self.kind, self.status = kind, "running"
            self.recorded_since = None
            self.waiting_for_game = kind == "record" and "--autostart" in args
            self.ready = self.highlight = False
            self.episode = self.frames = self.saved_frames = 0
            self.driver = ""
            self.logs.clear()
            self.logs.append("正在启动…")
            if kind == "train":
                self.metrics_file = metrics_file
                self.offset = 0
                self.metrics.clear()
                self.epochs.clear()
            self.reader = Thread(target=self._read, args=(proc, workspace), daemon=True)
            self.reader.start()

    def _log(self, line):
        # Track transitions as they arrive, even when earlier logs leave the bounded tail.
        if self.kind == "record":
            if line == "@rec ready":
                self.ready = True
                return
            if count := re.fullmatch(r"@rec frames (\d+)", line):
                if self.recorded_since is None:
                    self.recorded_since = monotonic()
                    self.episode, self.highlight = 1, False
                self.waiting_for_game = False
                self.frames = int(count[1])
                return
        self.logs.append(line[-1600:])
        if line.startswith("Saved "):
            self.revision += 1
        if self.kind == "record":
            if line.startswith("等待《猛兽派对》窗口"):
                self.waiting_for_game = True
                self.recorded_since = None
            elif line.startswith("正在录制"):
                self.waiting_for_game = False
                self.recorded_since = monotonic()
                self.frames, self.episode, self.highlight = 0, 1, False
            elif match := re.fullmatch(r"对局 (\d+)\s+高光 (True|False)", line):
                self.episode, self.highlight = int(match[1]) + 1, match[2] == "True"
            elif line.startswith(("Saved ", "窗口已关闭或最小化", "未找到匹配")):
                if saved := re.match(r"Saved (\d+) frames", line):
                    self.saved_frames = self.frames = int(saved[1])
                    self.waiting_for_game = False
                self.recorded_since = None
                self.highlight = False
        elif self.kind == "play" and line in ("人工接管", "模型控制", "已停止控制", "已退出"):
            self.driver = line

    def _read(self, proc, workspace):
        with proc.stdout:
            for line in proc.stdout:
                with self.lock:
                    self._log(line.rstrip())
        code = proc.wait()
        with self.lock:
            proc.stdin.close()
            self._metrics()
            if workspace:
                self.metrics_file = None
                try:
                    workspace.cleanup()
                except OSError as exc:
                    self.logs.append(f"临时目录清理失败 {exc}")
            self.process = None
            self.ready = False
            self.waiting_for_game = False
            self.recorded_since = None
            self.revision += 1
            if code:
                self.logs.append(f"任务异常退出，退出码 {code}")
                self.status = "failed"
            else:
                self.status = "stopped" if self.status == "stopping" else "done"
                self.logs.append("任务已结束")

    def _metrics(self):
        if not self.metrics_file or not self.metrics_file.exists():
            return
        with self.metrics_file.open("rb") as stream:
            stream.seek(self.offset)
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                self.offset += len(line)
                try:
                    item = json.loads(line)
                    json.dumps(item, allow_nan=False)
                except ValueError:
                    continue
                if isinstance(item, dict):
                    if item.get("event") == "epoch_end":
                        self.epochs.append(item)
                    elif item.get("event") == "step":
                        self.metrics.append(item)

    def state(self):
        with self.lock:
            self._metrics()
            seconds = None if self.recorded_since is None else int(monotonic() - self.recorded_since)
            return dict(kind=self.kind, status=self.status, logs=list(self.logs),
                        ready=self.ready, waiting_for_game=self.waiting_for_game,
                        frames=self.frames, saved_frames=self.saved_frames,
                        recorded_seconds=seconds, episode=self.episode,
                        highlight=self.highlight, driver=self.driver,
                        steps=list(self.metrics), epochs=list(self.epochs), revision=self.revision)

    def record_command(self, name):
        with self.lock:
            if self.kind != "record" or self.status != "running" or not self.ready:
                raise Conflict("录制器尚未就绪。")
            if name != "toggle_record" and self.recorded_since is None:
                raise Conflict("请先在游戏内开始录制。")
            self.process.stdin.write(RECORD_COMMANDS[name])
            self.process.stdin.flush()

    def stop(self, kind):
        with self.lock:
            if self.process is None or self.kind != kind:
                raise Conflict("对应任务已结束，请刷新状态。")
            if self.status != "stopping":
                self.status = "stopping"
                self.logs.append("正在安全停止，请等待文件保存完成…")
                self.process.stdin.close()

    def close(self):
        with self.lock:
            self.closed = True
            proc = self.process
            if proc is not None:
                self.stop(self.kind)
        if proc is not None:
            try:
                proc.wait(timeout=25)
            except subprocess.TimeoutExpired:
                proc.kill()
            self.reader.join(timeout=5)
