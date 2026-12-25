"""HTTP and process integration tests. UI_MODEL_SMOKE=1 also trains a tiny real model."""

import base64
import gc
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ui.server import Server


def pump_until(window, condition, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        window.update()
        if condition():
            return
        time.sleep(0.02)
    raise AssertionError((window.status["text"], window.jobs.state()["logs"]))


class CaptureExclusionTests(unittest.TestCase):
    def test_windows_excludes_tk_wrapper_and_tolerates_unsupported_api(self):
        from src.ui import overlay

        window = Mock()
        window.winfo_id.return_value = 123
        with patch.object(overlay, "sys", platform="win32"), \
                patch.object(overlay.ctypes, "windll", create=True) as dll:
            user = dll.user32
            user.GetParent.return_value = 456
            user.SetWindowDisplayAffinity.return_value = 1
            self.assertTrue(overlay.exclude_from_capture(window))
            self.assertEqual(user.GetParent.call_args.args[0].value, 123)
            hwnd, affinity = user.SetWindowDisplayAffinity.call_args.args
            self.assertEqual((hwnd.value, affinity), (456, 0x11))
            user.SetWindowDisplayAffinity.return_value = 0
            self.assertFalse(overlay.exclude_from_capture(window))
            user.SetWindowDisplayAffinity.side_effect = OSError("unsupported")
            self.assertFalse(overlay.exclude_from_capture(window))
            del user.SetWindowDisplayAffinity
            self.assertFalse(overlay.exclude_from_capture(window))

    def test_non_windows_skips_native_calls(self):
        from src.ui import overlay

        window = Mock()
        with patch.object(overlay, "sys", platform="linux"):
            self.assertFalse(overlay.exclude_from_capture(window))
        window.winfo_id.assert_not_called()

    @unittest.skipUnless(sys.platform == "win32", "Windows desktop")
    def test_exclusion_applied_after_show_and_on_each_mode_change(self):
        from src.ui.overlay import Overlay

        modes = []
        with patch("src.ui.overlay.exclude_from_capture",
                   side_effect=lambda win: modes.append((win.winfo_ismapped(), win.mini))):
            window = Overlay()
            try:
                window.set_mini(False)
                window.set_mini(True)
            finally:
                window.close()
        self.assertEqual(modes, [(True, True), (True, False), (True, True)])


@unittest.skipUnless(sys.platform == "win32", "Windows desktop")
class OverlayTests(unittest.TestCase):
    def setUp(self):
        from src.ui.overlay import Overlay
        # Dispose the previous Tk interpreter on this thread before constructing the next.
        gc.collect()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.window = Overlay(self.root)
        self.addCleanup(self.window.close)
        self.window.update()

    def test_click_drag_and_nonactivation(self):
        import ctypes
        win = self.window
        self.assertTrue(win.attributes("-topmost"))
        self.assertTrue(win.overrideredirect())
        self.assertTrue(win.mini)
        self.assertLess(win.winfo_width(), 100)
        self.assertEqual(win.ball.itemcget(win.counter, "text"), "录")
        user = ctypes.windll.user32
        hwnd = user.GetParent(win.winfo_id())
        self.assertTrue(user.GetWindowLongW(hwnd, -20) & 0x08000000)
        old = win.winfo_x()
        win.ball.event_generate("<ButtonPress-1>", x=20, y=15)
        win.ball.event_generate("<B1-Motion>", x=-15, y=20)
        win.update()
        win.ball.event_generate("<ButtonRelease-1>", x=20, y=15)
        self.assertTrue(win.mini)
        self.assertLess(win.winfo_x(), old)
        win.ball.event_generate("<ButtonPress-1>", x=20, y=15)
        win.ball.event_generate("<ButtonRelease-1>", x=21, y=15)
        win.update()
        self.assertFalse(win.mini)
        self.assertTrue(win.record_button.winfo_ismapped())
        self.assertTrue(win.web_button.winfo_ismapped())
        self.assertIn("F10", win.hint["text"])
        self.assertEqual(win.episode_button["state"], "disabled")
        win.set_mini(True)
        win.update()
        self.assertTrue(win.ball.winfo_ismapped())

    def test_blink_timer_frames_and_highlight(self):
        from src.ui.overlay import RED, DIM_RED
        win = self.window
        jobs = win.jobs
        jobs.kind, jobs.status = "record", "running"
        jobs.waiting_for_game = True
        win.refresh_status()
        self.assertEqual(win.status["text"], "正在启动录制…")
        jobs._log("@rec ready")
        win.refresh_status()
        self.assertEqual(win.status["text"], "等待《猛兽派对》窗口…")
        self.assertEqual(win.record_button["state"], "disabled")
        self.assertEqual(win.stop_button["state"], "normal")
        jobs._log("正在录制 Synthetic")
        jobs._log("@rec frames 2460")
        jobs._log("对局 1  高光 True")
        with patch.object(win, "lift", side_effect=AssertionError), \
                patch.object(win, "focus_force", side_effect=AssertionError), \
                patch("src.ui.jobs.monotonic", return_value=jobs.recorded_since + 84), \
                patch("src.ui.overlay.monotonic", side_effect=[1, 1.5]):
            win.refresh_status()
            self.assertEqual(win.ball.itemcget(win.counter, "text"), "01:24")
            self.assertEqual(win.ball.itemcget(win.frame_count, "text"), "2460 帧")
            self.assertEqual(win.ball.itemcget(win.star, "text"), "★")
            self.assertIn("2460 帧", win.status["text"])
            self.assertIn("第2局", win.status["text"])
            self.assertEqual(win.ball.itemcget(win.dot, "fill"), DIM_RED)
            win.refresh_status()
            self.assertEqual(win.ball.itemcget(win.dot, "fill"), RED)
        jobs._log("Saved 2461 frames")
        win.refresh_status()
        self.assertIn("已保存 2461 帧", win.status["text"])
        self.assertEqual(win.ball.itemcget(win.star, "text"), "")
        self.assertEqual(win.ball.itemcget(win.frame_count, "text"), "")
        self.assertEqual(win.record_button["text"], "继续录制")

    def test_stop_while_waiting_for_game(self):
        scripts = self.root / "scripts"
        scripts.mkdir()
        (scripts / "record.py").write_text("""
import sys
from threading import Event
from src.control.wininput import WinInput, virtual_key
assert sys.argv[1:] == ["--autostart"]
WinInput.__base__.__enter__ = lambda self: self
WinInput.__base__.__exit__ = lambda *args: None
stop = Event()
with WinInput({virtual_key("f12"): stop.set}):
    assert stop.wait(6)
""", encoding="utf-8")
        win = self.window
        win.set_mini(False)
        with patch.object(win.jobs, "start", wraps=win.jobs.start) as start:
            win.record_button.invoke()
            start.assert_called_once_with("record", ["scripts/record.py", "--autostart"])
        pump_until(win, lambda: win.status["text"] == "等待《猛兽派对》窗口…")
        self.assertEqual(win.ball.itemcget(win.counter, "text"), "等待中")
        self.assertIsNone(win.jobs.recorded_since)
        win.stop_button.invoke()
        pump_until(win, lambda: win.jobs.process is None)
        self.assertEqual(win.jobs.status, "stopped")
        self.assertFalse(win.jobs.state()["waiting_for_game"])

    def test_real_recorder_controls_with_synthetic_screen(self):
        # Only replace OS input and the screen. Run the actual recorder loop,
        # UI command pipe, event queue, file writer and graceful finalization.
        scripts = self.root / "scripts"
        scripts.mkdir()
        (scripts / "record.py").write_text("""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import runpy
import sys
import numpy as np
from src.capture import recorder
from src.common import schema
assert sys.argv[1:] == ["--autostart"]
base = recorder.WinInput.__base__
base.__enter__ = lambda self: self
base.__exit__ = lambda *args: None
base.check = lambda self: None
base.snapshot = lambda *args: ([0]*6,[0]*3,0,0)
blank = np.zeros((180,320,3),np.uint8)
recorder.Screen = lambda size: nullcontext(SimpleNamespace(grab=lambda area: blank))
recorder.target = lambda *args, **kwargs: (42, "Synthetic") if Path("game-open").exists() else (None, "")
recorder.bounds = lambda *args, **kwargs: (0,0,320,180)
recorder.foreground = lambda: 0 if Path("unfocused").exists() else 42
cfg = schema.load_config()
cfg["capture"]["video_codec_preference"] = ["mp4v"]
schema.load_config = lambda path: cfg
sys.argv.extend(["--output-dir", str(Path.cwd() / "data/raw")])
runpy.run_path(str(Path(recorder.__file__).resolve().parents[2] / "scripts/record.py"), run_name="__main__")
""", encoding="utf-8")
        win = self.window
        win.set_mini(False)
        win.record_button.invoke()
        pump_until(win, lambda: "等待《猛兽派对》窗口…" in win.jobs.state()["logs"])
        self.assertIsNone(win.jobs.recorded_since)
        (self.root / "game-open").touch()
        pump_until(win, lambda: win.jobs.frames >= 8 and win.record_button["text"] == "暂停")
        proc = win.jobs.process
        unfocused = self.root / "unfocused"
        unfocused.touch()
        win.set_mini(True)
        win.update()
        start_frames = win.jobs.frames
        win.ball.event_generate("<ButtonPress-1>", x=20, y=15)
        win.ball.event_generate("<B1-Motion>", x=-10, y=20)
        win.ball.event_generate("<ButtonRelease-1>", x=-10, y=20)
        win.after(150, unfocused.unlink)
        pump_until(win, lambda: win.jobs.frames > start_frames)
        self.assertTrue(win.mini)
        win.set_mini(False)
        self.assertIs(win.jobs.process, proc)
        # A second application must not share global F9 with the recorder.
        from src.ui.jobs import Jobs
        other = Jobs(self.root)
        self.addCleanup(other.close)
        (scripts / "play.py").write_text("print('unexpected start')", encoding="utf-8")
        other.start("play", ["scripts/play.py"])
        pump_until(win, lambda: other.process is None)
        self.assertIn("热键已被使用", "\n".join(other.state()["logs"]))
        win.episode_button.invoke()
        win.highlight_button.invoke()
        pump_until(win, lambda: "第2局" in win.status["text"] and win.jobs.highlight)
        win.record_button.invoke()
        pump_until(win, lambda: "已保存" in win.status["text"])
        # The recorder ignores repeated toggle edges within its 300 ms debounce interval.
        win.after(350, win.record_button.invoke)
        pump_until(win, lambda: win.jobs.recorded_since is not None and win.jobs.frames > 0)
        self.assertIs(win.jobs.process, proc)
        win.stop_button.invoke()
        pump_until(win, lambda: "已停止" in win.status["text"])
        self.assertEqual(win.jobs.status, "stopped")
        from src.ui.server import Console
        sessions = Console(self.root).library()["sessions"]
        self.assertEqual(len(sessions), 2)
        self.assertTrue(all(s["frames"] > 0 for s in sessions))
        self.assertFalse(list((self.root / "data/raw").glob("*.partial")))
        win.record_button.invoke()
        pump_until(win, lambda: win.jobs.ready)
        proc = win.jobs.process
        win.close()
        self.assertEqual(proc.poll(), 0)

    def test_web_button_runs_off_ui_thread(self):
        from threading import Event
        win = self.window
        win.set_mini(False)
        gate = Event()
        with patch("src.ui.launcher.open_console", side_effect=lambda: gate.wait(2)) as launch:
            win.web_button.invoke()
            win.open_web()
            self.assertTrue(win.opening)
            gate.set()
            pump_until(win, lambda: not win.opening)
            launch.assert_called_once_with()
            self.assertIn("已打开训练台", win.hint["text"])
        with patch("src.ui.launcher.open_console", side_effect=RuntimeError("端口已占用")):
            win.web_button.invoke()
            pump_until(win, lambda: not win.opening)
            self.assertIn("端口已占用", win.hint["text"])


class ConsoleTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.server = Server(0, self.root)
        self.app = self.server.console
        self.addCleanup(self.server.server_close)
        self.thread = Thread(target=self.server.serve_forever, args=(0.03,), daemon=True)
        self.thread.start()
        self.addCleanup(self.server.shutdown)

    def request(self, path, data=None, status=200, headers=None):
        conn = HTTPConnection("127.0.0.1", self.server.server_port, timeout=90)
        try:
            conn.request("POST" if data is not None else "GET", path,
                         json.dumps(data) if data is not None else None,
                         {"Content-Type": "application/json", **(headers or {})})
            response = conn.getresponse()
            body = response.read().decode()
            self.assertEqual(response.status, status, body[:500])
            if path == "/app.js":
                self.assertIn("javascript", response.getheader("Content-Type"))
            return json.loads(body) if path.startswith("/api/") else body
        finally:
            conn.close()

    def fixture(self, source="raw"):
        folder = self.root / "data" / source / "session_test"
        folder.mkdir(parents=True)
        (folder / "meta.json").write_text('{"fps": 2, "notes": "地图"}', encoding="utf-8")
        (folder / "actions.jsonl").write_text('{"frame_idx":0}\n{"frame_idx":1}\n')
        (folder / "video.mp4").write_bytes(b"0" * 1048576)
        return folder

    def checkpoint(self):
        self.app.models.mkdir()
        model = self.app.models / "test.pt"
        model.touch()
        return model

    def wait_for(self, predicate, timeout=10):
        start = time.monotonic()
        while time.monotonic() - start < timeout:
            state = self.request("/api/state")
            if predicate(state):
                return state
            time.sleep(0.05)
        self.fail(state["logs"])

    def test_home_and_config(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")
        self.assertIn("录制中心", self.request("/"))
        self.assertIn("inspect", self.request("/app.js"))
        self.assertIn(".panel", self.request("/style.css"))
        self.assertIn("symbol", self.request("/icons.svg"))
        cfg = self.request("/api/config")
        self.assertEqual(cfg["capture"]["hotkeys"]["toggle_record"], "f9")
        self.assertIn("batch_size", cfg["train"])
        self.request("/../configs/default.yaml", status=404)
        self.request("/api/start", {"kind": "record"}, 403, {"Origin": "https://example.org"})
        self.request("/api/state", status=403, headers={"Host": "example.org"})

    def test_launch_and_reuse_background_web_console(self):
        from src.ui.launcher import open_console
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        real_popen = subprocess.Popen
        children = []

        def launch(*args, **kwargs):
            child = real_popen(*args, **kwargs)
            children.append(child)
            return child

        try:
            with patch("src.ui.launcher.webbrowser.open", return_value=True) as browser, \
                    patch("src.ui.launcher.subprocess.Popen", side_effect=launch) as spawn:
                open_console(port)
                open_console(port)
                spawn.assert_called_once()
                self.assertEqual(spawn.call_args.args[0][:3], [sys.executable, "scripts/app.py", "--no-browser"])
                self.assertEqual(browser.call_count, 2)
                browser.assert_called_with(f"http://127.0.0.1:{port}/")
            conn = HTTPConnection("127.0.0.1", port, timeout=3)
            try:
                conn.request("POST", "/api/shutdown", "{}", {"Content-Type": "application/json"})
                self.assertEqual(conn.getresponse().status, 200)
            finally:
                conn.close()
            self.assertEqual(children[0].wait(timeout=5), 0)
        finally:
            for child in children:
                if child.poll() is None:
                    child.terminate()
                    child.wait(timeout=5)

    def test_external_recording_refresh_and_busy_shutdown(self):
        before = self.request("/api/state")["library_stamp"]
        self.fixture()
        self.assertNotEqual(before, self.request("/api/state")["library_stamp"])
        with self.app.inference:
            self.request("/api/shutdown", {}, 409)
        self.request("/api/shutdown", {}, 403, {"Origin": "https://example.org"})
        self.assertFalse(self.app.jobs.closed)

    def test_library_and_scoped_delete(self):
        folder = self.fixture()
        other = self.fixture("dagger")
        self.checkpoint()
        (other.parent / ".session_recording.partial").mkdir()
        library = self.request("/api/sessions")
        self.assertEqual(library["checkpoints"], ["test.pt"])
        self.assertEqual({row["id"] for row in library["sessions"]},
                         {"raw/session_test", "dagger/session_test"})
        for row in library["sessions"]:
            self.assertEqual((row["frames"], row["seconds"], row["size_mb"], row["notes"]),
                             (2, 1, 1, "地图"))
        self.request("/api/delete", {"session": "raw/../dagger/session_test"}, 400)
        self.request("/api/delete", {"session": "raw/session_test"})
        self.assertFalse(folder.exists())
        self.assertTrue(other.exists())
        (other / "unrelated.txt").touch()
        self.request("/api/delete", {"session": "dagger/session_test"}, 400)

    def test_diagnostic_contract_cache_and_missing_module(self):
        session = self.fixture()
        model = self.checkpoint()
        body = {"session": "raw/session_test", "checkpoint": model.name, "frame_idx": 1}
        with patch.dict(sys.modules, {"src.model.diagnostics": None}):
            error = self.request("/api/inspect", body, 400)
            self.assertIn("诊断模块", error["error"])
        fake = Mock()
        engine = fake.SessionDiagnostics.return_value
        engine.inspect_frame.return_value = {"frame_idx": 1, "total_frames": 2}
        with patch.dict(sys.modules, {"src.model.diagnostics": fake}):
            for _ in range(2):
                self.assertEqual(self.request("/api/inspect", body)["frame_idx"], 1)
            fake.SessionDiagnostics.assert_called_once_with(
                checkpoint_path=str(model), config_path=str(ROOT / "configs/default.yaml"), device="auto")
            engine.inspect_frame.assert_called_with(session_dir=str(session), frame_idx=1)
            self.request("/api/inspect", {**body, "frame_idx": 2}, 400)
            self.request("/api/inspect", {**body, "checkpoint": "../test.pt"}, 400)

    def test_commands_and_partial_metrics(self):
        roots = [str(self.fixture(s).parent) for s in ("raw", "dagger")]
        model = self.checkpoint()
        body = dict(kind="train", epochs=3, batch_size=2, sources=["raw", "dagger"], output="new.pt")
        self.request("/api/start", {**body, "output": "../bad.pt"}, 400)
        self.request("/api/start", {**body, "output": "test.pt"}, 409)
        self.request("/api/start", {**body, "sources": []}, 400)
        with patch.object(self.app.jobs, "start") as start:
            self.request("/api/start", body)
            kind, args, work, metrics = start.call_args.args
            self.addCleanup(work.cleanup)
            self.assertEqual(kind, "train")
            self.assertEqual(args[2:4], roots)
            self.assertIn("--metrics-file", args)
            self.app.jobs.metrics_file = metrics
            metrics.write_bytes(b'{"event":"step","loss":2.1}\n{"event":')
            self.assertEqual(self.request("/api/state")["steps"][0]["loss"], 2.1)
            with metrics.open("ab") as stream:
                stream.write(b'"epoch_end","key_acc":0.6}\n')
            state = self.request("/api/state")
            self.assertEqual(len(state["steps"]), 1)
            self.assertEqual(state["epochs"][0]["key_acc"], 0.6)
            self.request("/api/start", dict(kind="play", checkpoint=model.name, dagger=True))
            self.assertEqual(start.call_args.args[1], ["scripts/play.py", "--checkpoint", str(model), "--record-dagger"])

    def test_mutual_exclusion_stop_and_server_close(self):
        scripts = self.root / "scripts"
        scripts.mkdir()
        (scripts / "train_bc.py").write_text(
            "import time\ntry:\n print('ready')\n while True: time.sleep(.02)\n"
            "finally:\n print('finalized')\n", encoding="utf-8")
        for closing in (False, True):
            self.app.jobs.start("train", ["scripts/train_bc.py"])
            self.wait_for(lambda state: "ready" in state["logs"])
            self.request("/api/start", {"kind": "record"}, 409)
            self.request("/api/stop", {"kind": "play"}, 409)
            if closing:
                self.server.shutdown()
                self.server.server_close()
            else:
                self.request("/api/stop", {"kind": "train"})
                self.wait_for(lambda state: state["status"] == "stopped")
            self.assertIn("finalized", self.app.jobs.state()["logs"])
            self.assertIsNone(self.app.jobs.process)

    @unittest.skipUnless(sys.platform == "win32", "Windows input adapter")
    def test_record_stop_finalizes_video_without_keyboard_hook(self):
        scripts = self.root / "scripts"
        scripts.mkdir()
        # Exercise the real callback adapter and MP4 writer. Never register a global listener.
        (scripts / "record.py").write_text("""
from threading import Event
import numpy as np
from src.capture.session import record_session
from src.common.schema import load_config
from src.control.wininput import WinInput, virtual_key
WinInput.__base__.__enter__ = lambda self: self
WinInput.__base__.__exit__ = lambda *args: None
cfg = load_config()
cfg["capture"]["video_codec_preference"] = ["mp4v"]
stop = Event()
with WinInput({virtual_key("f12"): stop.set}), record_session(cfg, "Synthetic") as session:
    for _ in range(5):
        session.write(np.zeros((180, 320, 3), np.uint8), [0]*6, [0]*3, 0, 0)
    print("ready")
    assert stop.wait(6)
""", encoding="utf-8")
        self.request("/api/start", {"kind": "record", "notes": "测试"})
        self.wait_for(lambda state: "ready" in state["logs"])
        self.request("/api/stop", {"kind": "record"})
        self.wait_for(lambda state: state["status"] == "stopped")
        rows = self.request("/api/sessions")["sessions"]
        self.assertEqual(rows[0]["frames"], 5)

    @unittest.skipUnless(sys.platform == "win32", "Windows input adapter")
    def test_play_stop_releases_simulated_inputs(self):
        scripts = self.root / "scripts"
        scripts.mkdir()
        model = self.checkpoint()
        # Real controller state machine with the OS input and output boundary stubbed.
        (scripts / "play.py").write_text("""
import time
from src.control import controller as c
c.WinInput.__base__.__enter__ = lambda self: self
c.WinInput.__base__.__exit__ = lambda *args: None
c.WinInput.__base__.check = lambda self: None
c.pressed = lambda vk: False
c._send = lambda code, down=False, **kw: print(code, down)
with c.InputController(takeover_key="f9") as controller:
    assert controller.human_override
    controller._toggle()
    controller.apply(["w"], ["left"])
    print("ready")
    try:
        for _ in range(300):
            controller.check()
            time.sleep(.01)
        raise RuntimeError("stop callback missed")
    except c.ControllerStopped:
        print("disarmed")
""", encoding="utf-8")
        self.request("/api/start", {"kind": "play", "checkpoint": model.name})
        self.wait_for(lambda state: "ready" in state["logs"])
        self.request("/api/stop", {"kind": "play"})
        state = self.wait_for(lambda s: s["status"] == "stopped")
        for line in ("87 False", "left False", "disarmed"):
            self.assertIn(line, state["logs"])

    @unittest.skipUnless(os.getenv("UI_MODEL_SMOKE") == "1", "optional offline training and Grad-CAM")
    def test_train_then_inspect(self):
        from src.data import generate_synthetic_session
        generate_synthetic_session(self.root / "data/raw", num_frames=14)
        self.request("/api/start", dict(kind="train", epochs=1, batch_size=2,
                                        sources=["raw"], output="ui_smoke.pt"))
        state = self.wait_for(lambda s: s["status"] in {"done", "failed"}, timeout=150)
        self.assertEqual(state["status"], "done", state["logs"])
        self.assertTrue(state["steps"])
        self.assertEqual(state["epochs"][-1]["epoch"], 1)
        result = self.request("/api/inspect", dict(session="raw/session_synth",
                                                  checkpoint="ui_smoke.pt", frame_idx=8))
        self.assertEqual(result["total_frames"], 14)
        for field in ("overlay_jpeg_b64", "raw_jpeg_b64"):
            self.assertTrue(base64.b64decode(result[field]).startswith(b"\xff\xd8"))
        self.assertIn("key_probs", result["pred"])
        self.assertIn("concentration", result["attention_summary"])


if __name__ == "__main__":
    unittest.main()
