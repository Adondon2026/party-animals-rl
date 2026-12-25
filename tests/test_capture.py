"""Offline contract checks. No game, user keystrokes or live output required."""

import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, call, patch

import cv2
import numpy as np

from scripts import play, record as record_cli
from src.capture import recorder, screen, session
from src.common.schema import ACTION_KEYS, SessionMeta, iter_actions, key_bindings, load_config
from src.control import InputController, controller, wininput


class CaptureTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = load_config()
        self.cap = self.config["capture"]
        self.cap["output_dir"] = self.root

    def check_session(self, path, count):
        self.assertEqual({p.name for p in path.iterdir()}, {"actions.jsonl", "video.mp4", "meta.json"})
        metadata = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(set(metadata), {"schema_version", "session_id", "created_at", "fps",
                                         "resolution", "window_title", "key_bindings", "notes"})
        meta = SessionMeta.from_dict(metadata)
        self.assertEqual(meta.schema_version, "1.0")
        self.assertEqual(meta.session_id, path.name)
        self.assertIsNotNone(datetime.fromisoformat(meta.created_at).tzinfo)
        self.assertEqual(meta.key_bindings, key_bindings(self.config))
        self.assertEqual(meta.fps, self.cap["fps"])
        self.assertEqual(meta.resolution, self.cap["resolution"])
        actions = list(iter_actions(path / "actions.jsonl"))
        self.assertEqual(len(actions), count)
        video = cv2.VideoCapture(str(path / "video.mp4"))
        try:
            self.assertAlmostEqual(video.get(cv2.CAP_PROP_FPS), meta.fps)
            for i, action in enumerate(actions):
                ok, frame = video.read()
                self.assertTrue(ok)
                self.assertEqual(list(frame.shape[:2][::-1]), meta.resolution)
                self.assertEqual(action.frame_idx, i)
                self.assertTrue(action.human_override)
                self.assertEqual(len(action.keys), len(ACTION_KEYS))
                self.assertEqual(len(action.mouse_buttons), 3)
                self.assertIsInstance(action.ts_ms, float)
            self.assertFalse(video.read()[0])
        finally:
            video.release()
        return meta, actions

    def test_dry_run(self):
        self.config["action_space"]["keys"][0]["key"] = "u"
        name = recorder.dry_run(self.config, notes="自测")
        meta, actions = self.check_session(self.root / name, 3 * self.cap["fps"])
        self.assertEqual((meta.window_title, meta.notes), ("Synthetic", "自测"))
        self.assertEqual(meta.key_bindings["move_w"], "u")
        self.assertEqual(meta.fps, 30)
        self.assertEqual(actions[0].keys, [1] + [0] * 5)
        self.assertGreater(actions[-1].ts_ms, 2800)

    def test_opencv_fallback_and_marks(self):
        with patch.object(session, "_ffmpeg", return_value=None), \
                session.record_session(self.config, "离线") as recording:
            frame = np.zeros((180, 320, 3), np.uint8)
            for event in (None, "mark_highlight", None, "new_episode", "mark_highlight", "mark_highlight"):
                recording.mark(event)
                recording.write(frame, [0]*6, [1, 0, 1], 22, -4)
        _, actions = self.check_session(self.root / recording.meta.session_id, 6)
        self.assertEqual([a.quality_tag for a in actions], [0, 1, 1, 0, 1, 0])
        self.assertEqual([a.episode_id for a in actions], [0, 0, 0, 1, 1, 1])
        self.assertEqual(actions[1].mouse_buttons, [1, 0, 1])
        self.assertEqual((actions[1].mouse_dx, actions[1].mouse_dy), (22.0, -4.0))

    def test_partial_session_is_not_published(self):
        self.cap["video_codec_preference"] = ["mp4v"]
        with self.assertRaises(ValueError), session.record_session(self.config, "Offline") as recording:
            recording.write(np.zeros((180, 320, 3), np.uint8), [0], [0]*3, 0, 0)
        self.assertFalse(list(self.root.glob("session_*")))

    def test_mouse_accumulation_and_hotkey_repeat(self):
        marks = []
        listener = wininput.WinInput({wininput.virtual_key("f8"): lambda: marks.append(1)}, mouse=True)
        packet = wininput._RawInput()
        packet.data.mouse.dx, packet.data.mouse.dy = 8, -6
        listener._dispatch(packet)
        listener._dispatch(packet)
        self.assertEqual(listener.snapshot()[2:], (16, -12))
        self.assertEqual(listener.snapshot()[2:], (0, 0))
        packet = wininput._RawInput()
        packet.header.kind = 1
        packet.data.keyboard.vk = wininput.virtual_key("f8")
        for flags in (0, 0, 1, 0):
            packet.data.keyboard.flags = flags
            listener._dispatch(packet)
        self.assertEqual(len(marks), 2)

    def test_short_taps_and_left_shift(self):
        codes, buttons = recorder.input_codes(self.config)
        listener = wininput.WinInput({}, mouse=True, tracked=codes + buttons)
        key = wininput._RawInput()
        key.header.kind = 1
        key.data.keyboard.vk, key.data.keyboard.scan = 16, 0x2A
        for flags in (0, 1):
            key.data.keyboard.flags = flags
            listener._dispatch(key)
        mouse = wininput._RawInput()
        for flags in (0x15, 0x2A):
            mouse.data.mouse.buttons = flags
            listener._dispatch(mouse)
        with patch.object(wininput, "pressed", return_value=False):
            self.assertEqual(listener.snapshot(codes, buttons), ([0, 0, 0, 0, 1, 0], [1]*3, 0, 0))
            self.assertEqual(listener.snapshot(codes, buttons), ([0]*6, [0]*3, 0, 0))

    def test_recording_hotkeys_and_region(self):
        self.cap["video_codec_preference"] = ["mp4v"]
        self.config["action_space"]["keys"][0]["key"] = "u"
        key = wininput.virtual_key
        with patch.object(recorder, "WinInput") as monitor, \
                patch.object(recorder, "Screen") as capture, \
                patch.object(recorder, "target", return_value=(None, "Region")):
            listener = monitor.return_value.__enter__.return_value
            listener.snapshot.side_effect = [
                ([1] + [0]*5, [0, 1, 0], i, -i-1) for i in range(4)]
            commands = iter([("f9",), ("f8",), ("f10",), ("f9", "f12")])

            def send_hotkey():
                callbacks = monitor.call_args.args[0]
                for name in next(commands):
                    callbacks[key(name)]()

            def grab(bounds):
                self.assertEqual(bounds, [2, 4, 640, 360])
                send_hotkey()
                return np.zeros((180, 320, 3), np.uint8)

            def start_listener():
                send_hotkey()
                return listener

            monitor.return_value.__enter__.side_effect = start_listener
            capture.return_value.__enter__.return_value.grab.side_effect = grab
            recorder.record(self.config, fallback=[2, 4, 640, 360])
        _, actions = self.check_session(next(self.root.glob("session_*")), 3)
        self.assertEqual([a.quality_tag for a in actions], [0, 1, 0])
        self.assertEqual([a.episode_id for a in actions], [0, 0, 1])
        self.assertEqual(actions[0].keys, [1] + [0] * 5)
        self.assertEqual(actions[0].mouse_buttons, [0, 1, 0])
        self.assertEqual((actions[0].mouse_dx, actions[0].mouse_dy), (1, -2))

    def test_cli_autostart_is_opt_in(self):
        for args, expected in (([], False), (["--autostart"], True)):
            with patch("sys.argv", ["record.py", *args]), patch.object(record_cli, "record") as start:
                record_cli.main()
                self.assertIs(start.call_args.kwargs["autostart"], expected)

    def test_autostart_waits_once_and_keeps_session_across_focus_changes(self):
        self.cap["video_codec_preference"] = ["mp4v"]
        game = (9, "猛兽派对")
        # Overlay on start, one good frame, focus lost during grab, overlay, resume.
        focus = [77, 9, 9, 9, 77, 77, 9, 9]
        with patch.object(recorder, "WinInput") as monitor, \
                patch.object(recorder, "Screen") as capture, \
                patch.object(recorder, "target", side_effect=[(None, ""), (None, ""), game]) as find, \
                patch.object(recorder, "bounds", return_value=(0, 0, 640, 360)) as area, \
                patch.object(recorder, "foreground", side_effect=focus), \
                patch.object(recorder, "_wait_tick", return_value=0), \
                patch.object(recorder, "perf_counter", side_effect=[0, 0.5, 0.55]), \
                patch("builtins.print") as log:
            listener = monitor.return_value.__enter__.return_value
            listener.check.side_effect = [None] * 12  # Bound any accidental wait loop.
            listener.snapshot.side_effect = [
                ([0]*6, [0]*3, dx, 0) for dx in (500, 1, 900, 2)]
            grab = capture.return_value.__enter__.return_value.grab

            def capture_frame(_):
                callbacks = monitor.call_args.args[0]
                if grab.call_count == 1:
                    callbacks[wininput.virtual_key("f9")]()  # Duplicate start, 50 ms later.
                elif grab.call_count == 3:
                    callbacks[wininput.virtual_key("f12")]()
                return np.zeros((180, 320, 3), np.uint8)

            grab.side_effect = capture_frame
            recorder.record(self.config, autostart=True)
            self.assertEqual(log.call_args_list.count(call("等待《猛兽派对》窗口…", flush=True)), 1)
            self.assertEqual(find.call_count, 3)
            find.assert_called_with(self.cap["window_title_keywords"], None, allow_visible=True)
            area.assert_called_with(9, None, require_foreground=False)
            self.assertEqual(grab.call_count, 3)
            self.assertEqual(listener.snapshot.call_args_list.count(call()), 2)
        path, = self.root.glob("session_*")
        meta, actions = self.check_session(path, 2)
        self.assertEqual(meta.window_title, game[1])
        self.assertEqual([a.mouse_dx for a in actions], [1, 2])

    def test_visible_lookup_does_not_relax_play_guard(self):
        def enumerate_windows(callback, param):
            for hwnd in (2, 3, 4, 5):
                if not callback(hwnd, param):
                    break

        def title(hwnd, buf, size):
            buf.value = "悬浮球" if hwnd.value == 1 else "猛兽派对"
            return len(buf.value)

        def client(hwnd, rect):
            rect._obj.right = 0 if hwnd.value == 4 else 640
            rect._obj.bottom = 360
            return True

        with patch.object(screen, "_user") as user:
            user.GetForegroundWindow.return_value = 1
            user.GetWindowTextW.side_effect = title
            user.EnumWindows.side_effect = enumerate_windows
            user.IsWindowVisible.side_effect = lambda hwnd: hwnd.value != 2
            user.IsIconic.side_effect = lambda hwnd: hwnd.value == 3
            user.GetClientRect.side_effect = client
            self.assertEqual(play.target(["猛兽派对"], exact=True), (None, ""))
            user.EnumWindows.assert_not_called()
            self.assertEqual(screen.target(["猛兽派对"], allow_visible=True), (5, "猛兽派对"))
            self.assertEqual(screen.bounds(5, require_foreground=False), (0, 0, 640, 360))
            self.assertIsNone(play.bounds(5))
            pool = Mock()
            self.assertEqual(list(play.captured_frames(pool, Mock(), 5, 30, dry_run=False)), [])
            pool.submit.assert_not_called()

    def test_paused_recording_accepts_stop_and_window_closure(self):
        for stop in ("toggle_record", "emergency_stop", None):
            events = recorder.SimpleQueue()
            capture, listener, log = Mock(), Mock(), Mock()

            def paused_tick(*args):
                if stop:
                    events.put(stop)

            with patch.object(recorder, "foreground", return_value=77), \
                    patch.object(recorder, "bounds", side_effect=[(0, 0, 100, 100), None]), \
                    patch.object(recorder, "closed_or_minimized", return_value=True), \
                    patch.object(recorder, "_wait_tick", side_effect=paused_tick):
                result = recorder._capture_session(log, capture, 9, None, listener, events, [], [])
            self.assertEqual(result, stop)
            capture.grab.assert_not_called()
            log.write.assert_not_called()

    def test_dagger_driver_and_focus_loss(self):
        self.cap["video_codec_preference"] = ["mp4v"]
        policy, control = Mock(), Mock()
        frames = [(0, np.zeros((180, 320, 3), np.uint8))]*3
        policy.predict.return_value = dict(keys=["space"], mouse_buttons=["middle"],
                                           mouse_dx=3, mouse_dy=-10)
        control.snapshot.return_value = ([1] + [0]*5, [1, 0, 0], 7, -8)
        control.human_override = True
        control.apply.return_value = True

        def switch(*args):
            control.human_override = False
            return control.snapshot.return_value

        control.snapshot.side_effect = switch
        with patch.object(play, "foreground", side_effect=[9, 99]), \
                session.record_session(self.config, "Offline", "DAgger") as log:
            play.play_loop(self.config, policy, frames, 9, control, session=log)
        actions = list(iter_actions(self.root / log.meta.session_id / "actions.jsonl"))
        self.assertEqual([a.human_override for a in actions], [True, False])
        self.assertEqual(actions[0].mouse_dx, 7.0)
        self.assertEqual(actions[1].mouse_buttons, [0, 0, 1])
        self.assertEqual(actions[1].keys, [0]*5 + [1])
        control.apply.assert_called_once_with(**policy.predict.return_value)

    def test_play_dry_run_never_controls(self):
        policy, capture, control = Mock(), Mock(), Mock()
        policy.predict.return_value = dict(keys=["w"], mouse_buttons=["left"],
                                           mouse_dx=3, mouse_dy=-3)
        with patch.object(play, "_wait_tick", return_value=0), patch("builtins.print"), \
                play.ThreadPoolExecutor(max_workers=1) as pool:
            frames = play.captured_frames(pool, capture, None, 30, dry_run=True)
            play.play_loop(self.config, policy, frames, None, control, dry_run=True)
        self.assertEqual(policy.predict.call_count, 90)
        self.assertEqual(capture.grab.call_count, 90)
        control.apply.assert_not_called()
        control.snapshot.assert_not_called()


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.sent = []
        send = patch.object(controller, "_send", side_effect=lambda code, down: self.sent.append((code, down)))
        self.send = send.start()
        self.addCleanup(send.stop)
        keys = patch.object(controller, "pressed", return_value=False)
        keys.start()
        self.addCleanup(keys.stop)

    def assert_released(self):
        downs = [code for code, down in self.sent if down]
        self.assertTrue(downs)
        self.assertCountEqual(downs, [code for code, down in self.sent if not down])

    def test_f12_latches_and_releases_everything(self):
        with InputController() as control:
            control.apply(["w", "shift", "Mouse Left"], ["left", "right", "middle"])
            packet = wininput._RawInput()
            packet.header.kind = 1
            packet.data.keyboard.vk = wininput.virtual_key("f12")
            control._guard._dispatch(packet)
            self.assertEqual(len(self.sent), 10)
            self.assert_released()
            with self.assertRaises(RuntimeError):
                control.apply(["w"])

    def test_application_exception(self):
        with self.assertRaisesRegex(RuntimeError, "inference"), InputController() as control:
            control.apply(["space"], ["right"])
            raise RuntimeError("inference failed")
        self.assert_released()

    def test_takeover_releases_once_and_latches(self):
        with InputController(takeover_key="f9") as control:
            self.assertFalse(control.apply(["w"]))
            self.assertEqual(self.sent, [])
            toggle = control._guard.hotkeys[wininput.virtual_key("f9")]
            toggle()
            for _ in range(3):
                control.apply(["w", "a", "s", "d", "shift", "space"], ["left", "right", "middle"])
            self.assertEqual(len(self.sent), 9)
            toggle()
            self.assert_released()
            self.assertFalse(control.apply(["w"]))
            control.emergency_stop()
            toggle()
            with self.assertRaises(controller.ControllerStopped):
                control.apply(["space"])

    def test_fractional_motion_accumulates(self):
        self.send.side_effect = None
        with InputController() as control:
            for _ in range(8):
                control.apply(mouse_dx=0.25, mouse_dy=-0.5)
        self.assertEqual(sum(call.kwargs["dx"] for call in self.send.call_args_list), 2)
        self.assertEqual(sum(call.kwargs["dy"] for call in self.send.call_args_list), -4)

    def test_output_exception_disarms(self):
        with InputController() as control:
            control.apply(["w"], ["left"])

            def fail_press(code, down):
                self.sent.append((code, down))
                if down:
                    raise OSError("SendInput failed")

            self.send.side_effect = fail_press
            with self.assertRaises(OSError):
                control.apply(["w", "s"], ["left"])
            self.assert_released()
            with self.assertRaises(RuntimeError):
                control.apply()


class SendInputTests(unittest.TestCase):
    def test_native_keyboard_button_and_motion_flags(self):
        with patch.object(controller, "_send_input", return_value=1) as native:
            controller._send(87, True)
            controller._send(87, False)
            controller._send("middle", True)
            controller._send("middle", False)
            controller._send(None, dx=-2, dy=3)
        events = [call.args[1]._obj for call in native.call_args_list]
        self.assertEqual([e.kind for e in events], [1, 1, 0, 0, 0])
        self.assertEqual([(e.data.keyboard.vk, e.data.keyboard.flags) for e in events[:2]],
                         [(87, 0), (87, 2)])
        self.assertEqual([e.data.mouse.flags for e in events[2:]], [32, 64, 1])
        self.assertEqual((events[-1].data.mouse.x, events[-1].data.mouse.y), (-2, 3))


if __name__ == "__main__":
    unittest.main()
