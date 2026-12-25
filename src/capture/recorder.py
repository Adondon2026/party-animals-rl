"""Foreground client-area capture and deterministic synthetic smoke recording."""

from functools import partial
from queue import Empty, SimpleQueue
from threading import Lock
from time import perf_counter, sleep

import cv2
import numpy as np

from src.common.schema import ACTION_KEYS, key_bindings
from src.control.wininput import WinInput, virtual_key
from .screen import Screen, bounds, closed_or_minimized, foreground, target
from .session import record_session


def input_codes(config):
    bindings = key_bindings(config)
    codes = [virtual_key(bindings[name]) for name in ACTION_KEYS]
    buttons = [virtual_key("mouse" + name) for name in config["action_space"]["mouse_buttons"]]
    return codes, buttons


def _wait_tick(deadline, fps):
    # Keep a fixed timebase without a busy wait or bursts after stalls.
    deadline += 1 / fps
    delay = deadline - perf_counter()
    if delay > 0:
        sleep(delay)
    elif delay < -1 / fps:
        deadline = perf_counter()
    return deadline


def dry_run(config, notes=""):
    w, h = config["capture"]["resolution"]
    frame = np.zeros((h, w, 3), np.uint8)
    with record_session(config, "Synthetic", notes) as session:
        deadline = session.start
        fps = session.meta.fps
        for i in range(3 * fps):
            frame.fill(24)
            cv2.circle(frame, (i * w // (3 * fps), h // 2), max(2, h // 8), (240, 180, 60), -1)
            keys = [int(index == i // fps) for index in range(len(ACTION_KEYS))]
            session.write(frame, keys, [0, 0, 0], 1, 0)
            deadline = _wait_tick(deadline, fps)
    return session.meta.session_id


def _capture_session(session, screen, hwnd, fallback, listener, events, codes, buttons):
    paused = True
    deadline = session.start
    while True:
        listener.check()
        while not events.empty():
            event = events.get_nowait()
            if event in ("emergency_stop", "toggle_record"):
                return event
            session.mark(event)
            print(f"对局 {session.episode}  高光 {session.highlight}")
        area = bounds(hwnd, fallback, require_foreground=False)
        if not area and (not hwnd or closed_or_minimized(hwnd)):
            print("窗口已关闭或最小化，停止录制。")
            return
        if not area or (hwnd and foreground() != hwnd):
            paused = True
        else:
            if paused:
                listener.snapshot()  # Discard taps and motion from outside the game.
            frame = screen.grab(area)
            # Focus can change during StretchBlt. Never publish that frame.
            paused = bool(hwnd and foreground() != hwnd)
            if not paused:
                session.write(frame, *listener.snapshot(codes, buttons))
        deadline = _wait_tick(deadline, session.meta.fps)


def record(config, notes="", fallback=None, *, autostart=False):
    cap = config["capture"]
    hotkeys = cap["hotkeys"]
    events = SimpleQueue()
    callbacks = {virtual_key(key): partial(events.put, name) for name, key in hotkeys.items()}
    if len(callbacks) != len(hotkeys):
        raise ValueError("Recording hotkeys must be distinct")
    # Physical hotkeys and the overlay can fire on separate threads. Debounce
    # on arrival, even when the main thread is still starting the encoder.
    toggle_lock = Lock()
    last_toggle = float("-inf")

    def toggle():
        nonlocal last_toggle
        with toggle_lock:
            now = perf_counter()
            if now - last_toggle >= 0.3:
                last_toggle = now
                events.put("toggle_record")

    callbacks[virtual_key(hotkeys["toggle_record"])] = toggle
    if autostart:
        toggle()
    waiting = False
    codes, buttons = input_codes(config)
    print(f"{hotkeys['toggle_record']} 开始/停止  {hotkeys['new_episode']} 新一局  "
          f"{hotkeys['mark_highlight']} 高光开/关  {hotkeys['emergency_stop']} 退出")
    with Screen(cap["resolution"]) as screen, WinInput(
            callbacks, mouse=True, tracked=codes + buttons) as listener:
        while True:
            listener.check()
            try:
                event = events.get(timeout=0.25)
            except Empty:
                if not waiting:
                    continue
                event = "toggle_record"
            if event == "emergency_stop":
                return
            if event != "toggle_record":
                continue
            hwnd, title = target(cap["window_title_keywords"], fallback, allow_visible=True)
            if not title:
                if autostart:
                    if not waiting:
                        print("等待《猛兽派对》窗口…", flush=True)
                    waiting = True
                else:
                    print("未找到匹配的可见窗口。请打开游戏后再开始录制。")
                continue
            if autostart:
                with toggle_lock:
                    last_toggle = perf_counter()
                autostart = waiting = False
            with record_session(config, title, notes) as session:
                print(f"正在录制 {title}")
                try:
                    event = _capture_session(session, screen, hwnd, fallback, listener,
                                             events, codes, buttons)
                    if event == "emergency_stop":
                        return
                except KeyboardInterrupt:
                    return
            if not session.count:
                print("未找到匹配的前台画面，本段为空，未保存。")
