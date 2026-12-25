"""Standard Windows SendInput output with a latching emergency stop."""

import ctypes as ct
from ctypes import wintypes as wt
from threading import RLock

from .wininput import WinInput, pressed, virtual_key


class _Keyboard(ct.Structure):
    _fields_ = [("vk", wt.WORD), ("scan", wt.WORD), ("flags", wt.DWORD),
                ("time", wt.DWORD), ("extra", ct.c_size_t)]


class _Mouse(ct.Structure):
    _fields_ = [("x", wt.LONG), ("y", wt.LONG), ("data", wt.DWORD),
                ("flags", wt.DWORD), ("time", wt.DWORD), ("extra", ct.c_size_t)]


class _Payload(ct.Union):
    _fields_ = [("keyboard", _Keyboard), ("mouse", _Mouse)]


class _Input(ct.Structure):
    _fields_ = [("kind", wt.DWORD), ("data", _Payload)]


_send_input = ct.WinDLL("user32", use_last_error=True).SendInput
_buttons = {"left": 0x02, "right": 0x08, "middle": 0x20}
_mouse_keys = {virtual_key("mouse" + name): name for name in _buttons}
_f12 = virtual_key("f12")


def _send(code, down=False, dx=0, dy=0):
    event = _Input()
    if code is None:
        event.data.mouse = _Mouse(dx, dy, 0, 1)  # MOUSEEVENTF_MOVE
    elif code in _buttons:
        event.data.mouse.flags = _buttons[code] if down else _buttons[code] << 1
    else:
        event.kind = 1  # INPUT_KEYBOARD
        event.data.keyboard = _Keyboard(code, 0, 0 if down else 2)
    if _send_input(1, ct.byref(event), ct.sizeof(event)) != 1:
        raise OSError(f"SendInput failed for {code}, Windows error {ct.get_last_error()}")


class ControllerStopped(RuntimeError):
    """Output is disarmed. Never resume this controller."""


class InputController:
    """One-shot context. A stop requires an explicit new controller to rearm."""

    def __init__(self, *, takeover_key=None, tracked=(), stop_key="f12"):
        self._lock = RLock()
        self._held = set()
        self._armed = False
        self._remainder = (0.0, 0.0)
        self.human_override = takeover_key is not None
        self._stops = {_f12, virtual_key(stop_key)}
        callbacks = dict.fromkeys(self._stops, self.emergency_stop)
        if takeover_key is not None:
            vk = virtual_key(takeover_key)
            if vk in callbacks or vk in tracked:
                raise ValueError("Takeover key conflicts with an action or stop key")
            callbacks[vk] = self._toggle
        self._guard = WinInput(callbacks, tracked=tracked, mouse=bool(tracked),
                               on_exit=self.emergency_stop)

    def __enter__(self):
        with self._lock:
            self._guard.__enter__()
            self._armed = True
        try:
            if any(map(pressed, self._stops)):
                raise ControllerStopped("Emergency key held")
            return self
        except BaseException:
            self.__exit__()
            raise

    def _toggle(self):
        with self._lock:
            if self._armed:
                self._release()
                self._guard.snapshot()
                self.human_override = not self.human_override

    def check(self):
        self._guard.check()
        if not self._armed:
            raise ControllerStopped("Controller disarmed")

    def snapshot(self, codes, buttons):
        return self._guard.snapshot(codes, buttons)

    def apply(self, keys=(), mouse_buttons=(), dx=0, dy=0, *, mouse_dx=None, mouse_dy=None):
        """Set desired physical keys (e.g. ['w', 'shift']) and buttons, move relatively."""
        with self._lock:
            if not self._armed:
                raise ControllerStopped("Controller disarmed")
            try:
                self._guard.check()
                if self.human_override:
                    return False
                desired = {_mouse_keys.get(vk, vk) for vk in map(virtual_key, keys)}
                if self._guard.hotkeys.keys() & desired:
                    raise ValueError("Control hotkeys are reserved")
                buttons = set(mouse_buttons)
                if not buttons.issubset(_buttons):
                    raise ValueError("Unknown mouse button")
                desired.update(buttons)
                for code in self._held - desired:
                    _send(code, False)
                    self._held.remove(code)
                for code in desired - self._held:
                    self._held.add(code)
                    _send(code, True)
                x = (dx if mouse_dx is None else mouse_dx) + self._remainder[0]
                y = (dy if mouse_dy is None else mouse_dy) + self._remainder[1]
                ix, iy = round(x), round(y)
                self._remainder = x - ix, y - iy
                if ix or iy:
                    _send(None, dx=ix, dy=iy)
                return True
            except BaseException:
                self.emergency_stop()
                raise

    def emergency_stop(self):
        with self._lock:
            self._armed = False
            self._release()

    def _release(self):
        self._remainder = (0.0, 0.0)
        failures = []
        for code in self._held.copy():
            try:
                _send(code, False)
                self._held.remove(code)
            except OSError as exc:
                failures.append(exc)
        if failures:
            raise ExceptionGroup("Some inputs could not be released", failures)

    def __exit__(self, *args):
        try:
            self.emergency_stop()
        finally:
            self._guard.__exit__(*args)
