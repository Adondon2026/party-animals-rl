"""Windows Raw Input for global hotkeys and relative mouse movement."""

import ctypes as ct
from ctypes import wintypes as wt
from threading import Event, Lock, Thread


def virtual_key(name: str) -> int:
    key = name.upper().replace(" ", "").replace("_", "")
    if len(key) == 1 and key.isascii() and key.isalnum():
        return ord(key)
    if key.startswith("F") and key[1:].isdigit() and 1 <= int(key[1:]) <= 24:
        return 111 + int(key[1:])
    codes = {
        "SHIFT": 160, "LEFTSHIFT": 160, "LSHIFT": 160, "RIGHTSHIFT": 161, "RSHIFT": 161,
        "CTRL": 17, "CONTROL": 17, "LCTRL": 162, "RCTRL": 163, "ALT": 18,
        "SPACE": 32, "ESC": 27, "ESCAPE": 27, "ENTER": 13, "TAB": 9,
        "LEFT": 37, "UP": 38, "RIGHT": 39, "DOWN": 40,
        "MOUSELEFT": 1, "MOUSERIGHT": 2, "MOUSEMIDDLE": 4,
    }
    if key not in codes:
        raise ValueError(f"Unsupported key binding: {name}")
    return codes[key]


def pressed(vk: int) -> bool:
    return bool(_user32.GetAsyncKeyState(vk) & 0x8000)


class _Device(ct.Structure):
    _fields_ = [("page", wt.USHORT), ("usage", wt.USHORT),
                ("flags", wt.DWORD), ("target", wt.HWND)]


class _Header(ct.Structure):
    _fields_ = [("kind", wt.DWORD), ("size", wt.DWORD),
                ("device", wt.HANDLE), ("param", wt.WPARAM)]


class _Mouse(ct.Structure):
    _fields_ = [("flags", wt.USHORT), ("buttons", wt.DWORD), ("raw", wt.DWORD),
                ("dx", wt.LONG), ("dy", wt.LONG), ("extra", wt.DWORD)]


class _Keyboard(ct.Structure):
    _fields_ = [("scan", wt.USHORT), ("flags", wt.USHORT),
                ("reserved", wt.USHORT), ("vk", wt.USHORT),
                ("message", wt.UINT), ("extra", wt.DWORD)]


class _Payload(ct.Union):
    _fields_ = [("mouse", _Mouse), ("keyboard", _Keyboard)]


class _RawInput(ct.Structure):
    _fields_ = [("header", _Header), ("data", _Payload)]


_user32 = ct.WinDLL("user32", use_last_error=True)
_user32.CreateWindowExW.restype = wt.HWND
_registered = Lock()  # Windows permits one Raw Input target per device class per process.


class WinInput:
    """Dispatch a hotkey once per press, including taps between video frames."""

    def __init__(self, hotkeys, *, mouse=False, tracked=(), on_exit=None):
        self.hotkeys = hotkeys
        self.mouse = mouse
        self.on_exit = on_exit
        self._down = set()
        self._tracked = frozenset(tracked)
        self._taps = set()
        self._lock = Lock()
        self._dx = self._dy = 0
        self._ready = Event()
        self._thread = Thread(target=self._listen, daemon=True)
        self.error = None

    def snapshot(self, codes=(), buttons=()):
        """Latch sub-frame taps while sampling held states and summed raw motion."""
        with self._lock:
            taps = self._taps
            self._taps = set()
            dx, dy = self._dx, self._dy
            self._dx = self._dy = 0
        keys = [int(vk in taps or pressed(vk)) for vk in codes]
        mouse = [int(vk in taps or pressed(vk)) for vk in buttons]
        return keys, mouse, dx, dy

    def _dispatch(self, packet):
        if packet.header.kind == 0:  # RIM_TYPEMOUSE
            movement = packet.data.mouse
            with self._lock:
                if movement.buttons & 0x15:
                    for vk, mask in ((1, 1), (2, 4), (4, 16)):
                        if movement.buttons & mask and vk in self._tracked:
                            self._taps.add(vk)
                if not movement.flags & 1:  # Ignore absolute coordinates.
                    self._dx += movement.dx
                    self._dy += movement.dy
        elif packet.header.kind == 1:
            key = packet.data.keyboard
            vk = key.vk
            if vk == 16:  # Raw Shift uses one VK and two scan codes.
                vk = 161 if key.scan == 0x36 else 160
            if key.flags & 1:  # RI_KEY_BREAK
                self._down.discard(vk)
            elif vk not in self._down and (vk in self._tracked or vk in self.hotkeys):
                self._down.add(vk)
                if vk in self._tracked:
                    with self._lock:
                        self._taps.add(vk)
                if vk in self.hotkeys:
                    self.hotkeys[vk]()

    def _listen(self):
        try:
            if not _registered.acquire(blocking=False):
                raise RuntimeError("A Raw Input listener is already active")
            try:
                self._pump()
            finally:
                _registered.release()
        except BaseException as exc:
            self.error = exc
        finally:
            self._ready.set()
            if self.on_exit:
                self.on_exit()

    def _pump(self):
        # A message-only STATIC window needs no Python WNDPROC or external bindings.
        self.hwnd = wt.HWND(_user32.CreateWindowExW(
            0, "STATIC", "", 0, 0, 0, 0, 0, wt.HWND(-3), None, None, None))
        if not self.hwnd:
            raise ct.WinError(ct.get_last_error())
        try:
            usages = [6, 2] if self.mouse else [6]  # keyboard, mouse
            devices = (_Device * len(usages))(*(_Device(1, u, 0x100, self.hwnd) for u in usages))
            if not _user32.RegisterRawInputDevices(devices, len(usages), ct.sizeof(_Device)):
                raise ct.WinError(ct.get_last_error())
            self._ready.set()
            try:
                msg, packet = wt.MSG(), _RawInput()
                while True:
                    result = _user32.GetMessageW(ct.byref(msg), None, 0, 0)
                    if result == -1:
                        raise ct.WinError(ct.get_last_error())
                    if not result or msg.message == 0x10:  # WM_CLOSE
                        break
                    if msg.message == 0xFF:  # WM_INPUT
                        size = wt.UINT(ct.sizeof(packet))
                        if _user32.GetRawInputData(wt.HANDLE(msg.lParam), 0x10000003,
                                                  ct.byref(packet), ct.byref(size),
                                                  ct.sizeof(_Header)) == -1:
                            raise ct.WinError(ct.get_last_error())
                        self._dispatch(packet)
                    _user32.DispatchMessageW(ct.byref(msg))
            finally:
                for device in devices:
                    device.flags, device.target = 1, None  # RIDEV_REMOVE
                _user32.RegisterRawInputDevices(devices, len(usages), ct.sizeof(_Device))
        finally:
            _user32.DestroyWindow(self.hwnd)

    def __enter__(self):
        self._thread.start()
        self._ready.wait()
        self.check()
        return self

    def check(self):
        if self.error:
            raise RuntimeError("Raw Input listener failed") from self.error
        if not self._thread.is_alive():
            raise RuntimeError("Raw Input listener stopped")

    def __exit__(self, *args):
        if self._thread.is_alive() and not self.error:
            _user32.PostMessageW(self.hwnd, 0x10, 0, 0)
        self._thread.join()
