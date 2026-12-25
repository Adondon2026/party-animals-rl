"""Visible client-area capture into one reusable, low-resolution Windows DIB."""

import ctypes as ct
from contextlib import ExitStack
from ctypes import wintypes as wt

import cv2
import numpy as np


_user = ct.WinDLL("user32", use_last_error=True)
_gdi = ct.WinDLL("gdi32", use_last_error=True)
_user.GetForegroundWindow.restype = _user.GetDC.restype = wt.HANDLE
_user.SetThreadDpiAwarenessContext.restype = wt.HANDLE
_gdi.CreateCompatibleDC.restype = _gdi.CreateDIBSection.restype = wt.HANDLE
_gdi.SelectObject.restype = wt.HANDLE


def foreground():
    return _user.GetForegroundWindow()


def target(keywords, fallback=None, *, exact=False, allow_visible=False):
    """Play uses the foreground only. Recording can locate an unfocused client."""
    names = {key.strip().casefold() for key in keywords}
    title = ct.create_unicode_buffer(512)
    match = None

    def consider(hwnd, _):
        nonlocal match
        if allow_visible and not _user.IsWindowVisible(wt.HWND(hwnd)):
            return True
        if not _user.GetWindowTextW(wt.HWND(hwnd), title, len(title)):
            return True
        name = title.value.strip().casefold()
        full = name in names
        if not full and (exact or not any(key in name for key in names)):
            return True
        if allow_visible and not bounds(hwnd, require_foreground=False):
            return True
        # Prefer the game itself over e.g. a folder with the game name in its title.
        if full or match is None:
            match = hwnd, title.value
        return not full

    hwnd = foreground()
    keep_looking = not hwnd or consider(hwnd, 0)
    if allow_visible and keep_looking:
        callback = ct.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)(consider)
        _user.EnumWindows(callback, 0)
    if match:
        return match
    if fallback:
        return None, "Desktop" if fallback == "desktop" else f"Region {fallback}"
    return None, ""


def closed_or_minimized(hwnd):
    return not _user.IsWindow(wt.HWND(hwnd)) or bool(_user.IsIconic(wt.HWND(hwnd)))


def bounds(hwnd, fallback=None, *, require_foreground=True):
    if hwnd:
        if (require_foreground and hwnd != foreground()) or _user.IsIconic(wt.HWND(hwnd)):
            return None
        point, rect = wt.POINT(), wt.RECT()
        if not (_user.ClientToScreen(wt.HWND(hwnd), ct.byref(point))
                and _user.GetClientRect(wt.HWND(hwnd), ct.byref(rect))):
            return None
        if rect.right > 0 and rect.bottom > 0:
            return point.x, point.y, rect.right, rect.bottom
    elif fallback == "desktop":
        return 0, 0, _user.GetSystemMetrics(0), _user.GetSystemMetrics(1)
    else:
        return fallback


def _handle(value):
    if not value or value == ct.c_void_p(-1).value:
        raise ct.WinError(ct.get_last_error())
    return wt.HANDLE(value)


class Screen:
    """StretchBlt to 2x output, then average 2x2 samples to mitigate aliasing."""

    def __init__(self, resolution):
        self.size = tuple(resolution)
        self.width, self.height = (2 * n for n in self.size)

    def __enter__(self):
        with ExitStack() as cleanup:
            previous = _user.SetThreadDpiAwarenessContext(ct.c_void_p(-4))
            if previous:
                cleanup.callback(_user.SetThreadDpiAwarenessContext, ct.c_void_p(previous))
            self.dc = _handle(_user.GetDC(None))
            cleanup.callback(_user.ReleaseDC, None, self.dc)
            self.mem = _handle(_gdi.CreateCompatibleDC(self.dc))
            cleanup.callback(_gdi.DeleteDC, self.mem)
            w, h = self.width, self.height
            # BITMAPINFOHEADER, top-down BGRA, one plane and 32 bits per pixel.
            info = (wt.DWORD * 11)(40, w, -h, (32 << 16) | 1)
            pixels = ct.c_void_p()
            dib = _handle(_gdi.CreateDIBSection(self.mem, info, 0, ct.byref(pixels), None, 0))
            cleanup.callback(_gdi.DeleteObject, dib)
            old = _handle(_gdi.SelectObject(self.mem, dib))
            cleanup.callback(_gdi.SelectObject, self.mem, old)
            _gdi.SetStretchBltMode(self.mem, 3)  # COLORONCOLOR
            data = (ct.c_ubyte * (w * h * 4)).from_address(pixels.value)
            self._bgra = np.ctypeslib.as_array(data).reshape(h, w, 4)
            self._cleanup = cleanup.pop_all()
        return self

    def grab(self, area):
        if not _gdi.StretchBlt(self.mem, 0, 0, self.width, self.height,
                               self.dc, *area, 0x40CC0020) or not _gdi.GdiFlush():
            raise ct.WinError(ct.get_last_error())
        return cv2.cvtColor(cv2.resize(self._bgra, self.size), cv2.COLOR_BGRA2BGR)

    def __exit__(self, *args):
        self._cleanup.close()
