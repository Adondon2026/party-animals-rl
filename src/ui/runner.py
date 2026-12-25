"""Run a project script in isolation. Closing the parent pipe requests a clean exit."""

import _thread
import os
import runpy
import sys
from pathlib import Path
from threading import Event, Thread


def claim_game_hotkeys():
    """The standalone recorder and Web controller share F9/F12 on this desktop."""
    import ctypes as ct

    kernel = ct.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.restype = ct.c_void_p
    # Windows releases the lifetime marker automatically on child exit or crash.
    if not kernel.CreateMutexW(None, False, r"Local\PawConsole.GameHotkeys"):
        raise ct.WinError(ct.get_last_error())
    if ct.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
        raise SystemExit("录制或对战热键已被使用，请先停止另一项任务。")


def report_frames():
    # The encoder and action stream are buffered. Report completed writes rather
    # than estimating progress from a partially flushed file or the target FPS.
    from src.capture import session

    class MeteredSession(session.Session):
        def write(self, *args, **kwargs):
            super().write(*args, **kwargs)
            if self.count == 1 or self.count % 8 == 0:
                print(f"@rec frames {self.count}")

    session.Session = MeteredSession


def main():
    sys.argv.pop(0)
    script = Path(sys.argv[0])
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    stopped = Event()
    commands = {}

    if script.name in {"record.py", "play.py"}:
        claim_game_hotkeys()
        from src.common.schema import load_config
        from src.control import controller, wininput
        from src.ui.jobs import RECORD_COMMANDS

        hotkeys = load_config()["capture"]["hotkeys"]
        recording = script.name == "record.py"
        stop_vk = wininput.virtual_key(hotkeys["emergency_stop"] if recording else "f12")
        if recording:
            report_frames()

        # Share the listener's normal stop callback without injecting any system keys.
        # src.control.__init__ also imports the controller before the CLI runs.
        class ManagedInput(wininput.WinInput):
            def __enter__(self):
                super().__enter__()
                self.finished = Event()
                if recording:
                    for name, token in RECORD_COMMANDS.items():
                        vk = wininput.virtual_key(hotkeys[name])
                        if vk in self.hotkeys:
                            commands[ord(token)] = self.hotkeys[vk]
                    print("@rec ready")

                def watch():
                    while not self.finished.wait(0.03):
                        if stopped.is_set():
                            self.hotkeys[stop_vk]()
                            return

                Thread(target=watch, daemon=True).start()
                return self

            def __exit__(self, *args):
                self.finished.set()
                commands.clear()
                super().__exit__(*args)

        controller.WinInput = wininput.WinInput = ManagedInput

    def monitor():
        try:
            # A pending synchronous stdin read can stall Windows DLL startup.
            # Read only available bytes. Closing the pipe remains the stop signal.
            if os.name == "nt":
                import _winapi
                import msvcrt
                try:
                    while not stopped.wait(0.05):
                        size, _ = _winapi.PeekNamedPipe(msvcrt.get_osfhandle(0), 0)
                        if size:
                            for token in os.read(0, size):
                                if callback := commands.get(token):
                                    callback()
                except BrokenPipeError:
                    pass
            else:
                os.read(0, 1)
        finally:
            stopped.set()
            if script.name == "train_bc.py":
                _thread.interrupt_main()

    Thread(target=monitor, daemon=True).start()
    try:
        runpy.run_path(str(script), run_name="__main__")
    except KeyboardInterrupt:
        print("已中断任务")


if __name__ == "__main__":
    main()
