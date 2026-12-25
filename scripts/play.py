"""Foreground-only play in a custom room. F9 changes driver, F12 exits."""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from threading import Event
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.capture.recorder import _wait_tick, input_codes
from src.capture.screen import Screen, bounds, foreground, target
from src.capture.session import record_session
from src.common.schema import ACTION_KEYS, DEFAULT_CONFIG, key_bindings, load_config
from src.control.controller import ControllerStopped, InputController
from src.control.wininput import WinInput, virtual_key


def load_predictor(config, checkpoint):
    from src.model import ActionNet, SlidingPredictor

    if checkpoint:
        policy = SlidingPredictor.from_checkpoint(checkpoint)
        if policy.bindings != key_bindings(config):
            raise ValueError("Checkpoint key bindings differ from --config")
    else:
        print("仅自测，使用随机初始化模型。")
        policy = SlidingPredictor(ActionNet(config), config)
    w, h = config["capture"]["resolution"]
    blank = np.zeros((h, w, 3), np.uint8)
    for _ in range(config["model"]["seq_len"] + 3):
        policy.predict(blank)
    policy.reset()
    return policy


def wait_for_game(cap):
    # Exact title avoids activating an IDE or browser containing the project name.
    print("请切换到自定义房间，等待前台窗口标题完全匹配", cap["window_title_keywords"])
    stop = Event()
    with WinInput({virtual_key("f12"): stop.set}) as guard:
        while not stop.wait(0.1):
            guard.check()
            hwnd, title = target(cap["window_title_keywords"], exact=True)
            if hwnd:
                return hwnd, title
    raise ControllerStopped()


def captured_frames(pool, screen, hwnd, fps, *, dry_run):
    """One outstanding grab at most, scheduled independently of inference."""
    def grab(deadline, area):
        deadline = _wait_tick(deadline, fps)
        if hwnd and foreground() != hwnd:
            return deadline, None, None
        return deadline, perf_counter(), screen.grab(area)

    fallback = "desktop" if dry_run else None
    area = bounds(hwnd, fallback)
    if not area:
        return
    future = pool.submit(grab, perf_counter() - 1 / fps, area)
    count = 0
    while True:
        deadline, tick, frame = future.result()
        if frame is None or (hwnd and foreground() != hwnd):
            return
        count += 1
        final = dry_run and count == 3 * fps
        if not final:
            area = bounds(hwnd, fallback)
            if not area:
                return
            future = pool.submit(grab, deadline, area)
        yield tick, frame
        if final:
            return


def play_loop(config, policy, frames, hwnd, control, *, dry_run=False, session=None):
    fps = config["capture"]["fps"]
    codes, buttons = input_codes(config)
    bindings = key_bindings(config)
    mouse_names = config["action_space"]["mouse_buttons"]
    previous_driver = None
    latencies = []
    start = perf_counter()
    for tick, frame in frames:
        control.check()
        human = not dry_run and control.human_override
        if human != previous_driver:
            policy.reset()
            previous_driver = human
            if not dry_run:
                print("人工接管" if human else "模型控制")
        if not human:
            action = policy.predict(frame)
            if dry_run:
                ms = (perf_counter() - tick) * 1000
                latencies.append(ms)
                print(f"{len(latencies):03} {ms:.2f} ms {action}")
            else:
                if foreground() != hwnd:
                    return
                human = not control.apply(**action)
        if session is not None:
            if human:
                sample = control.snapshot(codes, buttons)
            else:
                sample = ([int(bindings[name] in action["keys"]) for name in ACTION_KEYS],
                          [int(name in action["mouse_buttons"]) for name in mouse_names],
                          action["mouse_dx"], action["mouse_dy"])
            session.write(frame, *sample, human_override=human)
        if dry_run and len(latencies) >= 3 * fps:
            elapsed = perf_counter() - start
            print(f"frames={len(latencies)} FPS={len(latencies)/elapsed:.2f} "
                  f"mean={np.mean(latencies):.2f} ms p95={np.percentile(latencies, 95):.2f} ms")
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=Path, help="实机控制必须使用已训练的权重")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="只读抓屏与预测，默认测试 90 帧")
    mode.add_argument("--record-dagger", action="store_true", help="记录模型动作及人工接管，写入 data/dagger")
    args = parser.parse_args()
    if not args.dry_run and not args.checkpoint:
        parser.error("实机控制必须提供 --checkpoint，离线测试请用 --dry-run")
    config = load_config(args.config)
    cap = config["capture"]
    policy = load_predictor(config, args.checkpoint)
    takeover = cap["hotkeys"]["toggle_record"]
    if args.dry_run:
        hwnd, title = target(cap["window_title_keywords"], "desktop", exact=True)
        print(f"只读抓屏 {title}，不执行动作，不写入录像。")
    else:
        hwnd, title = wait_for_game(cap)
        print(f"初始为人工操作，{takeover} 切换人工/模型，F12 急停退出。")
    cap["output_dir"] = (ROOT / cap["output_dir"]).parent / "dagger"
    log = record_session(config, title, "DAgger") if args.record_dagger else nullcontext()
    codes, buttons = input_codes(config)
    with Screen(cap["resolution"]) as screen, ThreadPoolExecutor(max_workers=1) as pool, log as session:
        try:
            frames = captured_frames(pool, screen, hwnd, cap["fps"], dry_run=args.dry_run)
            with InputController(takeover_key=None if args.dry_run else takeover,
                                 tracked=codes + buttons if args.record_dagger else (),
                                 stop_key=cap["hotkeys"]["emergency_stop"]) as control:
                play_loop(config, policy, frames, hwnd, control, dry_run=args.dry_run, session=session)
        except (ControllerStopped, KeyboardInterrupt):
            print("已停止控制")


if __name__ == "__main__":
    try:
        main()
    except (ControllerStopped, KeyboardInterrupt):
        print("已退出")
