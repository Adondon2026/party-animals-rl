"""Stream one image and one v1 action per tick. Publish only finalized sessions."""

import os
import shutil
import subprocess
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from src.common.schema import ActionRecord, SessionMeta, key_bindings


def _ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        return get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return None


def _encoder_command(exe, codec, width, height, fps):
    opts = (["-preset", "p3", "-tune", "ll"] if codec == "h264_nvenc"
            else ["-preset", "veryfast", "-tune", "zerolatency"])
    return [exe, "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0",
            "-an", "-c:v", codec, *opts, "-pix_fmt", "yuv420p",
            "-b:v", "850k", "-maxrate", "1100k", "-bufsize", "1700k"]


@contextmanager
def _video(path, meta, preferences):
    w, h = meta.resolution
    if w % 2 or h % 2:
        raise ValueError("MP4 capture requires even width and height")
    exe = _ffmpeg()
    for codec in preferences:
        if codec == "mp4v":
            break
        if not exe or codec not in ("h264_nvenc", "libx264"):
            continue
        cmd = _encoder_command(exe, codec, w, h, meta.fps)
        # A listed encoder may still fail on the installed GPU or driver.
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        try:
            subprocess.run([*cmd, "-f", "null", "-"], input=bytes(w*h*3),
                           capture_output=True, timeout=8, check=True, creationflags=flags)
            proc = subprocess.Popen([*cmd, str(path)], stdin=subprocess.PIPE, creationflags=flags)
        except (OSError, subprocess.SubprocessError) as exc:
            print(f"{codec} unavailable ({type(exc).__name__}), trying next encoder")
            continue
        print(f"Encoder: {codec}")
        with proc:
            try:
                yield lambda frame: proc.stdin.write(memoryview(frame))
            finally:
                proc.stdin.close()
        if proc.returncode:
            raise OSError(f"{codec} exited with status {proc.returncode}")
        return

    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), meta.fps, (w, h))
    if not video.isOpened():
        raise OSError(f"Cannot open video writer: {path}")
    print("Encoder: OpenCV mp4v (variable bitrate)")
    try:
        yield video.write
    finally:
        video.release()


class Session:
    def __init__(self, meta, video_write, actions):
        self.meta = meta
        self.video_write = video_write
        self.actions = actions
        self.start = perf_counter()
        self.count = 0
        self.episode = 0
        self.highlight = False

    def mark(self, event):
        if event == "new_episode":
            self.episode += 1
            self.highlight = False
        elif event == "mark_highlight":
            self.highlight = not self.highlight

    def write(self, frame, keys, mouse_buttons, dx, dy, *, human_override=True):
        w, h = self.meta.resolution
        if frame.shape != (h, w, 3) or frame.dtype != np.uint8:
            raise ValueError("Expected a BGR uint8 frame matching meta.resolution")
        action = ActionRecord(self.count, (perf_counter() - self.start) * 1000,
                              keys, float(dx), float(dy), mouse_buttons,
                              episode_id=self.episode, quality_tag=int(self.highlight),
                              human_override=human_override)
        line = action.to_json()
        self.video_write(np.ascontiguousarray(frame))
        self.actions.write(line + "\n")
        self.count += 1


@contextmanager
def record_session(config, title, notes=""):
    cap = config["capture"]
    now = datetime.now().astimezone()
    root = Path(cap["output_dir"])
    final = root / now.strftime("session_%Y%m%d_%H%M%S")
    if final.exists() or (root / f".{final.name}.partial").exists():
        final = root / now.strftime("session_%Y%m%d_%H%M%S_%f")
    temp = root / f".{final.name}.partial"
    temp.mkdir(parents=True)
    meta = SessionMeta(final.name, now.isoformat(), cap["fps"], cap["resolution"],
                       title, key_bindings(config), notes)
    meta.save(temp / "meta.json")
    path = temp / "video.mp4"
    with _video(path, meta, cap["video_codec_preference"]) as write_video, \
            (temp / "actions.jsonl").open("w", encoding="utf-8") as actions:
        session = Session(meta, write_video, actions)
        yield session

    if not session.count:
        shutil.rmtree(temp)
        return
    video = cv2.VideoCapture(str(path))
    try:
        if int(video.get(cv2.CAP_PROP_FRAME_COUNT)) != session.count:
            raise OSError(f"Video/action count mismatch, incomplete session kept at {temp}")
    finally:
        video.release()
    temp.rename(final)
    print(f"Saved {session.count} frames to {final}")
