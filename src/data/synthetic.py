"""Small deterministic V1.1 fixtures. No game, desktop capture or input injection."""

import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from src.common.schema import ACTION_KEYS, ActionRecord, SessionMeta, key_bindings, load_config


def _video(path, size, fps, count):
    width, height = size
    if ffmpeg := shutil.which("ffmpeg"):
        result = subprocess.run([
            ffmpeg, "-nostdin", "-loglevel", "error", "-f", "lavfi", "-i",
            f"testsrc2=size={width}x{height}:rate={fps}", "-frames:v", str(count),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", str(path),
        ])
        if result.returncode == 0:
            return
    # OpenCV fallback for machines without an H.264 encoder.
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, tuple(size))
    if not writer.isOpened():
        raise OSError(f"Cannot create {path}")
    try:
        for i in range(count):
            frame = np.full((height, width, 3), (20, 60, 90), np.uint8)
            cv2.circle(frame, (i * 7 % width, height // 2), 10, (255, 200, 10), -1)
            writer.write(frame)
    finally:
        writer.release()


def generate_synthetic_session(root: str | Path, config: dict | None = None,
                               num_frames: int = 32) -> Path:
    cfg = config if config is not None else load_config()
    fps, size = cfg["capture"]["fps"], cfg["capture"]["resolution"]
    if num_frames < 1 or any(n % 2 for n in size):
        raise ValueError("Expected positive frame count and even MP4 dimensions")
    session = Path(root) / "session_synth"
    session.mkdir(parents=True, exist_ok=False)
    meta = SessionMeta(
        session_id=session.name, created_at=datetime.now().astimezone().isoformat(),
        fps=fps, resolution=size, window_title="Synthetic", key_bindings=key_bindings(cfg),
    )
    _video(session / "video.mp4", size, fps, num_frames)
    bins = cfg["action_space"]["mouse_bins"]
    with (session / "actions.jsonl").open("w", encoding="utf-8") as stream:
        for i in range(num_frames):
            record = ActionRecord(
                frame_idx=i, ts_ms=i * 1000.0 / fps,
                keys=[int(j == i % len(ACTION_KEYS)) for j in range(len(ACTION_KEYS))],
                mouse_dx=float(bins[i % len(bins)]), mouse_dy=float(bins[-1 - i % len(bins)]),
                mouse_buttons=[i // 4 % 2, i // 2 % 2, i % 2], quality_tag=(0, 1, -1)[i % 3],
            )
            stream.write(record.to_json() + "\n")
    meta.save(session / "meta.json")
    return session
