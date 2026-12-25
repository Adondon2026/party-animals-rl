from collections import deque
from pathlib import Path

import cv2
import torch
from torch.utils.data import IterableDataset, get_worker_info

from src.common.schema import (
    ACTION_DIM, SessionMeta, action_feedback, iter_actions, load_config, mouse_bin,
)


class PartyAnimalsDataset(IterableDataset):
    """At decision t: images through t, feedback through t-1, labels t..t+K-1.

    Each worker owns disjoint sessions and one decoder. Keep frames as bytes
    until the model runs to limit Windows DataLoader shared-memory use.
    """

    def __init__(self, root: str | Path | None = None, config: dict | None = None):
        super().__init__()
        cfg = config if config is not None else load_config()
        capture, train = cfg["capture"], cfg["train"]
        root = Path(root if root is not None else capture["output_dir"])
        self.sessions = sorted(p for p in root.glob("session_*") if p.is_dir())
        if not self.sessions:
            raise FileNotFoundError(f"No session_* directories in {root}")
        self.seq_len = cfg["model"]["seq_len"]
        self.chunk_size = cfg["model"]["action_chunk_size"]
        self.bins = cfg["action_space"]["mouse_bins"]
        self.resolution = capture["resolution"]
        self.fps = capture["fps"]
        self.clip = cfg["action_space"]["mouse_delta_clip"]
        self.weights = {-1: train["bad_weight"], 0: 1.0, 1: train["highlight_weight"]}

    def __iter__(self):
        worker = get_worker_info()
        sessions = self.sessions if worker is None else self.sessions[worker.id::worker.num_workers]
        for session in sessions:
            yield from self._windows(session)

    def _windows(self, session, first_target=0, last_target=None):
        """Optional inclusive replay range. Decode one extra action for causal feedback."""
        meta = SessionMeta.load(session / "meta.json")
        if meta.resolution != self.resolution or meta.fps != self.fps:
            raise ValueError(f"{session}: capture settings differ from config")
        video = cv2.VideoCapture(str(session / "video.mp4"))
        history = deque(maxlen=self.seq_len + self.chunk_size - 1)
        episode = None
        try:
            if not video.isOpened():
                raise OSError(f"Cannot open {session / 'video.mp4'}")
            if abs(video.get(cv2.CAP_PROP_FPS) - meta.fps) > 0.01:
                raise ValueError(f"{session}: video fps differs from metadata")
            start = max(0, first_target - self.seq_len)
            if start and not video.set(cv2.CAP_PROP_POS_FRAMES, start):
                raise OSError(f"{session}: cannot seek to frame {start}")
            for action in iter_actions(session / "actions.jsonl"):
                if action.frame_idx < start:
                    continue
                if last_target is not None and action.frame_idx >= last_target + self.chunk_size:
                    return
                ok, bgr = video.read()
                if not ok:
                    raise ValueError(f"{session}: missing video frame {action.frame_idx}")
                if list(bgr.shape[1::-1]) != meta.resolution:
                    raise ValueError(f"{session}: video resolution differs from metadata")
                if episode != action.episode_id:
                    history.clear()
                    episode = action.episode_id
                    previous = [0.0] * ACTION_DIM
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                history.append((torch.from_numpy(rgb).permute(2, 0, 1), previous, action))
                previous = action_feedback(action.keys + action.mouse_buttons,
                                           action.mouse_dx, action.mouse_dy, self.clip)
                if len(history) < history.maxlen:
                    continue
                frames, feedback, records = zip(*history)
                targets = records[-self.chunk_size:]
                if targets[0].frame_idx < first_target:
                    continue
                yield {
                    "frames": torch.stack(frames[:self.seq_len]),
                    "prev_actions": torch.tensor(feedback[:self.seq_len], dtype=torch.float32),
                    "buttons": torch.tensor([a.keys + a.mouse_buttons for a in targets], dtype=torch.float32),
                    "mouse_dx": torch.tensor([mouse_bin(a.mouse_dx, self.bins) for a in targets]),
                    "mouse_dy": torch.tensor([mouse_bin(a.mouse_dy, self.bins) for a in targets]),
                    "weight": torch.tensor([self.weights[a.quality_tag] for a in targets], dtype=torch.float32),
                    "frame_idx": targets[0].frame_idx,
                    "session_name": session.name,
                    "episode_id": episode,
                    "human_override": torch.tensor([a.human_override for a in targets]),
                    "quality_tag": torch.tensor([a.quality_tag for a in targets]),
                }
            if video.grab():
                raise ValueError(f"{session}: extra video frames without actions")
        finally:
            video.release()
