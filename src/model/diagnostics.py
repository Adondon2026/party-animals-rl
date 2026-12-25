"""Single-session, bounded-memory Grad-CAM diagnostics for the local console."""

import base64
from array import array
from collections import OrderedDict
from pathlib import Path
from threading import RLock

import cv2
import numpy as np
import torch

from src.common.schema import (
    ACTION_DIM, ACTION_KEYS, MOUSE_BUTTONS, ActionRecord, SessionMeta, action_feedback, load_config,
)
from .policy import ActionNet


def _jpeg(frame):
    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise OSError("Could not encode diagnostic JPEG")
    return base64.b64encode(data).decode("ascii")


def _overlay(frame, activation, gradient):
    weights = gradient.mean(dim=(1, 2), keepdim=True)
    heat = (activation * weights).sum(0).relu()
    # No spatial evidence for the selected button: show visual feature energy.
    fallback = (heat.max() - heat.min()) < 1e-8
    heat = torch.where(fallback, activation.square().mean(0), heat).cpu().numpy()
    heat -= heat.min()
    heat /= max(float(heat.max()), 1e-12)
    # Normalized entropy of the spatial distribution, before interpolation.
    p = heat[heat > 0].astype(np.float64)
    concentration = 0.0
    if p.size and heat.size > 1:
        p /= p.sum()
        concentration = float(np.clip(1 + np.sum(p * np.log(p)) / np.log(heat.size), 0, 1))
    height, width = frame.shape[:2]
    heat = cv2.resize(heat, (width, height), interpolation=cv2.INTER_LINEAR)
    _, peak, _, (x, y) = cv2.minMaxLoc(heat)
    color = cv2.applyColorMap(np.rint(heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(frame, 0.55, color, 0.45, 0), {
        "peak_xy_norm": [x / max(1, width - 1), y / max(1, height - 1)] if peak else [0.5, 0.5],
        "concentration": concentration,
        "method": "feature_energy" if fallback.item() else "grad_cam",
    }


class SessionDiagnostics:
    """Explain the highest current button logit. Only legacy models receive recorded actions."""

    def __init__(self, checkpoint_path: str, config_path: str = "configs/default.yaml",
                 device: str = "auto"):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        cfg = checkpoint.get("config") or load_config(config_path)
        self.model = ActionNet(cfg, checkpoint=checkpoint)
        self.model.to(self.device).eval().requires_grad_(False)
        # cuDNN needs training reserve space for RNN backward. Each V1.1 GRU
        # is single-layer with zero internal dropout. Keep external dropout,
        # batch norm and all other modules in eval mode.
        for layer in self.model.gru:
            layer.train()
        self.seq_len = cfg["model"]["seq_len"]
        self.clip = cfg["action_space"]["mouse_delta_clip"]
        self.bins = cfg["action_space"]["mouse_bins"]
        self._lock = RLock()
        self._session = None
        self._video = None
        self._cache = OrderedDict()

    def close(self):
        with self._lock:
            if self._video is not None:
                self._video.release()
            self._video = self._session = None
            self._cache.clear()
            self._offsets = array("Q")

    def _open(self, folder):
        if self._session == folder:
            return
        self.close()
        self._meta = SessionMeta.load(folder / "meta.json")
        # Eight bytes per action instead of keeping the full JSON records in RAM.
        offset = 0
        with (folder / "actions.jsonl").open("rb") as stream:
            for line in stream:
                self._offsets.append(offset)
                offset += len(line)
        video = cv2.VideoCapture(str(folder / "video.mp4"))
        if not video.isOpened():
            raise OSError(f"Cannot open video in {folder}")
        if int(video.get(cv2.CAP_PROP_FRAME_COUNT)) != len(self._offsets):
            video.release()
            raise ValueError(f"Video/action count mismatch in {folder}")
        self._video, self._session = video, folder
        self._position = 0

    def _context(self, index):
        """Read one extra action for the first input frame. Never cross an episode."""
        start = max(0, index - self.seq_len + (not self.model.use_prev_action))
        records = []
        with (self._session / "actions.jsonl").open("rb") as stream:
            stream.seek(self._offsets[start])
            for i in range(start, index + 1):
                action = ActionRecord.from_json(stream.readline())
                if action.frame_idx != i:
                    raise ValueError(f"Expected frame_idx {i}, received {action.frame_idx}")
                if records and records[-1].episode_id != action.episode_id:
                    records.clear()
                records.append(action)
        # At the start of an episode repeat its first image and use neutral feedback.
        indices = [a.frame_idx for a in records[-self.seq_len:]]
        indices = [indices[0]] * (self.seq_len - len(indices)) + indices
        if not self.model.use_prev_action:
            return records[-1], indices, None
        feedback = [action_feedback(a.keys + a.mouse_buttons, a.mouse_dx, a.mouse_dy, self.clip)
                    for a in records[:-1]]
        feedback = [[0.0] * ACTION_DIM] * (self.seq_len - len(feedback)) + feedback
        return records[-1], indices, torch.tensor([feedback], device=self.device)

    @torch.no_grad()
    def _features(self, indices):
        """Decode only missing frames, and cache layer4 outputs without autograd graphs."""
        missing = [i for i in dict.fromkeys(indices) if i not in self._cache]
        if missing:
            frames = []
            for i in missing:
                if self._position != i and not self._video.set(cv2.CAP_PROP_POS_FRAMES, i):
                    raise OSError(f"Cannot seek to frame {i}")
                ok, frame = self._video.read()
                if not ok:
                    raise OSError(f"Cannot decode frame {i}")
                self._position = i + 1
                if list(frame.shape[1::-1]) != self._meta.resolution:
                    raise ValueError("Session resolution differs from video")
                frames.append(frame)
            rgb = np.stack([cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in frames])
            x = self.model.preprocess(torch.from_numpy(rgb).permute(0, 3, 1, 2).to(self.device))
            enc = self.model.encoder
            x = enc.maxpool(enc.relu(enc.bn1(enc.conv1(x))))
            maps = enc.layer4(enc.layer3(enc.layer2(enc.layer1(x))))
            for i, frame, spatial in zip(missing, frames, maps):
                self._cache[i] = frame, spatial.clone()
        for i in indices:
            self._cache.move_to_end(i)
        while len(self._cache) > 2 * self.seq_len:
            self._cache.popitem(last=False)
        raw = self._cache[indices[-1]][0]
        return raw, torch.stack([self._cache[i][1] for i in indices])

    def _prediction(self, logits, mouse):
        probs = logits.sigmoid().tolist()
        chunk = []
        for row, (dx, dy) in zip(probs, mouse.argmax(-1).tolist()):
            bits = [int(p > 0.5) for p in row]
            chunk.append({
                "keys": dict(zip(ACTION_KEYS, bits)),
                "mouse_buttons": dict(zip(MOUSE_BUTTONS, bits[len(ACTION_KEYS):])),
                "mouse_dx": float(self.bins[dx]), "mouse_dy": float(self.bins[dy]),
            })
        return {
            **chunk[0], "key_probs": dict(zip(ACTION_KEYS, probs[0])),
            "mouse_button_probs": dict(zip(MOUSE_BUTTONS, probs[0][len(ACTION_KEYS):])),
            "chunk_preview": chunk,
        }

    @torch.inference_mode(False)
    @torch.enable_grad()
    def inspect_frame(self, session_dir: str, frame_idx: int) -> dict:
        with self._lock:
            self._open(Path(session_dir).resolve())
            total = len(self._offsets)
            if not 0 <= frame_idx < total:
                raise IndexError(f"Frame {frame_idx} outside [0, {total})")
            action, indices, previous = self._context(frame_idx)
            raw, maps = self._features(indices)
            # Only differentiate the pooling, recurrent layers and action heads.
            features = self.model.encoder.avgpool(maps.requires_grad_()).flatten(1)
            logits, mouse = self.model.decode(features.unsqueeze(0), previous)
            gradient, = torch.autograd.grad(logits[0, 0].max(), maps)
            overlay, summary = _overlay(raw, maps[-1].detach(), gradient[-1])
            return {
                "frame_idx": frame_idx, "total_frames": total,
                "overlay_jpeg_b64": _jpeg(overlay), "raw_jpeg_b64": _jpeg(raw),
                "gt": {
                    "keys": dict(zip(ACTION_KEYS, action.keys)),
                    "mouse_buttons": dict(zip(MOUSE_BUTTONS, action.mouse_buttons)),
                    "mouse_dx": float(action.mouse_dx), "mouse_dy": float(action.mouse_dy),
                    "quality_tag": action.quality_tag, "episode_id": action.episode_id,
                },
                "pred": self._prediction(logits[0].detach(), mouse[0].detach()),
                "attention_summary": summary,
            }
