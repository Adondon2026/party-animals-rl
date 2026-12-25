from collections import deque
import math
from pathlib import Path

import cv2
import numpy as np
import torch

from src.common.schema import ACTION_DIM, ACTION_KEYS, MOUSE_BUTTONS, action_feedback, key_bindings
from .policy import ActionNet, amp_dtype


class SlidingPredictor:
    """One BGR uint8 frame in, InputController.apply(**result) arguments out.

    replan_every=1 replans on each frame. None executes the whole chunk.
    Frames and executed actions are cached even during buffered execution.
    Call reset() at episode boundaries and when control has been interrupted.
    """

    def __init__(self, model: ActionNet, config: dict, device=None, amp: bool | None = None,
                 replan_every: int | None = 1, temperature: float = 0.0):
        self.replan_every = model.chunk_size if replan_every is None else replan_every
        if not 1 <= self.replan_every <= model.chunk_size:
            raise ValueError("replan_every must be between 1 and action_chunk_size")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        self.temperature = temperature
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device).eval()
        self.dtype = amp_dtype(self.device, config["train"]["amp"] if amp is None else amp)
        # Cast the inference encoder once instead of recasting each convolution every frame.
        self.model.encoder.to(dtype=self.dtype or torch.float32, memory_format=torch.channels_last)
        self.history = deque(maxlen=config["model"]["seq_len"])
        self.action_history = deque(maxlen=self.history.maxlen)
        self.pending = deque()
        self.size = tuple(config["capture"]["resolution"])
        self.clip = config["action_space"]["mouse_delta_clip"]
        self.bins = config["action_space"]["mouse_bins"]
        self.bindings = key_bindings(config)
        self.reset()

    @classmethod
    def from_checkpoint(cls, path: str | Path, **kwargs):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        cfg = checkpoint["config"]
        model = ActionNet(cfg, checkpoint=checkpoint)
        return cls(model, cfg, **kwargs)

    def reset(self):
        self.history.clear()
        self.action_history.clear()
        self.pending.clear()
        self.previous = [0.0] * ACTION_DIM

    def _plan(self):
        features = torch.stack(tuple(self.history), dim=1)
        feedback = None
        if self.model.use_prev_action:
            feedback = torch.tensor(list(self.action_history), device=self.device).unsqueeze(0)
        logits, mouse = self.model.decode(features, feedback)
        buttons = logits[0, :self.replan_every] > 0
        mouse = mouse[0, :self.replan_every]
        if self.temperature > 0:
            probs = (mouse / self.temperature).softmax(-1)
            indices = torch.multinomial(probs.flatten(0, 1), 1).reshape(-1, 2)
        else:
            indices = mouse.argmax(-1)
        self.pending.extend(torch.cat((buttons.long(), indices), dim=-1).tolist())

    @torch.inference_mode()
    def predict(self, bgr: np.ndarray) -> dict:
        if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError("Expected HWC uint8 BGR frame")
        if bgr.shape[1::-1] != self.size:
            bgr = cv2.resize(bgr, self.size, interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        frame = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self.device)
        self.history.append(self.model.encode(frame))
        if self.model.use_prev_action:
            self.action_history.append(self.previous)
        if len(self.history) < self.history.maxlen:
            return dict(keys=[], mouse_buttons=[], mouse_dx=0, mouse_dy=0)
        if not self.pending:
            self._plan()
        output = self.pending.popleft()
        dx, dy = self.bins[output[-2]], self.bins[output[-1]]
        if self.model.use_prev_action:
            self.previous = action_feedback(output[:-2], dx, dy, self.clip)
        keys = [self.bindings[name] for i, name in enumerate(ACTION_KEYS) if output[i] > 0]
        buttons = [name for i, name in enumerate(MOUSE_BUTTONS) if output[len(ACTION_KEYS) + i] > 0]
        return dict(keys=keys, mouse_buttons=buttons, mouse_dx=dx, mouse_dy=dy)
