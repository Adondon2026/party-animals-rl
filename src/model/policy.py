"""A per-frame ResNet-18, visual GRU and two chunk heads. Legacy policies use feedback."""

import torch
from torch import nn
from torch.nn import functional as F

from src.common.schema import ACTION_DIM, BUTTON_DIM
from .resnet import build_encoder

IMAGENET_RGB = {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}


def amp_dtype(device: torch.device, enabled: bool):
    if not enabled or device.type != "cuda":
        return None
    try:
        native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:
        native_bf16 = torch.cuda.get_device_capability(device)[0] >= 8
    return torch.bfloat16 if native_bf16 else torch.float16


class ActionNet(nn.Module):
    def __init__(self, config: dict, *, checkpoint=None):
        super().__init__()
        cfg = config["model"]
        hidden, layers = cfg["hidden_dim"], cfg["temporal_layers"]
        # Restoring a complete checkpoint must never fetch initialization weights.
        self.encoder, self.pretrained = build_encoder(checkpoint is None and cfg.get("pretrained", False))
        self.normalization = IMAGENET_RGB if self.pretrained else None
        if checkpoint is not None:
            self.pretrained = checkpoint.get("pretrained", False)
            self.normalization = checkpoint.get("normalization")  # v1.1 only scaled to [0,1].
        if self.normalization:
            for name in ("mean", "std"):
                values = torch.tensor(self.normalization[name], dtype=torch.float32).view(1, 3, 1, 1)
                self.register_buffer(name, values, persistent=False)
        self.chunk_size = cfg["action_chunk_size"]
        self.use_prev_action = cfg["use_prev_action"]
        self.num_bins = len(config["action_space"]["mouse_bins"])
        inputs = 512 + (ACTION_DIM if self.use_prev_action else 0)
        # cuDNN's fused GRU dropout crashes at process exit on this Windows/cu132
        # build. Explicit inter-layer dropout preserves the same training behavior.
        self.gru = nn.ModuleList(nn.GRU(inputs if i == 0 else hidden, hidden, batch_first=True)
                                 for i in range(layers))
        self.dropout = nn.Dropout(cfg["dropout"])
        self.button_head = nn.Linear(hidden, self.chunk_size * BUTTON_DIM)
        self.mouse_head = nn.Linear(hidden, self.chunk_size * 2 * self.num_bins)
        if checkpoint is not None:
            self.load_state_dict(checkpoint.get("model", checkpoint), strict=True)

    def preprocess(self, frames):
        """Normalize RGB in float32 before casting to the encoder's inference dtype."""
        pixels = frames.float().div_(255.0) if frames.dtype == torch.uint8 else frames.float()
        if self.normalization:
            pixels = (pixels - self.mean) / self.std
        return pixels.to(self.encoder.conv1.weight.dtype)

    def encode(self, frames):
        """RGB [N,3,H,W], uint8 or float already in [0,1]."""
        return self.encoder(self.preprocess(frames))

    def decode(self, features, prev_actions=None):
        # Keep the small recurrent state in FP32 across CUDA/cuDNN versions.
        with torch.autocast(features.device.type, enabled=False):
            inputs = features.float()
            if self.use_prev_action:
                if prev_actions is None:
                    raise ValueError("use_prev_action requires [B,T,11] previous actions")
                inputs = torch.cat((inputs, prev_actions.float()), dim=-1)
            for i, layer in enumerate(self.gru):
                inputs, _ = layer(self.dropout(inputs) if i else inputs)
            last = inputs[:, -1]
            buttons = self.button_head(last).reshape(-1, self.chunk_size, BUTTON_DIM)
            mouse = self.mouse_head(last).reshape(-1, self.chunk_size, 2, self.num_bins)
            return buttons, mouse

    def forward(self, frames, prev_actions=None):
        """[B,T,3,H,W], [B,T,11] -> [B,K,9] and [B,K,2,num_bins] logits."""
        batch, steps = frames.shape[:2]
        features = self.encode(frames.flatten(0, 1))
        return self.decode(features.reshape(batch, steps, -1), prev_actions)


def bc_loss(logits, mouse_logits, buttons, mouse_dx, mouse_dy, weight, *,
            pos_weight=None, onset_weight=1.0, prev_buttons=None, return_parts=False):
    """Weight each changed bit, including t-1 → t. Never scale the mouse CE by button events."""
    bce = F.binary_cross_entropy_with_logits(logits, buttons, pos_weight=pos_weight, reduction="none")
    if onset_weight != 1:
        first = buttons[:, :1] if prev_buttons is None else prev_buttons[:, None, :]
        before = torch.cat((first, buttons[:, :-1]), dim=1)
        bce = bce * (1 + (onset_weight - 1) * (buttons != before))
    discrete = bce.mean(-1)
    target = torch.stack((mouse_dx, mouse_dy), dim=-1)
    motion = F.cross_entropy(mouse_logits.flatten(0, 2), target.flatten(), reduction="none")
    weights = weight.float().reshape(logits.size(0), -1).expand_as(discrete)
    mass = weights.sum().clamp_min(1e-8)
    key_loss = (discrete * weights).sum() / mass
    mouse_loss = (motion.reshape_as(target).mean(-1) * weights).sum() / mass
    total = key_loss + mouse_loss
    return (total, key_loss, mouse_loss) if return_parts else total
