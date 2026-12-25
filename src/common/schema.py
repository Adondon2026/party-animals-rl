"""V1.1 action space, retaining the 1.0 JSON wire format from PROJECT_SPEC."""

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"
SCHEMA_VERSION = "1.0"
ACTION_KEYS = (
    "move_w", "move_s", "move_a", "move_d", "sprint", "jump",
)
MOUSE_BUTTONS = ("left", "right", "middle")
BUTTON_DIM = len(ACTION_KEYS) + len(MOUSE_BUTTONS)
ACTION_DIM = BUTTON_DIM + 2


def action_feedback(buttons, dx, dy, clip):
    """Previous physical action, with each axis independently clipped and normalized."""
    return [*buttons, *(max(-clip, min(clip, v)) / clip for v in (dx, dy))]


def mouse_bin(value, bins):
    """Nearest bin center. At exact midpoints prefer the smaller movement."""
    return min(range(len(bins)), key=lambda i: (abs(bins[i] - value), abs(bins[i])))


def _require(condition, field):
    if not condition:
        raise ValueError(f"Invalid {field}")


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _check_capture(fps, resolution):
    _require(type(fps) is int and fps > 0, "fps")
    _require(isinstance(resolution, list) and len(resolution) == 2
             and all(type(n) is int and n > 0 for n in resolution), "resolution")


def key_bindings(config: dict) -> dict[str, str]:
    return {entry["name"]: entry["key"] for entry in config["action_space"]["keys"]}


def _check_bindings(bindings):
    _require(isinstance(bindings, dict) and set(bindings) == set(ACTION_KEYS)
             and all(isinstance(v, str) and v.strip() for v in bindings.values()),
             "key_bindings")


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    """Keep the YAML structure intact, including the user's physical key mappings."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    try:
        cap, space, model, train = (cfg[k] for k in ("capture", "action_space", "model", "train"))
        _check_capture(cap["fps"], cap["resolution"])
        for name in ("window_title_keywords", "video_codec_preference"):
            values = cap[name]
            _require(isinstance(values, list) and values
                     and all(isinstance(s, str) and s.strip() for s in values), name)
        _require(isinstance(cap["output_dir"], str) and cap["output_dir"].strip(), "output_dir")
        for name in ("toggle_record", "new_episode", "mark_highlight", "emergency_stop"):
            hotkey = cap["hotkeys"][name]
            _require(isinstance(hotkey, str) and hotkey.strip(), name)
        _require(tuple(e["name"] for e in space["keys"]) == ACTION_KEYS, "action key order")
        _check_bindings(key_bindings(cfg))
        _require(space["mouse_buttons"] == list(MOUSE_BUTTONS), "mouse_buttons order")
        clip = space["mouse_delta_clip"]
        _require(_number(clip) and clip > 0, "mouse_delta_clip")
        bins = space["mouse_bins"]
        _require(isinstance(bins, list) and len(bins) >= 3 and 0 in bins
                 and all(_number(x) and abs(x) <= clip for x in bins)
                 and all(a < b for a, b in zip(bins, bins[1:])), "mouse_bins")
        _require(model["backbone"] == "resnet18", "backbone")
        _require(type(model["use_prev_action"]) is bool, "use_prev_action")
        for section, fields in ((model, ("seq_len", "action_chunk_size", "hidden_dim", "temporal_layers")),
                                (train, ("batch_size", "epochs"))):
            for name in fields:
                _require(type(section[name]) is int and section[name] > 0, name)
        _require(_number(model["dropout"]) and 0 <= model["dropout"] < 1, "dropout")
        _require(type(train["num_workers"]) is int and train["num_workers"] >= 0, "num_workers")
        _require(type(train["amp"]) is bool, "amp")
        _require(_number(train["lr"]) and train["lr"] > 0, "lr")
        for name in ("weight_decay", "highlight_weight", "bad_weight"):
            _require(_number(train[name]) and train[name] >= 0, name)
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Invalid config {path}: {exc}") from exc
    return cfg


class _JsonRecord:
    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False, separators=(",", ":"))

    @classmethod
    def from_dict(cls, data: dict):
        try:
            return cls(**data)
        except TypeError as exc:
            raise ValueError(f"Invalid {cls.__name__}: {exc}") from exc

    @classmethod
    def from_json(cls, text: str):
        return cls.from_dict(json.loads(text))


@dataclass
class SessionMeta(_JsonRecord):
    session_id: str
    created_at: str
    fps: int
    resolution: list[int]
    window_title: str
    key_bindings: dict[str, str]
    notes: str = ""
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self):
        _require(self.schema_version == SCHEMA_VERSION, "schema_version")
        _require(isinstance(self.session_id, str) and self.session_id.strip(), "session_id")
        _require(isinstance(self.created_at, str) and len(self.created_at) > 10, "created_at")
        datetime.fromisoformat(self.created_at)
        _check_capture(self.fps, self.resolution)
        _check_bindings(self.key_bindings)
        _require(isinstance(self.window_title, str) and isinstance(self.notes, str), "window_title/notes")

    @classmethod
    def from_dict(cls, data: dict):
        _require(isinstance(data, dict) and "schema_version" in data, "schema_version")
        return super().from_dict(data)

    @classmethod
    def load(cls, path: str | Path):
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    def save(self, path: str | Path):
        Path(path).write_text(self.to_json() + "\n", encoding="utf-8")


@dataclass
class ActionRecord(_JsonRecord):
    frame_idx: int
    ts_ms: float
    keys: list[int]
    mouse_dx: float
    mouse_dy: float
    mouse_buttons: list[int]
    episode_id: int = 0
    human_override: bool = True
    quality_tag: int = 0

    def __post_init__(self):
        for name in ("frame_idx", "episode_id"):
            value = getattr(self, name)
            _require(type(value) is int and value >= 0, name)
        _require(_number(self.ts_ms) and self.ts_ms >= 0, "ts_ms")
        _require(_number(self.mouse_dx) and _number(self.mouse_dy), "mouse delta")
        for name, size in (("keys", len(ACTION_KEYS)), ("mouse_buttons", len(MOUSE_BUTTONS))):
            values = getattr(self, name)
            _require(isinstance(values, list) and len(values) == size
                     and all(type(v) is int and v in (0, 1) for v in values), name)
        _require(type(self.human_override) is bool, "human_override")
        _require(type(self.quality_tag) is int and self.quality_tag in (-1, 0, 1), "quality_tag")

    @classmethod
    def from_dict(cls, data: dict):
        _require(isinstance(data, dict) and {"episode_id", "human_override", "quality_tag"} <= data.keys(),
                 "episode_id/human_override/quality_tag")
        return super().from_dict(data)


def iter_actions(path: str | Path):
    """Validate sequence-level invariants without materializing the JSONL file."""
    last_ts = -1
    with Path(path).open(encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            try:
                action = ActionRecord.from_json(line)
                _require(action.frame_idx == index, f"frame_idx (expected {index})")
                _require(action.ts_ms >= last_ts, "non-monotonic ts_ms")
            except ValueError as exc:
                raise ValueError(f"{path}:{index + 1}: {exc}") from exc
            last_ts = action.ts_ms
            yield action
