"""Run from the project root, e.g. python scripts/train_bc.py --synthetic."""

import argparse
import json
import math
import random
import sys
from contextlib import ExitStack
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, time

import torch
from torch.utils.data import DataLoader, IterableDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common.schema import ACTION_DIM, DEFAULT_CONFIG, iter_actions, load_config
from src.data import PartyAnimalsDataset, generate_synthetic_session
from src.data.replay import ReplayPlan
from src.model import ActionNet, amp_dtype, bc_loss


FIELDS = ("frames", "prev_actions", "buttons", "mouse_dx", "mouse_dy", "weight")
KEYS = ("W", "S", "A", "D", "Shift", "Space", "left", "right", "middle")


def compute_pos_weight(dataset, max_weight, mix=None):
    """Count unique supervised frames in the selected training mix, without opening video."""
    if not math.isfinite(max_weight) or max_weight < 1:
        raise ValueError("pos_weight_max must be finite and >= 1")
    ranges = [(p, 0, None) for p in dataset.sessions] if mix is None else [
        (c.session, c.first, c.last) for c in mix.new + mix.old
    ]
    positives = [0] * len(KEYS)
    count = 0
    for session, first, last in ranges:
        episode = None
        with (session / "actions.jsonl").open(encoding="utf-8") as stream:
            for index, line in enumerate(stream):
                if last is not None and index >= last + dataset.chunk_size:
                    break
                row = json.loads(line)
                if row["episode_id"] != episode:
                    episode, start, pending = row["episode_id"], index, []
                # Skip context-only frames and episodes too short for one complete chunk.
                offset = index - start - dataset.seq_len + 1
                if offset < 0 or index < first:
                    continue
                if dataset.weights[row["quality_tag"]] > 0:
                    pending.append(row["keys"] + row["mouse_buttons"])
                if offset >= dataset.chunk_size - 1:
                    for bits in pending:
                        count += 1
                        for j, bit in enumerate(bits):
                            positives[j] += bit
                    pending.clear()
    return torch.tensor([min(max_weight, max(1., (count - p) / p)) if p else 1.
                         for p in positives], dtype=torch.float32)


def button_metrics(counts):
    """First action of each window, unweighted. Exclude absent, never-predicted keys from macro F1."""
    valid, predicted, actual, tp = counts.double().cpu()
    support = predicted + actual
    f1 = 2 * tp / support.clamp_min(1)
    active = support[1:] > 0
    return {
        "activation_rates": dict(zip(KEYS, (predicted / valid.clamp_min(1)).tolist())),
        "target_rates": dict(zip(KEYS, (actual / valid.clamp_min(1)).tolist())),
        "non_w_macro_f1": f1[1:][active].mean().item() if active.any() else 0.,
        "decision_frames": int(valid[0]),
    }


def _button_counts(logits, buttons, weights):
    valid = (weights[:, :1] > 0).expand(-1, len(KEYS))
    predicted = (logits[:, 0].detach() > 0) & valid
    actual = buttons[:, 0].bool() & valid
    return torch.stack((valid, predicted, actual, predicted & actual)).sum(1)


@torch.inference_mode()
def visual_snapshot(checkpoint, root, device="cuda"):
    """Recheck final visual weights on every tenth valid decision, without action input."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = state["config"]
    if cfg["model"]["use_prev_action"]:
        raise ValueError("This check requires a vision-only checkpoint")
    model = ActionNet(cfg, checkpoint=state).to(device).eval()
    dataset = PartyAnimalsDataset(root, cfg)
    selected = islice((s for s in dataset if s["weight"][0] > 0), 0, None, 10)
    counts = torch.zeros((4, len(KEYS)), dtype=torch.long)
    while batch := list(islice(selected, cfg["train"]["batch_size"])):
        frames = torch.stack([s["frames"] for s in batch]).to(device)
        logits, _ = model(frames)
        counts += _button_counts(logits.cpu(), torch.stack([s["buttons"] for s in batch]),
                                 torch.stack([s["weight"] for s in batch]))
    return button_metrics(counts)


def build_optimizer(model, settings):
    lr = settings["lr"]
    scale = settings.get("backbone_lr_scale", 1.0)
    if not math.isfinite(scale) or scale < 0:
        raise ValueError("backbone_lr_scale must be finite and nonnegative")
    heads = [p for name, p in model.named_parameters() if not name.startswith("encoder.")]
    return torch.optim.AdamW([
        {"name": "heads", "params": heads, "lr": lr},
        {"name": "backbone", "params": model.encoder.parameters(), "lr": lr * scale},
    ], lr=lr, weight_decay=settings["weight_decay"])


def _dataset(cfg, roots):
    """Merge sessions before DataLoader partitions them between Windows workers."""
    if not isinstance(roots, (list, tuple)):
        roots = [roots or cfg["capture"]["output_dir"]]
    sessions = []
    for root in roots:
        folder = Path(root).resolve()
        try:
            dataset = PartyAnimalsDataset(folder, cfg)
        except FileNotFoundError:
            print(f"No sessions in {folder}, skipping")
            continue
        sessions.extend(dataset.sessions)
    if not sessions:
        raise FileNotFoundError(f"No session_* directories under {roots}")
    dataset.sessions = list(dict.fromkeys(sessions))
    return dataset


def _count_steps(dataset, batch_size, workers, only_valid=False):
    """Count optimizer steps without decoding video. Each worker has its own last batch."""
    steps = 0
    for worker in range(max(1, workers)):
        count, valid = 0, False
        for session in dataset.sessions[worker::max(1, workers)]:
            episode = None
            for action in iter_actions(session / "actions.jsonl"):
                if action.episode_id != episode:
                    episode = action.episode_id
                    length, ignored = 0, 0
                length += 1
                ignored = ignored + 1 if dataset.weights[action.quality_tag] == 0 else 0
                if length < dataset.seq_len + dataset.chunk_size - 1:
                    continue
                if only_valid and ignored >= dataset.chunk_size:
                    continue
                count += 1
                valid |= ignored < dataset.chunk_size
                if count == batch_size:
                    steps += int(valid)
                    count, valid = 0, False
        steps += int(valid)
    return steps


def _emit(stream, **event):
    print(json.dumps(event, allow_nan=False, ensure_ascii=False), file=stream, flush=True)


@torch.no_grad()
def _validation_loss(model, loader, device, dtype, loss_options):
    model.eval()
    total, mass = torch.zeros((), device=device), 0.0
    for sample in loader:
        weight = sample["weight"].sum().item()
        if not weight:
            continue
        frames, previous, *targets = (sample[key].to(device) for key in FIELDS)
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            outputs = model(frames, previous if model.use_prev_action else None)
            total += bc_loss(*outputs, *targets, prev_buttons=previous[:, -1, :len(KEYS)],
                             **loss_options) * weight
        mass += weight
    model.train()
    return total.item() / mass if mass else None


def _resume_checkpoint(path, cfg):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "config" not in state or "model" not in state:
        raise ValueError("Resume requires a BC checkpoint containing config and model")
    for section, fields in {
        "capture": ("fps", "resolution"),
        "action_space": ("keys", "mouse_buttons", "mouse_bins", "mouse_delta_clip"),
        "model": ("backbone", "seq_len", "action_chunk_size", "hidden_dim", "temporal_layers"),
    }.items():
        for field in fields:
            if state["config"].get(section, {}).get(field) != cfg[section][field]:
                raise ValueError(f"Incompatible checkpoint: {section}.{field}")
    if state["config"]["model"]["use_prev_action"] != cfg["model"]["use_prev_action"]:
        if cfg["model"]["use_prev_action"]:
            raise ValueError("Incompatible checkpoint: model.use_prev_action")
        # Legacy GRU input = [512 visual features, 11 recorded action values].
        # Removing only those columns is equivalent to zeroing feedback at every step.
        key = "gru.0.weight_ih_l0"
        state["model"][key] = state["model"][key][:, :-ACTION_DIM].clone()
        state["config"]["model"]["use_prev_action"] = False
        print("旧权重转为纯视觉续训，已移除 GRU 动作输入列。原权重保持不变。")
    return state


class _ShuffleWindows(IterableDataset):
    """Break up consecutive, almost identical windows. Bound extra RGB storage per worker."""

    def __init__(self, source, dataset):
        self.source = source
        frame_bytes = math.prod(dataset.resolution) * 3
        self.capacity = max(1, (256 << 20) // (frame_bytes * dataset.seq_len))

    def __iter__(self):
        buffer = []
        for sample in self.source:
            if not sample["weight"].any():
                continue
            if len(buffer) < self.capacity:
                buffer.append(sample)
                continue
            i = random.randrange(len(buffer))
            yield buffer[i]
            buffer[i] = sample
        random.shuffle(buffer)
        yield from buffer


def _loader(dataset, batch_size, workers, device, persistent):
    return DataLoader(
        dataset, batch_size=batch_size, num_workers=workers,
        pin_memory=device.type == "cuda", prefetch_factor=1 if workers else None,
        persistent_workers=persistent and workers > 0,
    )


def train(cfg, root, device, output, metrics=None, val_dir=None, *,
          resume=None, lr=None, new_sessions=None, replay_ratio=0.3):
    settings = cfg["train"].copy()
    cfg = {**cfg, "train": settings}
    if lr is not None:
        settings["lr"] = lr
    elif resume:
        settings["lr"] *= 0.5
    if not math.isfinite(settings["lr"]) or settings["lr"] <= 0:
        raise ValueError("lr must be positive and finite")
    state = _resume_checkpoint(resume, cfg) if resume else None
    trained = set(state.get("trained_sessions", [])) if state is not None else set()
    dataset = _dataset(cfg, root)
    replay = ReplayPlan(dataset, new_sessions, replay_ratio) if new_sessions is not None else None
    batch_size = settings["batch_size"]
    workers = min(settings["num_workers"], len(replay.new if replay else dataset.sessions))
    onset = settings.get("onset_weight", 1.)
    if not math.isfinite(onset) or onset < 1:
        raise ValueError("onset_weight must be finite and >= 1")
    loss_options = {"onset_weight": onset}
    shuffle = not cfg["model"]["use_prev_action"]
    if not replay:
        stream = _ShuffleWindows(dataset, dataset) if shuffle else dataset
        loader = _loader(stream, batch_size, workers, device, persistent=True)
    model = ActionNet(cfg, checkpoint=state).to(device).train()
    del state
    if resume:
        print(f"Resuming weights from {resume} with a new optimizer. Prior sessions: {len(trained)}")
    dtype = amp_dtype(device, settings["amp"])
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    optimizer = build_optimizer(model, settings)
    backbone_lr = optimizer.param_groups[1]["lr"]
    print(f"device={device} precision={dtype or torch.float32} "
          f"parameters={sum(p.numel() for p in model.parameters()):,} "
          f"pretrained={model.pretrained} lr={settings['lr']:g} backbone_lr={backbone_lr:g} "
          f"use_prev_action={model.use_prev_action} onset_weight={onset:g}")
    output.parent.mkdir(parents=True, exist_ok=True)
    validation = None
    if val_dir:
        held_out = _dataset(cfg, val_dir)
        if set(held_out.sessions).intersection(dataset.sessions):
            raise ValueError("Validation sessions must be separate from training sessions")
        validation = DataLoader(held_out, batch_size=settings["batch_size"])
    if metrics is not None and not replay:
        total_steps = _count_steps(dataset, batch_size, workers, only_valid=shuffle)
    for epoch in range(1, settings["epochs"] + 1):
        mix = None
        if replay:
            mix = replay.epoch(torch.initial_seed() + epoch)
            stream = _ShuffleWindows(mix, dataset) if shuffle else mix
            loader = _loader(stream, batch_size, workers, device, persistent=False)
            total_steps = mix.steps(batch_size, workers)
            print(f"epoch={epoch} new_windows={replay.new_count} replay_windows={replay.old_count} "
                  f"replay_share={replay.old_count / (replay.new_count + replay.old_count):.1%}",
                  flush=True)
        if settings.get("auto_pos_weight", False) and (epoch == 1 or replay):
            pos_weight = compute_pos_weight(dataset, settings.get("pos_weight_max", 8.), mix)
            print("pos_weight " + " ".join(f"{k}={v:.2f}" for k, v in zip(KEYS, pos_weight.tolist())),
                  flush=True)
            loss_options["pos_weight"] = pos_weight.to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        total_loss = torch.zeros((), device=device)
        hits = torch.zeros(2, device=device)
        counts = torch.zeros((4, len(KEYS)), dtype=torch.long, device=device)
        total_weight = 0.0
        steps = windows = 0
        for sample in loader:
            weight = sample["weight"]
            mass = weight.sum().item()
            if mass == 0:
                continue  # AdamW and batch norm must not update on fully ignored batches.
            # Ignored windows must not affect batch-normalization statistics either.
            keep = (weight > 0).any(dim=1)
            trained.update(name for name, active in zip(sample["session_name"], keep.tolist()) if active)
            if not keep.all():
                for key in FIELDS:
                    sample[key] = sample[key][keep]
            frames, previous, *targets = (sample[key].to(device, non_blocking=True) for key in FIELDS)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                logits, mouse = model(frames, previous if model.use_prev_action else None)
                loss, key_loss, mouse_loss = bc_loss(
                    logits, mouse, *targets, prev_buttons=previous[:, -1, :len(KEYS)],
                    return_parts=True, **loss_options)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.detach() * mass
            total_weight += mass
            steps += 1
            windows += frames.size(0)
            buttons, dx, dy, weights = targets
            counts += _button_counts(logits, buttons, weights)
            if metrics is not None:
                key_hits = ((logits.detach() > 0) == buttons).float().mean(-1)
                axis_hits = (mouse.detach().argmax(-1) == torch.stack((dx, dy), -1)).float().mean(-1)
                hits += (torch.stack((key_hits, axis_hits)) * weights).sum((1, 2))
                value, key_value, mouse_value = torch.stack((loss, key_loss, mouse_loss)).detach().tolist()
                _emit(metrics, event="step", epoch=epoch, total_epochs=settings["epochs"],
                      step=steps, total_steps=total_steps, loss=value, key_loss=key_value, weight_sum=mass,
                      mouse_loss=mouse_value, lr=optimizer.param_groups[0]["lr"], backbone_lr=backbone_lr,
                      gpu_mem_mb=torch.cuda.memory_allocated() / 2**20 if device.type == "cuda" else 0.0,
                      ts=time())
                if steps == 1 or steps % 10 == 0 or steps == total_steps:
                    key_acc, mouse_acc = (hits / total_weight).tolist()
                    print(f"轮次 {epoch}/{settings['epochs']}  步数 {steps}/{total_steps}  "
                          f"损失 {value:.4f}  按键准确率 {key_acc:.2%}  鼠标分桶准确率 {mouse_acc:.2%}",
                          flush=True)
        if not steps:
            raise ValueError("No nonzero-weight windows. Check episode lengths and quality tags.")
        mean_loss = total_loss.item() / total_weight  # Wait for the last CUDA step.
        val_loss = (_validation_loss(model, validation, device, dtype, loss_options)
                    if validation is not None else None)
        elapsed = perf_counter() - start
        print(f"epoch={epoch} steps={steps} loss={mean_loss:.6f} "
              f"ms/step={1000*elapsed/steps:.3f} windows/s={windows/elapsed:.1f} "
              f"input_frames/s={windows*dataset.seq_len/elapsed:.1f}")
        summary = button_metrics(counts)
        rates = " ".join(f"{key}={rate:.1%}" for key, rate in summary["activation_rates"].items())
        print(f"训练首步激活率 ({summary['decision_frames']} 帧) {rates} "
              f"非 W 宏 F1={summary['non_w_macro_f1']:.2%}", flush=True)
        if device.type == "cuda":
            print(f"VRAM peak={torch.cuda.max_memory_allocated()/2**20:.1f} MiB "
                  f"reserved_peak={torch.cuda.max_memory_reserved()/2**20:.1f} MiB")
        # Do not expose a partly written .pt to the next automatic resume.
        temporary = output.with_suffix(".pt.tmp")
        try:
            torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch,
                        "trained_sessions": sorted(trained),
                        "pretrained": model.pretrained, "normalization": model.normalization}, temporary)
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
        if metrics is not None:
            key_acc, mouse_acc = (hits / total_weight).tolist()
            _emit(metrics, event="epoch_end", epoch=epoch, total_epochs=settings["epochs"],
                  train_loss=mean_loss, val_loss=val_loss, key_acc=key_acc, mouse_acc=mouse_acc,
                  elapsed_sec=elapsed, checkpoint=str(output), **summary)
        print(f"checkpoint={output} trained_sessions={len(trained)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data-root", "--data-dir", type=Path, action="extend", nargs="+",
                        help="One or more training roots. Defaults to capture.output_dir")
    parser.add_argument("--extra-data-dir", type=Path, action="extend", nargs="+", default=[],
                        help="Additional training roots, e.g. data/dagger")
    parser.add_argument("--val-data-dir", type=Path, help="Separate validation sessions. Otherwise val_loss is null")
    parser.add_argument("--metrics-file", type=Path, help="Append and flush step and epoch metrics as JSONL")
    source.add_argument("--synthetic", action="store_true",
                        help="Temporary smoke run, defaults to 1 epoch, 3 windows and 0 workers")
    parser.add_argument("--synthetic-steps", type=int, default=1, help="Batches per synthetic epoch")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--resume", type=Path, help="Fine-tune a compatible BC checkpoint without downloading weights")
    parser.add_argument("--lr", type=float, help="Override the configured rate (halved by default on resume)")
    parser.add_argument("--new-sessions", nargs="+", type=Path, action="extend",
                        help="Session directories to train in full, sampling the remaining recordings for replay")
    parser.add_argument("--replay-ratio", type=float, default=0.3,
                        help="Target fraction of old windows [0,1]. 1 includes all old windows.")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=None,
                        help="Use ImageNet weights for the encoder. Disable for offline training.")
    parser.add_argument("--output", type=Path, help="Defaults to checkpoints/bc.pt or bc_synth.pt")
    args = parser.parse_args()
    if not 0 <= args.replay_ratio <= 1:
        parser.error("--replay-ratio must be in [0, 1]")
    if args.synthetic and args.new_sessions:
        parser.error("--new-sessions requires recorded data")
    if args.synthetic and args.extra_data_dir:
        parser.error("--synthetic cannot mix with --extra-data-dir")
    cfg = load_config(args.config)
    if args.pretrained is not None:
        cfg["model"]["pretrained"] = args.pretrained
    settings = cfg["train"]
    if args.synthetic:
        settings.update(epochs=1, batch_size=3, num_workers=0)
    for name in ("epochs", "batch_size", "num_workers", "amp"):
        if getattr(args, name) is not None:
            settings[name] = getattr(args, name)
    if min(args.synthetic_steps, settings["epochs"], settings["batch_size"]) < 1 or settings["num_workers"] < 0:
        parser.error("epochs, batch-size and synthetic-steps must be positive, num-workers nonnegative")
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    with ExitStack() as stack:
        metrics = None
        if args.metrics_file:
            args.metrics_file.parent.mkdir(parents=True, exist_ok=True)
            metrics = stack.enter_context(args.metrics_file.open("a", encoding="utf-8"))
        if args.synthetic:
            root = stack.enter_context(TemporaryDirectory())
            count = (cfg["model"]["seq_len"] + cfg["model"]["action_chunk_size"] - 2
                     + args.synthetic_steps * settings["batch_size"])
            generate_synthetic_session(root, cfg, count)
            output = args.output or Path("checkpoints/bc_synth.pt")
        else:
            root = (args.data_root or [cfg["capture"]["output_dir"]]) + args.extra_data_dir
            output = args.output or Path("checkpoints/bc.pt")
        if args.resume and not args.output:
            output = Path("checkpoints") / f"bc_ft_{int(time() * 1000)}.pt"
        train(cfg, root, device, output, metrics, args.val_data_dir, resume=args.resume, lr=args.lr,
              new_sessions=args.new_sessions, replay_ratio=args.replay_ratio)


if __name__ == "__main__":
    main()
