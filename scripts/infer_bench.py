"""Measure BGR preprocessing, one new visual encoding, window GRU and CPU output."""

import argparse
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common.schema import DEFAULT_CONFIG, load_config
from src.model import ActionNet, SlidingPredictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    source.add_argument("--checkpoint", type=Path, help="Use trained weights and embedded config")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--replan-every", type=int, default=1, help="1 for every frame, 4 for a V1.1 chunk")
    parser.add_argument("--temperature", type=float, default=0.0, help="0 = greedy, positive = sampling")
    args = parser.parse_args()
    if args.iterations < 1 or args.warmup < 0:
        parser.error("iterations must be positive and warmup must be nonnegative")
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    options = dict(device=device, amp=args.amp, replan_every=args.replan_every, temperature=args.temperature)
    if args.checkpoint:
        policy = SlidingPredictor.from_checkpoint(args.checkpoint, **options)
    else:
        cfg = load_config(args.config)
        policy = SlidingPredictor(ActionNet(cfg), cfg, **options)
    width, height = policy.size
    frame = np.random.default_rng(0).integers(256, size=(height, width, 3), dtype=np.uint8)
    for _ in range(policy.history.maxlen - 1 + args.warmup):
        policy.predict(frame)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    for _ in range(args.iterations):
        policy.predict(frame)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = perf_counter() - start
    print(f"device={device} precision={policy.dtype or torch.float32} "
          f"resolution={width}x{height} seq_len={policy.history.maxlen} iterations={args.iterations} "
          f"replan_every={policy.replan_every} temperature={policy.temperature}")
    print(f"mean={1000 * elapsed / args.iterations:.3f} ms  FPS={args.iterations / elapsed:.1f}")
    if device.type == "cuda":
        print(f"VRAM allocated={torch.cuda.memory_allocated()/2**20:.1f} MiB "
              f"peak={torch.cuda.max_memory_allocated()/2**20:.1f} MiB "
              f"reserved_peak={torch.cuda.max_memory_reserved()/2**20:.1f} MiB")
    else:
        print("VRAM=N/A (CPU)")


if __name__ == "__main__":
    main()
