"""Stream all new windows interleaved with sampled clips from older recordings."""

from array import array
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from random import Random

from torch.utils.data import IterableDataset, get_worker_info

from src.common.schema import iter_actions


def valid_targets(dataset, session):
    """Index only decision frame numbers, never decoded images (4 bytes per window)."""
    targets = array("I")
    episode = None
    for action in iter_actions(session / "actions.jsonl"):
        if action.episode_id != episode:
            episode = action.episode_id
            length = ignored = 0
        length += 1
        ignored = ignored + 1 if dataset.weights[action.quality_tag] == 0 else 0
        if length >= dataset.seq_len + dataset.chunk_size - 1 and ignored < dataset.chunk_size:
            targets.append(action.frame_idx - dataset.chunk_size + 1)
    return targets


@dataclass(frozen=True)
class Clip:
    session: Path
    count: int
    first: int = 0
    last: int | None = None


class ReplayPlan:
    def __init__(self, dataset, new_sessions, ratio):
        if not 0 <= ratio <= 1:
            raise ValueError("replay_ratio must be in [0, 1]")
        new = {Path(s).resolve() for s in new_sessions}
        unknown = new.difference(dataset.sessions)
        if unknown:
            raise ValueError(f"New sessions not found under training roots: {unknown}")
        self.dataset = dataset
        self.new = []
        self.old = {}
        for session in dataset.sessions:
            if session not in new and not ratio:
                continue
            indices = valid_targets(dataset, session)
            if not indices:
                print(f"Skipping {session.name}: no usable windows")
            elif session in new:
                self.new.append(Clip(session, len(indices)))
            else:
                self.old[session] = indices
        self.new_count = sum(c.count for c in self.new)
        if not self.new_count:
            raise ValueError("New sessions have no usable windows. Check episode lengths and quality tags.")
        self.available = sum(map(len, self.old.values()))
        # The ratio is the old share of the final mix. Never repeat a window within an epoch.
        target = self.available if ratio == 1 else round(self.new_count * ratio / (1 - ratio))
        self.old_count = min(self.available, max(int(ratio > 0), target))

    def epoch(self, seed):
        rng = Random(seed)
        fresh = self.new.copy()
        rng.shuffle(fresh)
        clips = []
        if self.old_count:
            # Proportional quotas with a shared random offset preserve the exact total,
            # including when there are more sessions than available replay slots.
            remainder = rng.randrange(self.available)
            for session, indices in self.old.items():
                take, remainder = divmod(len(indices) * self.old_count + remainder, self.available)
                if take:
                    start = rng.randrange(len(indices) - take + 1)
                    clips.append(Clip(session, take, indices[start], indices[start + take - 1]))
            rng.shuffle(clips)
        return ReplayEpoch(self.dataset, fresh, clips)


class ReplayEpoch(IterableDataset):
    """One epoch of sampled clips. Only the small clip list goes to DataLoader workers."""

    def __init__(self, dataset, new, old):
        super().__init__()
        self.dataset, self.new, self.old = dataset, new, old

    def steps(self, batch_size, workers):
        n = max(workers, 1)
        return sum(ceil(sum(c.count for c in self.new[i::n] + self.old[i::n]) / batch_size)
                   for i in range(n))

    def _stream(self, clips):
        for clip in clips:
            for sample in self.dataset._windows(clip.session, clip.first, clip.last):
                if sample["weight"].any():
                    yield sample

    def __iter__(self):
        worker = get_worker_info()
        part = slice(worker.id, None, worker.num_workers) if worker else slice(None)
        fresh, replay = self.new[part], self.old[part]
        n, m = sum(c.count for c in fresh), sum(c.count for c in replay)
        old = self._stream(replay)
        # Distribute old samples across the epoch rather than ending with an old-only pass.
        pending = n // 2
        for sample in self._stream(fresh):
            yield sample
            amount, pending = divmod(pending + m, n)
            for _ in range(amount):
                yield next(old)
