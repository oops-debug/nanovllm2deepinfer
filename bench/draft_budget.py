from bisect import bisect_left
from dataclasses import dataclass
from math import isfinite, prod
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import time

import torch


@dataclass(frozen=True)
class RuntimeCurve:
    buckets: tuple[int, ...]
    seconds: tuple[float, ...]

    def __post_init__(self):
        if not self.buckets or len(self.buckets) != len(self.seconds):
            raise ValueError('expected a latency for every query bucket')
        if tuple(sorted(set(self.buckets))) != self.buckets or self.buckets[0] < 1:
            raise ValueError('query buckets must be positive and strictly increasing')
        if any(not isfinite(seconds) or seconds <= 0 for seconds in self.seconds):
            raise ValueError('step latency must be positive and finite')

    def at(self, total_q):
        index = bisect_left(self.buckets, total_q)
        if index == len(self.buckets):
            return float('inf')
        return self.seconds[index]


def choose_budget(confidences, curve):
    """Maximize expected output per step under measured latency buckets."""
    rows = len(confidences)
    if not rows:
        return 0
    values = sorted((prod(row[:end]) for row in confidences for end in range(1, len(row) + 1)), reverse=True)
    best, best_score = 0, rows / curve.at(rows)
    expected = float(rows)
    for budget, value in enumerate(values, start=1):
        expected += value
        score = expected / curve.at(rows + budget)
        if score > best_score:
            best, best_score = budget, score
    return best


def allocate_on_device(confidences, budget, *, limits=None):
    """Return each request's draft length after a prefix-aware global selection."""
    count, depth = confidences.shape
    if budget < 0 or budget > count * depth:
        raise ValueError('draft budget exceeds available positions')
    if not budget:
        return torch.zeros(count, dtype=torch.int32, device=confidences.device)
    weights = confidences.float().cumprod(dim=1)
    if limits is not None:
        if limits.shape != (count,):
            raise ValueError('expected one depth limit per request')
        positions = torch.arange(depth, device=confidences.device)
        weights = weights.masked_fill(positions >= limits[:, None], -1.0)
    # Stable row-major ties retain each row's prefix when probabilities are equal.
    indices = weights.flatten().argsort(descending=True, stable=True)[:budget]
    valid = weights.flatten()[indices] >= 0
    lengths = torch.zeros(count, dtype=torch.int32, device=confidences.device)
    return lengths.scatter_add_(0, indices // depth, valid.to(torch.int32))


def load_curve(path, key, *, ttl=3600, now=None):
    now = time() if now is None else now
    try:
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        if data['key'] != key or not 0 <= now - data['timestamp'] < ttl:
            return None
        return RuntimeCurve(tuple(data['buckets']), tuple(data['seconds']))
    except (OSError, KeyError, TypeError, ValueError):
        return None


def save_curve(path, key, curve, *, now=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = dict(key=key, timestamp=time() if now is None else now, buckets=curve.buckets, seconds=curve.seconds)
    with NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, delete=False) as file:
        json.dump(data, file)
    temp_path = Path(file.name)
    try:
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)
