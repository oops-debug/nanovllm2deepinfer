from dataclasses import dataclass


class ObjectPool:
    """Grow to the high-water mark; only recycle objects owned by this pool."""

    def __init__(self, factory):
        self.factory = factory
        self.free = []
        self.in_use = set()

    def acquire(self):
        item = self.free.pop() if self.free else self.factory()
        self.in_use.add(item)
        return item

    def release(self, item):
        self.in_use.remove(item)
        item.reset()
        self.free.append(item)


class SequenceMetadata:
    """Borrow a sequence for the duration of the step, without copying its block table."""

    __slots__ = ('seq',)

    def __init__(self, seq=None):
        self.seq = seq

    def reset(self):
        self.seq = None

    def __getattr__(self, name):
        return getattr(self.seq, name)

    def __getitem__(self, key):
        return self.seq[key]

    def __reduce__(self):
        # Sequence's compact worker format sends only the last token in decode.
        return type(self), (self.seq,)


@dataclass(slots=True, eq=False)
class RequestOutput:
    """A borrowed step result. Clone it before retaining it across steps."""

    seq_id: int | None = None
    token_ids: list[int] | None = None
    finish_reason: str | None = None
    structured: bool = False

    def __iter__(self):
        return iter((self.seq_id, self.token_ids, self.finish_reason))

    def clone(self):
        return RequestOutput(self.seq_id, self.token_ids.copy(), self.finish_reason, self.structured)

    def reset(self):
        self.seq_id = self.token_ids = self.finish_reason = None
        self.structured = False


class DeferredRelease:
    def __init__(self):
        self.pending = []

    def collect(self, pool, items):
        if items:
            self.pending.append((pool, items))

    def release(self):
        for pool, items in self.pending:
            for item in items:
                pool.release(item)
        self.pending.clear()
