"""Local KV prefix store with full-page hash chains and asynchronous disk reads."""

import hashlib
import os
import struct
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock

import torch


class PrefixStore:
    def __init__(self, root, *, page_size, model_key, host_pages):
        if page_size < 1 or host_pages < 0 or not model_key:
            raise ValueError('invalid prefix store configuration')
        self.root = Path(root) / hashlib.sha256(f'{model_key}/{page_size}'.encode()).hexdigest()
        self.root.mkdir(parents=True, exist_ok=True)
        self.page_size = page_size
        self.host_pages = host_pages
        self.host = OrderedDict()
        self.lock = RLock()
        self.reader = ThreadPoolExecutor(max_workers=1)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.reader.shutdown(wait=True)

    def keys(self, tokens):
        parent = b''
        for start in range(0, len(tokens) - self.page_size + 1, self.page_size):
            page = tokens[start:start + self.page_size]
            parent = hashlib.sha256(parent + struct.pack(f'<{self.page_size}I', *page)).digest()
            yield parent.hex()

    def _remember(self, key, page):
        with self.lock:
            self.host[key] = page
            self.host.move_to_end(key)
            while len(self.host) > self.host_pages:
                self.host.popitem(last=False)

    def put(self, tokens, state):
        if state.ndim != 4 or state.size(2) != len(tokens):
            raise ValueError('KV must cover the supplied tokens')
        for i, key in enumerate(self.keys(tokens)):
            start = i * self.page_size
            page = state[:, :, start:start + self.page_size].detach().to('cpu', copy=True).contiguous()
            with NamedTemporaryFile(dir=self.root, delete=False) as tmp:
                temp_path = Path(tmp.name)
            try:
                torch.save(page, temp_path)
                os.replace(temp_path, self.root / key)
            finally:
                temp_path.unlink(missing_ok=True)
            self._remember(key, page)

    def match(self, tokens):
        matches = []
        for key in self.keys(tokens):
            if not (self.root / key).is_file():
                break
            matches.append(key)
        return tuple(matches)

    def fetch(self, keys):
        def read():
            pages = []
            for key in keys:
                if len(key) != 64 or any(c not in '0123456789abcdef' for c in key):
                    raise ValueError('invalid page key')
                with self.lock:
                    page = self.host.get(key)
                    if page is not None:
                        self.host.move_to_end(key)
                if page is None:
                    page = torch.load(self.root / key, weights_only=True, map_location='cpu')
                    self._remember(key, page)
                pages.append(page)
            return torch.cat(pages, dim=2) if pages else None

        return self.reader.submit(read)
