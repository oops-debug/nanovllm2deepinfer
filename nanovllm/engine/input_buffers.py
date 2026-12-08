import torch


class InputBuffer:
    """Stable host/device storage; callers must finish H2D before rewriting host data."""

    def __init__(self, shape, dtype, device):
        self.host = torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
        self.device = torch.empty(shape, dtype=dtype, device=device)
        self.array = self.host.numpy()

    def upload(self, count):
        if not 0 <= count <= len(self.array):
            raise ValueError(f"input buffer capacity {len(self.array)} exceeded: {count}")
        view = self.device[:count]
        view.copy_(self.host[:count], non_blocking=True)
        return view
