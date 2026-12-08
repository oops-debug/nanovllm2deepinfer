from contextlib import contextmanager

import torch


@contextmanager
def forbid_cuda_sync():
    """Trap implicit CUDA synchronization in the launch path."""
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode('error')
    try:
        yield
    finally:
        torch.cuda.set_sync_debug_mode(previous)
