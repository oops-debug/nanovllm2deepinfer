import pytest
import torch

from nanovllm.engine.zos_inputs import build_remap, gather_input_ids


def test_build_remap_handles_reorder_finish_and_fresh_request():
    assert build_remap([10, 11, 12], [12, 99, 10]) == [2, -1, 0]


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_gather_input_ids_uses_previous_rows_and_fresh_tokens(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    remap = torch.tensor([2, -1, 0], device=device, dtype=torch.int32)
    fresh = torch.tensor([900, 901, 902], device=device)
    sampled = torch.tensor([100, 101, 102], device=device)
    predictions = torch.tensor([[110, 111], [120, 121], [130, 131]], device=device)
    lengths = torch.tensor([3, 2, 1], device=device, dtype=torch.int32)
    result = gather_input_ids(fresh, sampled, predictions, remap, lengths)
    assert result.tolist() == [[102, 130, 131], [901, 901, 0], [100, 0, 0]]
