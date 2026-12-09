import pytest

from nanovllm.engine.parallel_groups import even_average_blocks, process_groups


def test_deepinfer_layout_dp3_cp2_ep3():
    groups = process_groups(3, 3, 2)
    assert groups['world'] == [[0, 1, 2, 3, 4, 5]]
    assert groups['local'] == groups['enp'] == [[0], [1], [2], [3], [4], [5]]
    assert groups['dp'] == [[0, 2, 4], [1, 3, 5]]
    assert groups['cp'] == [[0, 1], [2, 3], [4, 5]]
    assert groups['ep'] == groups['ep_in_dp'] == [[0, 1, 2], [3, 4, 5]]


def test_invalid_expert_group_size():
    with pytest.raises(ValueError):
        process_groups(3, 4, 2)


def test_block_average_is_rounded_after_reduction():
    assert even_average_blocks(sum([7, 7, 10]), 3) == 8
