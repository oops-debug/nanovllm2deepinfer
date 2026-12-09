"""Rank layout and CPU control-plane arithmetic for V2 EP experiments."""


def process_groups(dp, ep, cp):
    """Return the DeepInfer group layout with Engram parallelism disabled."""
    size = dp * cp
    if min(dp, ep, cp) < 1 or size % ep:
        raise ValueError('positive sizes and an evenly divisible EP group are required')
    ranks = list(range(size))
    expert = [ranks[i:i + ep] for i in range(0, size, ep)]
    local = [[rank] for rank in ranks]
    return {
        'world': [ranks], 'local': local, 'dp': [ranks[i::cp] for i in range(cp)],
        'cp': [ranks[i:i + cp] for i in range(0, size, cp)], 'ep': expert,
        'enp': local, 'ep_in_dp': expert,
    }


def prefill_vote_kind(decode_step, all_interval, any_interval):
    if decode_step % any_interval == 0:
        return 'any'
    if decode_step % all_interval == 0:
        return 'all'
    return None


def even_average_blocks(total, ranks):
    return total // (2 * ranks) * 2
