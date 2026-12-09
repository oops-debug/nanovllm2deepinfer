import json

import pytest

from nanovllm.engine.v41_cache import plan_cache
from nanovllm.engine.v41_sharing import Sharing
from test_4_1 import fixture


def test_segmented_sharing_saves_real_page_regions():
    cfg = fixture()
    sharing = Sharing.from_config(cfg, 40)
    assert (sharing.main[28], sharing.index_k[28], sharing.topk[28]) == (20, 20, 28)
    assert sharing.main[39] == 39
    layout = plan_cache(cfg)
    assert layout.layers[28].main is layout.layers[20].main
    assert layout.layers[28].index is layout.layers[20].index
    assert layout.layers[28].swa is not layout.layers[20].swa
    owners = [i for i, ratio in enumerate(cfg['compress_ratios']) if ratio]
    private = plan_cache(dict(cfg, kv_source_layer_ids=owners, index_source_layer_ids=owners))
    assert layout.page_bytes * 2 < private.page_bytes
    print(json.dumps(dict(shared_page_bytes=layout.page_bytes, private_page_bytes=private.page_bytes)))


def test_invalid_sharing_is_rejected():
    with pytest.raises(ValueError):
        Sharing.from_config(dict(fixture(), index_k_source_layer_ids=[2]), 40)
