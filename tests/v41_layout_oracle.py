"""Run the pinned DeepInfer layout logic without importing GPU-only libraries."""
import ast
import math
from dataclasses import dataclass
from functools import lru_cache
from types import SimpleNamespace
from typing import Any, Callable, Iterator, Sequence

import torch


class AttrDict(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


def reference_layout(root, text, count, pages, slots):
    namespace = dict(globals())
    namespace.update(
        envs=SimpleNamespace(DEEPINFER_MAX_BACKTRACKING_TOKENS=6,
                             DEEPINFER_PREFILL_STORE_EXTRA_STATE=False,
                             DEEPINFER_NUM_STATE_SLOTS_RATIO=1.2),
        # Runtime metadata unrelated to layout is deliberately not initialized.
        ModelMetadata=lambda cfg: SimpleNamespace(kvcache_align_to=128, use_fp4_sparse_kv=True),
        dist=SimpleNamespace(get_rank=lambda: 1),
    )

    def load(file, selected=None):
        path = root / 'deepinfer' / file
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        tree.body = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                     and (selected is None or n.name in selected)]
        exec(compile(tree, str(path), 'exec', flags=__import__('__future__').annotations.compiler_flag), namespace)

    load('model_executor/layer_utils.py', {'iter_runtime_attn_modules'})
    load('model_executor/model_metadata_utils.py', {'derive_main_kv_cache_num_per_channels'})
    load('hugging_face/config.py', {'_source_map', '_win_spec', '_compress_spec', '_rope_yarn_params'})
    cache_file = root / 'deepinfer/worker/cache_engine.py'
    names = {n.name for n in ast.parse(cache_file.read_text(encoding='utf-8')).body
             if isinstance(n, ast.FunctionDef) and n.lineno < 205}
    namespace.update(V41_FORMAT=SimpleNamespace(num_elements=512, elements_per_sf=32, bytes_per_token=528),
                     V41_FP4_FORMAT=SimpleNamespace(num_elements=512, elements_per_sf=16, bytes_per_token=288))
    load('worker/cache_engine.py', names | {'StateBlock', 'KVCacheManager', 'KVCache', 'GPUCacheInterface'})
    text = dict(text, rope_theta=10000, compress_rope_theta=160000, num_attention_heads=64, index_n_heads=32)
    source_map = namespace['_source_map']
    shared = AttrDict(layer_kv_map=source_map(text['kv_source_layer_ids'], count),
                      layer_index_k_map=source_map(text.get('index_k_source_layer_ids', text['kv_source_layer_ids']), count))
    ratios = text['compress_ratios'][:count]
    specs = [namespace['_compress_spec'](text, ratio, shared) if ratio else namespace['_win_spec'](text) for ratio in ratios]
    cfg = AttrDict(kv_lora_rank=448, qk_rope_head_dim=64, num_hidden_layers=count,
                   num_key_value_heads=1, window_size=[text['sliding_window']], use_fp4_sparse_kv=True,
                   attn_module_list=[*specs, None], n_prefill_layer=ratios.index(1) if 1 in ratios else count)
    return namespace['GPUCacheInterface']._kvcache_layout(cfg, pages, slots)[:4]
