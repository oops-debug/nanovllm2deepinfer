"""V4.1 physical KV ownership and logical index result ownership."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Sharing:
    main: tuple[int, ...]
    index_k: tuple[int, ...]
    topk: tuple[int, ...]

    @classmethod
    def from_config(cls, config, count):
        ratios = config['compress_ratios'][:count]
        ks = config['kv_source_layer_ids']
        iks = config.get('index_k_source_layer_ids', ks)
        ts = config.get('index_source_layer_ids', iks)
        if not set(ks) <= set(iks) <= set(ts):
            raise ValueError('each main KV source must also own index K and top-k results')

        def source_map(ids):
            if any(i < 0 or i >= len(config['compress_ratios']) or not config['compress_ratios'][i] for i in ids):
                raise ValueError('source IDs must refer to compressed layers')
            nearest = None
            out = []
            for i, ratio in enumerate(ratios):
                if i in ids:
                    nearest = i
                out.append(i if nearest is None or ratio == 0 else nearest)
            return tuple(out)

        return cls(source_map(ks), source_map(iks), source_map(ts))
