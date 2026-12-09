"""Local Engram normalization, n-gram hashing and host lookup."""
import re
import unicodedata

import torch


def compressed_ids(decoded, raw):
    keys = {}
    ids = []
    for text, spelling in zip(decoded, raw, strict=True):
        if '\ufffd' in text:
            key = spelling
        else:
            key = unicodedata.normalize('NFD', unicodedata.normalize('NFKC', text))
            key = ''.join(c for c in key if unicodedata.category(c) != 'Mn').lower()
            key = re.sub(r'[ \t\r\n]+', ' ', key)
            key = (key if key == ' ' else key.strip()) or text
        ids.append(keys.setdefault(key, len(keys)))
    return ids


def ngram_indices(tokens, multipliers, table_sizes):
    """tokens is [current, previous, ...], already padded at sequence boundaries."""
    flat = table_sizes.flatten()
    offsets = torch.cat((flat.new_zeros(1), flat.cumsum(0)[:-1])).view_as(table_sizes)
    product = tokens.long() * multipliers
    combined = product[:, 0]
    indices = []
    for i in range(table_sizes.size(0)):
        combined = combined ^ product[:, i + 1]
        indices.append(combined[:, None].remainder(table_sizes[i]) + offsets[i])
    return torch.cat(indices, dim=-1)


def fetch_local(indices, host_table, device):
    return host_table[indices.cpu()].to(device)
