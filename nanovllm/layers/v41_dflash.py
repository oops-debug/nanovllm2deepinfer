"""Greedy block proposal adapter for parallel DFlash hidden states."""
import torch
import torch.nn.functional as F


def sample_block(hidden, verified_token, lm_head, markov_embedding, markov_projection, confidence):
    """Project a parallel draft block, then apply predecessor-dependent sampling."""
    logits = F.linear(hidden, lm_head)
    prior = verified_token
    tokens, scores = [], []
    for step in range(hidden.size(1)):
        features = F.embedding(prior, markov_embedding)
        adjusted = logits[:, step] + F.linear(features, markov_projection)
        prior = adjusted.argmax(dim=-1)
        joined = torch.cat((hidden[:, step], features), dim=-1)
        probabilities = (joined.float() * confidence[step].float()).sum(dim=-1).sigmoid()
        tokens.append(prior)
        scores.append(probabilities)
    return torch.stack(tokens, dim=1), torch.stack(scores, dim=1)
