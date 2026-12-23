"""Text-to-audio retrieval metrics, ensembles and query-bank normalization."""

import torch
import torch.nn.functional as F


def _batches(n, size, device):
    return (torch.arange(i, min(i + size, n), device=device) for i in range(0, n, size))


@torch.no_grad()
def embed_text(model, split):
    model.eval()
    device = split.t2a.device
    n = len(model.caption_features(split))
    return F.normalize(torch.cat([model.text(split, idx) for idx in _batches(n, 512, device)]), dim=1)


@torch.no_grad()
def embed_audio(model, split):
    model.eval()
    idx = torch.arange(len(split.mean), device=split.t2a.device)
    if not model.cfg.seq:
        return F.normalize(model.audio(split, idx), dim=1)
    # Sequence models are trained on 10 s clips: average the embeddings of consecutive windows.
    width = model.cfg.eval_window
    total = torch.zeros(len(idx), model.cfg.embed, device=idx.device)
    for start in range(0, int(split.lens.max()), width):
        has = (split.lens > start).float()[:, None]
        total += has * F.normalize(model.audio(split, idx, window=(start, start + width)), dim=1)
    return F.normalize(total, dim=1)


def similarity(models, split):
    """Mean similarity matrix (captions x audio items) of one or several models."""
    models = models if isinstance(models, (list, tuple)) else [models]
    return torch.stack([embed_text(m, split) @ embed_audio(m, split).T for m in models]).mean(0)


def bank_similarity(models, bank, split):
    """Mean similarity between the bank captions and the audio items of a split."""
    return torch.stack([embed_text(m, bank) @ embed_audio(m, split).T for m in models]).mean(0)


def qb_norm(sim, bank_sim, beta):
    """Query-bank normalization with the inverted softmax (Bogolin et al., CVPR 2022).

    Every audio item is penalized by its similarity to a bank of training captions.
    """
    if beta == 0:
        return sim
    return beta * sim - torch.logsumexp(beta * bank_sim, dim=0, keepdim=True)


def retrieval_metrics(sim, t2a):
    """Recall@1, 5, 10, median rank, and their selection score (mean of the three recalls)."""
    correct = sim[torch.arange(len(t2a), device=sim.device), t2a]
    rank = (sim > correct[:, None]).sum(1) + 1
    out = {f"R@{k}": (rank <= k).float().mean().item() for k in (1, 5, 10)}
    out["medR"] = rank.float().median().item()
    out["score"] = (out["R@1"] + out["R@5"] + out["R@10"]) / 3
    return out


def evaluate(models, split):
    return retrieval_metrics(similarity(models, split), split.t2a)
