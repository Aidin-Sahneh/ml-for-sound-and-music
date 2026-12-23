"""Projection heads, pooling and contrastive loss."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import AUDIO_DIM, TEXT_DIM


class MLPHead(nn.Module):
    """Two-layer MLP with a linear skip path."""

    def __init__(self, d_in, d_out, hidden=1024, dropout=0.2):
        super().__init__()
        self.norm = nn.LayerNorm(d_in)
        self.mlp = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, d_out))
        self.skip = nn.Linear(d_in, d_out)

    def forward(self, x):
        x = self.norm(x)
        return self.skip(x) + self.mlp(x)


class SeqPool(nn.Module):
    """Mean of the tokens plus a learned correction read from a CLS token.

    The correction is initialized at zero, so training starts from mean pooling.
    """

    def __init__(self, d=AUDIO_DIM, n_layers=2, heads=8, dropout=0.1):
        super().__init__()
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.out = nn.Linear(d, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, valid):  # x (B, T, d), valid (B, T) bool
        mean = masked_mean(x, valid)
        padding = ~torch.cat([torch.ones_like(valid[:, :1]), valid], 1)
        h = self.enc(torch.cat([self.cls.expand(len(x), -1, -1), x], 1), src_key_padding_mask=padding)
        return mean + self.out(h[:, 0])


def masked_mean(x, valid):
    w = valid.float().unsqueeze(-1)
    return (x * w).sum(1) / w.sum(1).clamp(min=1)


class CLAP(nn.Module):
    """Trainable part of the model: layer mix, pooling, projection heads, temperature."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.layers = list(cfg.layers)
        self.layer_w = nn.Parameter(torch.zeros(len(self.layers))) if len(self.layers) > 1 else None
        self.seq = SeqPool() if cfg.seq else None
        self.proj_a = self._head(AUDIO_DIM)
        self.proj_t = self._head(TEXT_DIM)
        if cfg.learn_temp:
            self.log_scale = nn.Parameter(torch.tensor(math.log(1 / cfg.temp)))
        # Caption embeddings of a fine-tuned text encoder, by caption set. If a set is missing,
        # the frozen embeddings stored in the split are used.
        self.tuned_text = {}
        self.n_tuned_text_params = 0

    def _head(self, d_in):
        if self.cfg.head == "linear":
            return nn.Linear(d_in, self.cfg.embed)
        return MLPHead(d_in, self.cfg.embed, self.cfg.hidden, self.cfg.dropout)

    @property
    def n_trained_params(self):
        return sum(p.numel() for p in self.parameters()) + self.n_tuned_text_params

    def temperature(self):
        if self.cfg.learn_temp:
            return 1 / self.log_scale.clamp(max=math.log(100)).exp()
        return self.cfg.temp

    def mix(self, x):  # (B, 12, ...) -> (B, ...)
        x = x[:, self.layers].float()
        if self.layer_w is None:
            return x[:, 0]
        w = torch.softmax(self.layer_w, 0).view(1, -1, *([1] * (x.dim() - 2)))
        return (x * w).sum(1)

    def audio(self, split, idx, train=False, window=None):
        cfg = self.cfg
        if not cfg.seq and not (train and cfg.crop):
            return self.proj_a(self.mix(split.mean[idx]))
        tok = self.mix(split.tok[idx])  # (B, T, 512)
        lens = split.lens[idx]
        pos = torch.arange(tok.size(1), device=tok.device)[None]
        if train and cfg.crop:  # random contiguous crop of 4 to 10 tokens
            crop = torch.minimum(lens, torch.randint(4, 11, lens.shape, device=lens.device))
            start = (torch.rand(lens.shape, device=lens.device) * (lens - crop + 1)).long()
            valid = (pos >= start[:, None]) & (pos < (start + crop)[:, None])
        elif window is not None:
            valid = (pos >= window[0]) & (pos < window[1]) & (pos < lens[:, None])
        else:
            valid = pos < lens[:, None]
        return self.proj_a(self.seq(tok, valid) if cfg.seq else masked_mean(tok, valid))

    def caption_features(self, split):
        return self.tuned_text.get(split.captions, split.text)

    def text(self, split, idx, train=False):
        x = self.caption_features(split)[idx]
        if train and self.cfg.aspect_p > 0 and split.aspect is not None:
            swap = torch.rand(len(idx), device=x.device) < self.cfg.aspect_p
            x = torch.where(swap[:, None], split.aspect[idx], x)
        return self.proj_t(x)


def info_nce(z_a, z_t, temp):
    """Symmetric InfoNCE loss."""
    z_a, z_t = F.normalize(z_a, dim=1), F.normalize(z_t, dim=1)
    logits = z_a @ z_t.T / temp
    labels = torch.arange(len(z_a), device=z_a.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
