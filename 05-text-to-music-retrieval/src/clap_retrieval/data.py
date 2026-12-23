"""Splits built from the stored features."""

from dataclasses import dataclass, replace
from typing import Optional

import numpy as np
import torch

from .config import N_LAYERS


@dataclass
class Split:
    """Audio items, captions, and for every caption the index of its audio item (t2a)."""

    name: str
    mean: torch.Tensor                  # (items, 12, 512) time-averaged layers
    tok: torch.Tensor                   # (items, 12, T, 512) tokens of about 1 s
    lens: torch.Tensor                  # (items,) valid tokens
    text: torch.Tensor                  # (captions, 768) frozen caption embeddings
    t2a: torch.Tensor                   # (captions,)
    texts: list
    aspect: Optional[torch.Tensor] = None
    aspect_texts: Optional[list] = None
    captions: str = ""                  # splits with the same value share their captions

    def __post_init__(self):
        self.captions = self.captions or self.name

    def tokens_to(self, device):
        """Move the largest tensor, for example to free GPU memory."""
        self.tok = self.tok.to(device)
        return self


def pad_tokens(tokens):
    lens = torch.tensor([t.shape[1] for t in tokens])
    out = torch.zeros(len(tokens), N_LAYERS, int(lens.max()), tokens[0].shape[-1], dtype=torch.float16)
    for i, t in enumerate(tokens):
        out[i, :, :t.shape[1]] = t
    return out, lens


def musiccaps_split(features, name, index, device):
    f = features
    tok, lens = pad_tokens([f["mc_tok"][i] for i in index])
    return Split(
        name=name, mean=f["mc_mean"][index].to(device), tok=tok.to(device), lens=lens.to(device),
        text=f["mc_text"][index].to(device), t2a=torch.arange(len(index), device=device),
        texts=[f["mc_captions"][i] for i in index], aspect=f["mc_aspect"][index].to(device),
        aspect_texts=[f["mc_aspect_texts"][i] for i in index],
    )


def load_splits(features, device):
    """Course split: the balanced subset of MusicCaps is validation, Song Describer is test."""
    is_val = np.asarray(features["mc_val_mask"], dtype=bool)
    train = musiccaps_split(features, "musiccaps_train", np.where(~is_val)[0], device)
    val = musiccaps_split(features, "musiccaps_val", np.where(is_val)[0], device)
    tok, lens = pad_tokens(features["sd_tok"])
    test = Split(
        name="song_describer", mean=features["sd_mean"].to(device), tok=tok.to(device), lens=lens.to(device),
        text=features["sd_text"].to(device), t2a=features["sd_t2a"].to(device), texts=features["sd_captions"],
    )
    test_full = replace(test, name="song_describer_full", mean=features["sd_mean_full"].to(device),
                        captions=test.name)
    return train, val, test, test_full
