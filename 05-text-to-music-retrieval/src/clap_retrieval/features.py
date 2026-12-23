"""Frozen audio and text features. They are computed once and stored."""

import ast
import math

import numpy as np
import torch
from torchaudio.transforms import Resample

from .config import FRAMES_PER_TOKEN, MAX_SECONDS, N_LAYERS, SAMPLE_RATE


def aspects_to_text(aspect_list):
    """Turn the aspect list of a MusicCaps clip (a string) into one comma-separated text."""
    try:
        return ", ".join(ast.literal_eval(aspect_list))
    except (ValueError, SyntaxError, TypeError):
        return str(aspect_list)


class AudioFeatures:
    """Reads the 12 layers of a frozen OMAR-RQ encoder."""

    def __init__(self, encoder, device):
        self.encoder = encoder
        self.device = device
        self._resamplers = {}

    def _load(self, array):
        return torch.as_tensor(array, dtype=torch.float32, device=self.device).reshape(1, -1)

    def _resample(self, x, sample_rate):
        if sample_rate == SAMPLE_RATE:
            return x
        if sample_rate not in self._resamplers:
            self._resamplers[sample_rate] = Resample(sample_rate, SAMPLE_RATE).to(self.device)
        return self._resamplers[sample_rate](x)

    def _layers(self, x):
        return self.encoder.extract_embeddings(x, layers=set(range(N_LAYERS)))[:, 0]  # (12, T, 512)

    @torch.inference_mode()
    def excerpt(self, array, sample_rate):
        """Central 30 s: time average (12, 512) and tokens of about 1 s (12, T, 512)."""
        x = self._load(array)
        limit = MAX_SECONDS * sample_rate
        if x.size(1) > limit:
            start = x.size(1) // 2 - limit // 2
            x = x[:, start:start + limit]
        frames = self._layers(self._resample(x, sample_rate))
        mean = frames.mean(1)
        n = frames.size(1) // FRAMES_PER_TOKEN
        if n > 0:
            tokens = frames[:, :n * FRAMES_PER_TOKEN].reshape(N_LAYERS, n, FRAMES_PER_TOKEN, -1).mean(2)
        else:
            tokens = mean[:, None]
        return mean.float().cpu(), tokens.half().cpu()

    @torch.inference_mode()
    def whole_track(self, array, sample_rate):
        """Average over 30 s parts that cover the full track (12, 512)."""
        x = self._resample(self._load(array), sample_rate)
        part = SAMPLE_RATE * MAX_SECONDS
        starts = [0]
        if x.size(1) > part:
            starts = np.linspace(0, x.size(1) - part, math.ceil(x.size(1) / part)).astype(int)
        means = [self._layers(x[:, s:s + part]).mean(1) for s in starts]
        return torch.stack(means).mean(0).float().cpu()


def text_features(encoder, texts, device):
    with torch.inference_mode():
        return encoder.encode(list(texts), batch_size=128, convert_to_tensor=True, device=device).float().cpu()
