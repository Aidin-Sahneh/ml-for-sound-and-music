"""Training of the heads alone, or of the heads and the last layers of the text encoder."""

import copy
import math
import random

import numpy as np
import torch

from .evaluation import evaluate
from .models import CLAP, info_nce


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _optimizer(model, cfg, extra_groups=()):
    # The layer weights get a 10x learning rate, otherwise they hardly move in a short training.
    mix = [] if model.layer_w is None else [model.layer_w]
    rest = [p for p in model.parameters() if all(p is not q for q in mix)]
    groups = [{"params": rest}, *extra_groups]
    if mix:
        groups.append({"params": mix, "lr": 10 * cfg.lr, "weight_decay": 0.0})
    if cfg.opt == "adam":
        return torch.optim.Adam(groups, lr=cfg.lr)
    return torch.optim.AdamW(groups, lr=cfg.lr, weight_decay=cfg.wd)


def _schedule(optimizer, cfg, steps_per_epoch):
    total = cfg.epochs * steps_per_epoch

    def factor(step):
        if not cfg.cosine:
            return 1.0
        return min(1.0, (step + 1) / steps_per_epoch) * 0.5 * (1 + math.cos(math.pi * step / total))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def train_heads(cfg, train, val, seed=0):
    """Train the projection heads on frozen features. The history is stored in model.history."""
    set_seed(seed)
    device = train.t2a.device
    model = CLAP(cfg).to(device)
    n = len(train.t2a)
    optimizer = _optimizer(model, cfg)
    scheduler = _schedule(optimizer, cfg, math.ceil(n / cfg.batch))
    model.history, best, best_state = [], -1.0, None
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total = 0.0
        for idx in torch.randperm(n, device=device).split(cfg.batch):
            loss = info_nce(model.audio(train, idx, train=True), model.text(train, idx, train=True),
                            model.temperature())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(idx)
        scores = evaluate(model, val)
        model.history.append({"epoch": epoch, "train_loss": total / n, **scores})
        if cfg.select == "best" and scores["score"] > best:
            best, best_state = scores["score"], copy.deepcopy(model.state_dict())
    if cfg.select == "best":
        model.load_state_dict(best_state)
    return model


def best_epoch(model):
    """First epoch with the highest validation score."""
    return max(model.history, key=lambda row: row["score"])["epoch"]


def encode_captions(text_encoder, texts, device, batch=256):
    text_encoder.eval()
    out = []
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        for i in range(0, len(texts), batch):
            out.append(_forward(text_encoder, texts[i:i + batch], device).float())
    return torch.cat(out)


def _forward(text_encoder, texts, device):
    batch = text_encoder.tokenize(texts)
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
    return text_encoder(batch)["sentence_embedding"]


def train_with_text_encoder(tuning, train, val, caption_sets, load_text_encoder, seed=0, stop_after=None):
    """Train the heads together with the last layers of the text encoder.

    With a validation split, the best epoch is kept. With val=None, training stops after
    `stop_after` epochs of the same schedule (used for the final training on all of MusicCaps).
    After training, the captions of every split in `caption_sets` are embedded once and stored in
    model.tuned_text, and the text encoder is released.
    """
    cfg = tuning.heads
    if val is None and stop_after is None:
        raise ValueError("stop_after is needed when there is no validation split")
    set_seed(seed)
    device = train.t2a.device
    text_encoder = load_text_encoder()
    for p in text_encoder.parameters():
        p.requires_grad = False
    text_params = [p for layer in text_encoder[0].auto_model.encoder.layer[-tuning.n_layers:]
                   for p in layer.parameters()]
    for p in text_params:
        p.requires_grad = True

    model = CLAP(cfg).to(device)
    n = len(train.t2a)
    optimizer = _optimizer(model, cfg, extra_groups=[{"params": text_params, "lr": tuning.lr}])
    scheduler = _schedule(optimizer, cfg, math.ceil(n / cfg.batch))
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    model.history, best, best_state = [], -1.0, None
    for epoch in range(1, (stop_after or cfg.epochs) + 1):
        model.train()
        text_encoder.train()
        total = 0.0
        for idx in torch.randperm(n, device=device).split(cfg.batch):
            rows = idx.tolist()
            swap = np.random.rand(len(rows)) < cfg.aspect_p
            texts = [train.aspect_texts[i] if s else train.texts[i] for i, s in zip(rows, swap)]
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                caption = _forward(text_encoder, texts, device)
            z_t = model.proj_t(caption.float())
            z_a = model.audio(train, idx, train=True)
            loss = info_nce(z_a, z_t, model.temperature())
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.item() * len(idx)
        if val is None:
            continue
        model.tuned_text[val.captions] = encode_captions(text_encoder, val.texts, device)
        scores = evaluate(model, val)
        model.history.append({"epoch": epoch, "train_loss": total / n, **scores})
        if scores["score"] > best:
            best = scores["score"]
            best_state = (copy.deepcopy(model.state_dict()),
                          {k: v.detach().clone() for k, v in text_encoder.state_dict().items()})
    if val is not None:
        model.load_state_dict(best_state[0])
        text_encoder.load_state_dict(best_state[1])

    model.tuned_text = {s.captions: encode_captions(text_encoder, s.texts, device) for s in caption_sets}
    model.n_tuned_text_params = sum(p.numel() for p in text_params)
    return model
