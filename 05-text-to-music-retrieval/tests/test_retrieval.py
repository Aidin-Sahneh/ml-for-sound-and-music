"""Fast tests on synthetic features. No downloads and no GPU are needed."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from clap_retrieval.config import BASELINE, MLP_TUNED, N_LAYERS, TextTuning
from clap_retrieval.data import load_splits
from clap_retrieval.evaluation import bank_similarity, evaluate, qb_norm, retrieval_metrics, similarity
from clap_retrieval.features import aspects_to_text
from clap_retrieval.training import best_epoch, train_heads, train_with_text_encoder

CPU = torch.device("cpu")


@pytest.fixture
def features():
    """Captions and audio share a random latent vector, so there is something to learn."""
    g = torch.Generator().manual_seed(0)
    to_audio, to_text = torch.randn(8, 512, generator=g), torch.randn(8, 768, generator=g)

    def clips(n, tokens):
        z = torch.randn(n, 8, generator=g)
        mean = (z @ to_audio)[:, None].repeat(1, N_LAYERS, 1)
        tok = [m[:, None].repeat(1, tokens, 1).half() for m in mean]
        return mean, tok, z @ to_text

    mc_mean, mc_tok, mc_text = clips(160, 9)
    sd_mean, sd_tok, sd_text = clips(20, 25)
    t2a = torch.arange(20).repeat_interleave(2)
    return {
        "mc_mean": mc_mean, "mc_tok": mc_tok, "mc_text": mc_text, "mc_aspect": mc_text,
        "mc_captions": [f"clip {i}" for i in range(160)], "mc_aspect_texts": [f"aspect {i}" for i in range(160)],
        "mc_val_mask": [i % 4 == 0 for i in range(160)],
        "sd_mean": sd_mean, "sd_mean_full": sd_mean, "sd_tok": sd_tok, "sd_text": sd_text[t2a], "sd_t2a": t2a,
        "sd_captions": [f"song {i}" for i in range(40)],
    }


class ToyTextEncoder(nn.Module):
    """Same interface as the parts of SentenceTransformer that the training uses."""

    def __init__(self, n_layers=6):
        super().__init__()
        self.table = nn.Embedding(1000, 768)
        self.layer = nn.ModuleList(nn.Linear(768, 768) for _ in range(n_layers))

    def __getitem__(self, _):
        return SimpleNamespace(auto_model=SimpleNamespace(encoder=SimpleNamespace(layer=self.layer)))

    def tokenize(self, texts):
        return {"ids": torch.tensor([sum(map(ord, t)) % 1000 for t in texts])}

    def forward(self, batch):
        x = self.table(batch["ids"])
        for layer in self.layer:
            x = x + layer(x)
        return {"sentence_embedding": x}


def test_metrics_on_a_known_matrix():
    sim = torch.tensor([[0.9, 0.1, 0.2], [0.8, 0.7, 0.1], [0.3, 0.2, 0.1]])
    m = retrieval_metrics(sim, torch.tensor([0, 1, 2]))  # ranks 1, 2, 3
    assert m["R@1"] == pytest.approx(1 / 3)
    assert m["R@5"] == 1.0
    assert m["medR"] == 2.0


def test_qb_norm_penalizes_hubs():
    sim = torch.tensor([[0.50, 0.49]])
    bank = torch.tensor([[0.9, 0.1], [0.9, 0.1]])  # item 0 is close to every caption of the bank
    assert sim.argmax().item() == 0
    assert qb_norm(sim, bank, 20).argmax().item() == 1
    assert torch.equal(qb_norm(sim, bank, 0), sim)


def test_aspect_lists():
    assert aspects_to_text("['slow piano', 'calm']") == "slow piano, calm"
    assert aspects_to_text("not a list") == "not a list"


def test_splits_do_not_overlap(features):
    train, val, test, test_full = load_splits(features, CPU)
    assert len(train.texts) == 120 and len(val.texts) == 40
    assert not set(train.texts) & set(val.texts)
    assert test_full.captions == test.captions == "song_describer"


@pytest.mark.parametrize("cfg", [
    BASELINE.with_(epochs=5),
    MLP_TUNED.with_(epochs=5, batch=32),
    MLP_TUNED.with_(epochs=2, batch=32, seq=True),
])
def test_heads_learn(features, cfg):
    train, val, test, _ = load_splits(features, CPU)
    model = train_heads(cfg, train, val)
    assert evaluate(model, test)["R@10"] > 0.7  # chance is 0.5
    if cfg.select == "best":
        assert evaluate(model, val)["score"] == pytest.approx(max(h["score"] for h in model.history))


def test_same_seed_gives_the_same_model(features):
    train, val, test, _ = load_splits(features, CPU)
    a, b = (similarity(train_heads(MLP_TUNED.with_(epochs=2, batch=32), train, val, seed=3), test) for _ in range(2))
    assert torch.equal(a, b)


def test_only_the_last_text_layers_are_trained(features):
    train, val, test, test_full = load_splits(features, CPU)
    encoders = []

    def load():
        torch.manual_seed(0)
        encoders.append(ToyTextEncoder())
        return encoders[-1]

    tuning = TextTuning(n_layers=2, lr=1e-3, heads=MLP_TUNED.with_(epochs=2, batch=32))
    model = train_with_text_encoder(tuning, train, val, (train, val, test), load)
    initial = load().state_dict()
    changed = {k.rsplit(".", 1)[0] for k, v in encoders[0].state_dict().items() if not torch.equal(v, initial[k])}
    assert changed == {"layer.4", "layer.5"}
    assert best_epoch(model) in (1, 2)
    assert similarity(model, test_full).shape == (40, 20)
    assert bank_similarity([model], train, test).shape == (120, 20)


def test_training_without_validation_needs_a_length(features):
    train, _, _, _ = load_splits(features, CPU)
    with pytest.raises(ValueError):
        train_with_text_encoder(TextTuning(), train, None, (train,), ToyTextEncoder)
