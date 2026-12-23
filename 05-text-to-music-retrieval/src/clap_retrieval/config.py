"""Constants and experiment configurations."""

from dataclasses import dataclass, field, replace

AUDIO_MODEL = "mtg-upf/clap_omarrq_mp_small_music"
TEXT_MODEL = "sentence-transformers/all-mpnet-base-v2"

SAMPLE_RATE = 24_000
MAX_SECONDS = 30        # central excerpt used by the course protocol
N_LAYERS = 12           # conformer layers of OMAR-RQ
AUDIO_DIM = 512
TEXT_DIM = 768
FRAMES_PER_TOKEN = 19   # OMAR-RQ has 18.75 frames per second, so one token is about 1 s

SEEDS = (0, 1, 2)
QB_BETAS = (0, 5, 10, 20, 30, 50)


@dataclass(frozen=True)
class Config:
    """Settings of one model. The defaults are the course baseline."""

    # model
    layers: tuple = (6,)          # OMAR-RQ layers; more than one adds a learned softmax mix
    head: str = "linear"          # "linear" or "mlp"
    embed: int = 256
    hidden: int = 1024
    dropout: float = 0.2
    temp: float = 0.5             # initial value if learn_temp is True
    learn_temp: bool = False
    seq: bool = False             # transformer pooling over the 1 s tokens
    eval_window: int = 10         # tokens per window when a sequence model reads a long track

    # augmentation
    crop: bool = False            # random crops of 4 to 10 tokens
    aspect_p: float = 0.0         # probability of using the aspect list as the caption

    # training
    opt: str = "adam"             # "adam" or "adamw"
    lr: float = 1e-3
    wd: float = 0.0
    batch: int = 64
    epochs: int = 20
    cosine: bool = False          # cosine decay with one warm-up epoch
    select: str = "last"          # "last" epoch or "best" validation epoch

    def with_(self, **changes):
        return replace(self, **changes)


BASELINE = Config()
ALL_LAYERS = tuple(range(N_LAYERS))

MLP = Config(
    layers=ALL_LAYERS, head="mlp", embed=512, learn_temp=True, temp=0.07,
    opt="adamw", wd=0.01, batch=256, epochs=100, cosine=True, select="best",
)
MLP_AUGMENTED = MLP.with_(crop=True, aspect_p=0.3)

# Setting chosen by the grid search of scripts/train_heads.py on MusicCaps validation.
MLP_TUNED = MLP_AUGMENTED.with_(epochs=20, dropout=0.5)


@dataclass(frozen=True)
class TextTuning:
    """How much of the text encoder is fine-tuned together with the heads."""

    n_layers: int = 4
    lr: float = 2e-5
    heads: Config = field(default_factory=lambda: MLP_TUNED)
