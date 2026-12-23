"""Experiments with frozen encoders: course baseline, audio layers, projection heads, grid search.

Everything is selected on MusicCaps validation. Song Describer is only reported.
"""

import argparse
import itertools
from pathlib import Path

import torch

from clap_retrieval.config import ALL_LAYERS, BASELINE, MLP, MLP_AUGMENTED, N_LAYERS, SEEDS
from clap_retrieval.data import load_splits
from clap_retrieval.evaluation import evaluate
from clap_retrieval.reporting import describe, over_seeds, save_json
from clap_retrieval.training import best_epoch, train_heads


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", type=Path, default=Path("data/features.pt"))
    parser.add_argument("--output", type=Path, default=Path("outputs/heads.json"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    features = torch.load(args.features, weights_only=True)
    train, val, test, _ = load_splits(features, device)
    results = {}

    def run(name, cfg):
        models = [train_heads(cfg, train, val, seed) for seed in SEEDS]
        val_scores = over_seeds([evaluate(m, val) for m in models])
        test_scores = over_seeds([evaluate(m, test) for m in models])
        results[name] = {
            "trained_parameters": models[0].n_trained_params, "validation": val_scores, "test": test_scores,
            "best_epochs": [best_epoch(m) for m in models] if cfg.select == "best" else None,
        }
        print(describe(name, val_scores, test_scores))
        return val_scores["score"]["mean"]

    run("baseline", BASELINE)
    layer_scores = [run(f"layer_{layer}", BASELINE.with_(layers=(layer,))) for layer in range(N_LAYERS)]
    best_layer = max(range(N_LAYERS), key=layer_scores.__getitem__)

    learned = BASELINE.with_(learn_temp=True, temp=0.07)
    single = run("best_layer_learn_temp", learned.with_(layers=(best_layer,)))
    mixed = run("layer_mix", learned.with_(layers=ALL_LAYERS))
    layers = ALL_LAYERS if mixed >= single else (best_layer,)

    run("mlp", MLP.with_(layers=layers))
    run("mlp_aug", MLP_AUGMENTED.with_(layers=layers))
    run("seq_transformer", MLP_AUGMENTED.with_(layers=layers, seq=True))

    grid = []
    for lr, epochs, dropout, wd in itertools.product((1e-3, 3e-4), (20, 50), (0.2, 0.5), (0.01, 0.1)):
        setting = {"lr": lr, "epochs": epochs, "dropout": dropout, "wd": wd}
        model = train_heads(MLP_AUGMENTED.with_(layers=layers, **setting), train, val, seed=0)
        grid.append({**setting, "val_score": evaluate(model, val)["score"]})
    chosen = max(grid, key=lambda row: row["val_score"])
    print("grid search, chosen on validation:", chosen)
    setting = {k: v for k, v in chosen.items() if k != "val_score"}
    run("mlp_aug_tuned", MLP_AUGMENTED.with_(layers=layers, **setting))

    save_json({"results": results, "grid_search": grid, "chosen": {"layers": list(layers), **setting}}, args.output)


if __name__ == "__main__":
    main()
