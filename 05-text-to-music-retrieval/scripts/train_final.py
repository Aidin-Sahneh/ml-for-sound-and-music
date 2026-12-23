"""Fine-tune the text encoder, build the ensemble and evaluate the final model.

1. The heads are trained together with the last 2 or 4 layers of the text encoder (3 seeds each).
2. The number of layers and the strength of QB-norm are chosen on MusicCaps validation.
3. The chosen model is trained again on all of MusicCaps for the median best epoch.
4. Both ensembles are evaluated on Song Describer, with the central 30 s and with the whole song.
"""

import argparse
import statistics
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from clap_retrieval.config import QB_BETAS, SEEDS, TEXT_MODEL, TextTuning
from clap_retrieval.data import load_splits, musiccaps_split
from clap_retrieval.evaluation import bank_similarity, evaluate, qb_norm, retrieval_metrics, similarity
from clap_retrieval.reporting import describe, over_seeds, save_json
from clap_retrieval.training import best_epoch, train_with_text_encoder


def evaluate_ensemble(models, bank, splits, beta):
    rows = []
    for audio, split in splits.items():
        sim, bank_sim = similarity(models, split), bank_similarity(models, bank, split)
        for b in (0, beta):
            rows.append({"audio": audio, "qb_norm_beta": b, **retrieval_metrics(qb_norm(sim, bank_sim, b), split.t2a)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", type=Path, default=Path("data/features.pt"))
    parser.add_argument("--output", type=Path, default=Path("outputs/final.json"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    features = torch.load(args.features, weights_only=True)
    train, val, test, test_full = load_splits(features, device)
    test_audio = {"central 30 s": test, "whole song": test_full}

    def load_text_encoder():
        return SentenceTransformer(TEXT_MODEL, device=str(device))

    models, results = {}, {}
    for n_layers in (2, 4):
        tuning = TextTuning(n_layers=n_layers)
        models[n_layers] = [train_with_text_encoder(tuning, train, val, (train, val, test), load_text_encoder, seed)
                            for seed in SEEDS]
        val_scores = over_seeds([evaluate(m, val) for m in models[n_layers]])
        test_scores = over_seeds([evaluate(m, test) for m in models[n_layers]])
        name = f"text_encoder_last_{n_layers}"
        results[name] = {
            "trained_parameters": models[n_layers][0].n_trained_params, "validation": val_scores,
            "test": test_scores, "best_epochs": [best_epoch(m) for m in models[n_layers]],
        }
        print(describe(name, val_scores, test_scores))

    n_layers = max(models, key=lambda n: results[f"text_encoder_last_{n}"]["validation"]["score"]["mean"])
    chosen = models[n_layers]
    sim, bank_sim = similarity(chosen, val), bank_similarity(chosen, train, val)
    val_by_beta = {b: retrieval_metrics(qb_norm(sim, bank_sim, b), val.t2a) for b in QB_BETAS}
    beta = max(val_by_beta, key=lambda b: val_by_beta[b]["score"])
    epochs = int(statistics.median(best_epoch(m) for m in chosen))
    print(f"chosen on validation: {n_layers} text layers, QB-norm beta {beta}, {epochs} epochs")
    validated = evaluate_ensemble(chosen, train, test_audio, beta)

    # Free GPU memory: the larger training split needs its own token tensor.
    train.tokens_to("cpu")
    val.tokens_to("cpu")
    everything = musiccaps_split(features, "musiccaps_all", np.arange(len(features["mc_captions"])), device)
    refit_models = [train_with_text_encoder(TextTuning(n_layers=n_layers), everything, None, (train, test),
                                            load_text_encoder, seed, stop_after=epochs) for seed in SEEDS]
    refit = evaluate_ensemble(refit_models, train, test_audio, beta)
    for name, rows in (("validated ensemble", validated), ("final model (refit)", refit)):
        for r in rows:
            print(f"{name}, {r['audio']}, beta {r['qb_norm_beta']}: R@1 {r['R@1']:.4f} R@5 {r['R@5']:.4f} "
                  f"R@10 {r['R@10']:.4f} medR {r['medR']:.0f}")

    save_json({
        "results": results, "qb_norm_validation": val_by_beta,
        "chosen": {"text_layers": n_layers, "qb_norm_beta": beta, "epochs": epochs},
        "validated_ensemble": validated, "final_model": refit,
    }, args.output)


if __name__ == "__main__":
    main()
