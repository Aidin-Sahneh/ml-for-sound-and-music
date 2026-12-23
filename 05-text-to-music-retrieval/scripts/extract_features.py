"""Compute the frozen audio and text features of MusicCaps and Song Describer.

The datasets and models are downloaded from Hugging Face on the first run. The result is one file
that the training scripts read, so the audio encoder runs only once.
"""

import argparse
from pathlib import Path

import omar_rq
import torch
from datasets import Audio, load_dataset
from sentence_transformers import SentenceTransformer
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from clap_retrieval.config import AUDIO_MODEL, TEXT_MODEL
from clap_retrieval.features import AudioFeatures, aspects_to_text, text_features


def unique_tracks(dataset, audio_column, id_column):
    """One row per track. Song Describer has several captions for some tracks."""
    first = {}
    for row, track in enumerate(dataset[id_column]):
        first.setdefault(track, row)
    return dataset.select(list(first.values())).select_columns([audio_column, id_column])


def iterate_audio(tracks, audio_column, id_column, description):
    loader = DataLoader(tracks, batch_size=None, num_workers=2)
    for item in tqdm(loader, total=len(tracks), desc=description):
        track = item[id_column]
        track = track.item() if torch.is_tensor(track) else track
        yield track, item[audio_column]["array"], int(item[audio_column]["sampling_rate"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("data/features.pt"))
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    audio = AudioFeatures(omar_rq.get_model(model_id=AUDIO_MODEL, device=device).eval(), device)
    text_encoder = SentenceTransformer(TEXT_MODEL, device=device).eval()
    features = {}

    musiccaps = load_dataset("CLAPv2/MusicCaps")["train"]
    ids, means, tokens = [], [], []
    for track, array, rate in iterate_audio(unique_tracks(musiccaps, "audio", "index"), "audio", "index",
                                            "MusicCaps"):
        mean, tok = audio.excerpt(array, rate)
        ids.append(track)
        means.append(mean)
        tokens.append(tok)
    if ids != list(musiccaps["index"]):
        raise ValueError("MusicCaps clip ids are expected to be unique")
    aspects = [aspects_to_text(a) for a in musiccaps["aspect_list"]]
    features.update(
        mc_mean=torch.stack(means), mc_tok=tokens,
        mc_captions=list(musiccaps["caption"]), mc_text=text_features(text_encoder, musiccaps["caption"], device),
        mc_aspect_texts=aspects, mc_aspect=text_features(text_encoder, aspects, device),
        mc_val_mask=[str(v) == "True" for v in musiccaps["is_balanced_subset"]],
    )

    describer = load_dataset("renumics/song-describer-dataset")["train"]
    describer = describer.select([i for i, valid in enumerate(describer["is_valid_subset"]) if valid])
    describer = describer.cast_column("path", Audio())  # native sample rate, resampled on the GPU
    ids, means, full_means, tokens = [], [], [], []
    for track, array, rate in iterate_audio(unique_tracks(describer, "path", "track_id"), "path", "track_id",
                                            "Song Describer"):
        mean, tok = audio.excerpt(array, rate)
        ids.append(track)
        means.append(mean)
        tokens.append(tok)
        full_means.append(audio.whole_track(array, rate))
    row_of_track = {track: row for row, track in enumerate(ids)}
    features.update(
        sd_ids=ids, sd_mean=torch.stack(means), sd_mean_full=torch.stack(full_means), sd_tok=tokens,
        sd_captions=list(describer["caption"]), sd_text=text_features(text_encoder, describer["caption"], device),
        sd_t2a=torch.tensor([row_of_track[track] for track in describer["track_id"]]),
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(features, args.output)
    print(f"MusicCaps: {len(features['mc_captions'])} clips. Song Describer: {len(ids)} tracks, "
          f"{len(features['sd_captions'])} captions. Saved to {args.output}")


if __name__ == "__main__":
    main()
