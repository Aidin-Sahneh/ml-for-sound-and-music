# Machine Learning for Sound and Music

Five projects on machine learning for music audio, from hand-crafted descriptors to a joint text-audio model. They were developed for the course *Machine Learning for Sound and Music* of the Master in Sound and Music Computing, Universitat Pompeu Fabra (Barcelona), 2026.

Each folder is self-contained, with its own README, code and results.

## Projects

| # | Project | Task and data | Main result | Reference point |
|---|---|---|---|---|
| 1 | [Genre classification with audio descriptors](01-genre-classification/) | 10 genres, Essentia and GTZAN descriptors | accuracy 0.857 ± 0.041 (MLP, 10-fold) | decision tree: 0.52 to 0.64 across tables |
| 2 | [Genre classification with CNNs](02-cnn-genre-spectrograms/) | 10 genres, GTZAN mel-spectrograms | accuracy 0.810 (CNN from scratch), 0.870 (frozen CLAP features) | best descriptor model: 0.745 |
| 3 | [Music autoencoder](03-music-autoencoder/) | waveform reconstruction, MagnaTagATune | validation MSE 0.00266 | course model: 0.00411 |
| 4 | [Music tagging with a transformer](04-transformer-tagging/) | 50 tags, MagnaTagATune | ROC-AUC 0.897, PR-AUC 0.368 | course model: 0.867, 0.313 |
| 5 | [Text-to-music retrieval](05-text-to-music-retrieval/) | MusicCaps (training), Song Describer (test) | Recall@10 0.416, median rank 15 | course model: 0.274, 34 |

Accuracies of projects 1 and 2 come from different descriptor tables and protocols and are not directly comparable. The 0.745 of project 2 was measured on the same 200 test songs as its CNN.

## Evaluation principles

- Hyperparameters are chosen on validation data or inside cross-validation folds, not on test data.
- When a song is cut into several excerpts, the excerpts stay on the same side of the split.
- Each project states how many random seeds, splits or folds support its numbers, and which experiments did not help.

## Repository structure

```
ml-for-sound-and-music/
├── 01-genre-classification/
├── 02-cnn-genre-spectrograms/
├── 03-music-autoencoder/
├── 04-transformer-tagging/
└── 05-text-to-music-retrieval/
```

## Data

No audio or dataset files are stored in this repository. The public sources are:

| Dataset | Used in | Source |
|---|---|---|
| GTZAN (Kaggle version) | 1, 2 | [Kaggle](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification) |
| MagnaTagATune | 3, 4 | [City, University of London](https://mirg.city.ac.uk/codeapps/the-magnatagatune-dataset) |
| MusicCaps | 5 | [Hugging Face](https://huggingface.co/datasets/google/MusicCaps) |
| Song Describer | 5 | [GitHub](https://github.com/mulab-mir/song-describer-dataset) |

The Essentia descriptor table of project 1 was provided by the course and is not redistributed.

## Authors and acknowledgements

Aidin Sahneh. Project 1 is joint work with a classmate.

The course was taught by Rafael Ramirez, Dmitry Bogdanov and Pablo Alonso. The baselines of projects 3, 4 and 5 are adapted from the [course notebooks](https://github.com/MTG/machine_learning_for_sound_and_music_25) of the Music Technology Group (MIT License).

## License

The code is released under the [MIT License](LICENSE). Datasets and pretrained models keep their own licenses. In particular, the [OMAR-RQ](https://github.com/MTG/omar-rq) library used in project 5 is AGPL-3.0, and its model weights are CC BY-NC-SA 4.0 (non-commercial use).
