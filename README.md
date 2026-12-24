# Machine Learning for Sound and Music

Five projects on machine learning for music audio, from hand-crafted descriptors to a joint text-audio model. They were developed in 2026 for the course *Machine Learning for Sound and Music*, taught by the Music Technology Group ([@MTG](https://github.com/MTG)) in the [Master in Sound and Music Computing](https://www.upf.edu/web/smc) at Universitat Pompeu Fabra, Barcelona. Two projects build on open tools of the group: [Essentia](https://essentia.upf.edu) descriptors in project 1 and the [OMAR-RQ](https://github.com/MTG/omar-rq) audio encoder in project 5.

Each folder is self-contained, with its own README, code and results.

![Waveform, mel-spectrogram and chroma of the same clip, with the projects that use each form](figures/front.png)

*Eight seconds of the song "Waterfall" by Barbara Leoni, from the MagnaTagATune dataset, in the three forms that the projects work with.*

## Projects

| Project | Approach | Metric | Reference | Result |
|:--|:--|:--|--:|--:|
| [**1. Genre from audio descriptors**](01-genre-classification/) | five classical models, nested cross-validation | accuracy, 10 folds | 0.640 | **0.857** |
| [**2. Genre from spectrograms**](02-cnn-genre-spectrograms/) | CNN from scratch, VGG16 and an ensemble | accuracy, 5 splits | 0.734 | **0.824** |
| [**3. Music autoencoder**](03-music-autoencoder/) | convolutional network on the waveform | MSE, lower is better | 0.00440 | **0.00284** |
| [**4. Music tagging**](04-transformer-tagging/) | transformer encoder, 50 tags | PR-AUC | 0.313 | **0.368** |
| [**5. Text-to-music retrieval**](05-text-to-music-retrieval/) | contrastive text-audio model | Recall@10 | 0.274 | **0.416** |

The reference is a decision tree in project 1, the best descriptor model in project 2, and the model of the course notebook in projects 3 to 5. All values are test results. Projects 1 and 2 use different data tables and protocols, so their accuracies are not directly comparable.

## Evaluation principles

- Hyperparameters are chosen on validation data or inside cross-validation folds. Where a test score was seen before the final model, the README of the project says so.
- When a song is cut into several excerpts, the excerpts stay on the same side of the split.
- Each project states how many random seeds, splits or folds support its numbers, and which experiments did not help.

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

The code is released under the [MIT License](LICENSE), which also covers the parts adapted from the course notebooks. Datasets and pretrained models keep their own licenses. In particular, the [OMAR-RQ](https://github.com/MTG/omar-rq) library used in project 5 is AGPL-3.0, and its model weights are CC BY-NC-SA 4.0 (non-commercial use).
