# Music tagging with a transformer

A transformer encoder listens to a music clip, represented as a mel-spectrogram, and predicts which of 50 tags describe it: instruments, genres, moods, tempo and vocals. The model is trained from scratch on MagnaTagATune and evaluated with ROC-AUC and PR-AUC. The project starts from the transformer of the [course notebook](https://github.com/MTG/machine_learning_for_sound_and_music_25), adapts it from genre classification to tagging, and improves it step by step.

![Architecture of the final model](figures/architecture.svg)

## Result

| Model | Parameters | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|
| Chance level | | 0.500 | 0.053 |
| Course transformer | 78,580 | 0.867 | 0.313 |
| Course CNN | 30,706 | 0.876 | 0.334 |
| **Final transformer** | 2,736,436 | **0.897** | **0.368** |

Both metrics are computed for each tag over the whole test set and then averaged over the 50 tags. PR-AUC is the stricter one: its chance level is the frequency of the tag, and most tags are rare.

## Data

MagnaTagATune contains 25,863 clips of about 29 s from 5,405 songs. The labels were collected with an online game, TagATune.

| | Training | Validation | Test |
|---|---|---|---|
| Folders | 0 to b | c | d to f |
| Clips | 18,706 | 1,825 | 5,329 |

- This is the usual split of the dataset. No song appears in two parts. Three training files could not be decoded.
- The 50 most frequent of the 188 tags are used. A clip has 2.7 of them on average, and 4,752 clips have none.
- The tags are unbalanced, from "guitar" (19 % of the clips) to tags below 2 %.

## Method

**Input.** Log mel-spectrograms with 64 bands (16 kHz audio, window of 1,024 samples, hop of 512). The spectrograms of the whole dataset are computed once and stored in half precision. They take about 3 GB and stay in GPU memory, so training does not wait for audio decoding.

**Crops.** Each epoch uses one random 3 s crop of every training clip. For validation and test, a clip is cut into 9 consecutive windows of 3 s, and the tag probabilities of the windows are averaged. The scores are therefore deterministic and cover 27 of the 29 s.

**Final model.** A convolution cuts the spectrogram into patches of 8 x 8 with a stride of 4, which gives 408 tokens. One learned table for frequency and one for time add the position of each patch. Six transformer blocks (192 dimensions, 6 heads) process the tokens. Their average goes through two linear layers and a sigmoid for each tag.

**Training.** Binary cross-entropy, AdamW with a learning rate of 5e-4 and weight decay of 0.05, two epochs of warm-up, cosine decay, batches of 64, 40 epochs. The small models and the CNN use a constant learning rate of 1e-3, batches of 32 and 30 epochs. All models are trained with mixed precision and gradient clipping.

**Selection.** For every model, the epoch with the best validation PR-AUC is kept. The final model is the one with the best validation PR-AUC. Test scores were not used for any decision.

## Experiments

![Test PR-AUC of the 12 models](figures/model_comparison.png)

| Model | Validation PR-AUC | Test ROC-AUC | Test PR-AUC | Training time |
|---|---|---|---|---|
| Small transformer, no positions | 0.320 | 0.866 | 0.307 | 3 min |
| Sinusoidal positions | 0.331 | 0.868 | 0.318 | 3 min |
| Learned positions | 0.346 | 0.876 | 0.323 | 3 min |
| Learned positions, CLS token | 0.343 | 0.878 | 0.324 | 3 min |
| Learned positions, patch overlap | 0.357 | 0.887 | 0.343 | 4 min |
| Large transformer | 0.371 | 0.891 | 0.350 | 9 min |
| Large, patchout | 0.359 | 0.890 | 0.347 | 7 min |
| Large, patchout, mixup | 0.348 | 0.889 | 0.344 | 7 min |
| Large, patchout, mixup, 10 s input | 0.354 | 0.890 | 0.354 | 17 min |
| **Large, patch overlap (final)** | **0.382** | **0.897** | **0.368** | 37 min |

The small transformers have 2 blocks, 64 dimensions and about 80,000 parameters. The large ones have 6 blocks, 192 dimensions and 2.7 million parameters.

### Findings

- **Patch overlap** gives the best model of each size. The number of tokens grows from 108 to 408, so the model sees finer detail. The price is time: training the large model takes four times as long.
- **Learned positions** work better than the sinusoidal encoding (validation PR-AUC 0.346 against 0.331).
- **Size** helps more than regularization. The validation loss of the large model did not start to rise in 40 epochs, so it was not overfitting. Patchout and mixup did not improve it within the same number of epochs.
- **The CNN is a strong reference.** With 30,706 parameters it has a higher PR-AUC than all small transformers without overlap. The transformer is clearly better only when it is larger or uses overlapped patches.

### Results by tag

![PR-AUC and ROC-AUC of the final model for each tag](figures/per_tag.png)

- Tags with a clear sound are the easiest: rock (PR-AUC 0.81), opera (0.77), piano (0.76), harpsichord (0.76) and techno (0.73).
- "No voice", "no vocal" and "no vocals" mean the same but are among the four most difficult tags. The players used them inconsistently: 439 test clips have at least one of them, and only 98 have more than one.
- "Cello" shows why both metrics are needed. Its ROC-AUC is about 0.95, but its PR-AUC is only 0.15, because just 20 test clips have the tag.

## Reproducibility

The notebook was run twice in full with the same seed. Nine of the 12 models gave identical scores. The final model was selected again in the second run, with a test ROC-AUC of 0.896 and a PR-AUC of 0.367. Both runs are in [`results/models.csv`](results/models.csv).

## Limitations

- Only one seed was used. Validation PR-AUC changes by about 0.01 from one epoch to the next, so small differences between models should not be interpreted.
- About 62 % of the test clips are by artists that also appear in training. Scores for new artists could be lower.
- The labels are incomplete. A missing tag does not always mean that it does not fit the clip.

Possible next steps are several seeds, merging tags with the same meaning, and starting from a model pretrained on more music.

## Usage

The project is one [notebook](notebooks/transformer_mtat.ipynb) that installs its dependencies, downloads the dataset, trains the 12 models and prints all results. A [public version on Kaggle](https://www.kaggle.com/code/aidinsahneh/transformer-mtat-aidin-sahneh?scriptVersionId=382018924) has the same results and audio examples. It runs on Kaggle or Google Colab. A full run takes about 1 h 40 min on a Tesla T4. With the environment variable `QUICK_RUN=1`, it runs one epoch on a small subset as a test.

`python make_figures.py` draws the model comparison again from `results/models.csv`.

## Files

| Path | Content |
|---|---|
| `notebooks/transformer_mtat.ipynb` | code, outputs and report (text and model labels edited for this repository, audio players removed) |
| `results/models.csv` | parameters, scores and training time of the 12 models, both runs |
| `results/training_log.csv` | losses and validation scores, first epoch and every fifth epoch |
| `make_figures.py` | figure of the model comparison |

## References

- E. Law et al., "Evaluation of Algorithms Using Games: The Case of Music Tagging", ISMIR 2009 ([MagnaTagATune](https://mirg.city.ac.uk/codeapps/the-magnatagatune-dataset))
- Y. Gong et al., "AST: Audio Spectrogram Transformer", Interspeech 2021. [arXiv:2104.01778](https://arxiv.org/abs/2104.01778)
- K. Koutini et al., "Efficient Training of Audio Transformers with Patchout", Interspeech 2022. [arXiv:2110.05069](https://arxiv.org/abs/2110.05069)
- P. Alonso-Jiménez et al., "Efficient Supervised Training of Audio Transformers for Music Representation Learning", ISMIR 2023. [arXiv:2309.16418](https://arxiv.org/abs/2309.16418)
- Course notebook with the first transformer and the CNN: [MTG/machine_learning_for_sound_and_music_25](https://github.com/MTG/machine_learning_for_sound_and_music_25) (MIT License)
