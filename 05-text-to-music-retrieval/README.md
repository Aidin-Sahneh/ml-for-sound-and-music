# Text-to-music retrieval

Given a sentence such as "a calm solo piano piece, slow and melancholic", the system ranks a collection of songs by how well they match it. The model follows the CLAP approach: audio and text are projected into a shared space with a contrastive loss. It is trained on MusicCaps and tested on Song Describer (746 captions, 547 songs). The project starts from the CLAP model of the [course notebook](https://github.com/MTG/machine_learning_for_sound_and_music_25) and improves it step by step.

![Model architecture](figures/architecture.svg)

## Result

| Model | Recall@1 | Recall@10 | Median rank |
|---|---|---|---|
| Course model, as published in the course notebook | 0.052 | 0.274 | 34 |
| Course model, my run (mean of 3 seeds) | 0.044 | 0.267 | 34 |
| **Final model** | **0.095** | **0.416** | **15** |

The correct song is among the first 10 of 547 for 42 % of the captions. A random ranking would reach 1.8 %.

## Method

**Data.** The balanced subset of MusicCaps (969 clips) is used for validation and the other 4,383 clips for training. Song Describer is used only for testing.

**Audio.** The 12 layers of a frozen [OMAR-RQ](https://huggingface.co/mtg-upf/clap_omarrq_mp_small_music) encoder are averaged over time and combined with learned weights.

**Text.** Captions are encoded with [all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2). Its last 4 layers are fine-tuned.

**Projection.** Each side has a residual MLP head with 512 output dimensions. The heads are trained with the symmetric InfoNCE loss and a learned temperature. Training uses random time crops and, for 30 % of the examples, the MusicCaps aspect list instead of the caption.

**Retrieval.** The similarity matrices of three seeds are averaged. Songs are embedded in full, in parts of 30 s. QB-norm (β = 20) lowers the score of songs that are close to most captions.

**Selection.** Layers, heads, hyperparameters, number of epochs, ensemble and β were chosen on MusicCaps validation, with the mean of Recall@1, 5 and 10 as the score. The use of whole songs cannot be validated on 10 s clips, so it was fixed in advance. After all choices, the model was trained again on all 5,352 MusicCaps clips. This was also decided before its test result was known.

## Experiments

![Recall@10 after each step](figures/recall_by_step.png)

Each step includes the previous ones. Error bars show the standard deviation over 3 seeds. The last three rows are single ensembles.

| Step | Validation score | Test Recall@1 | Test Recall@10 |
|---|---|---|---|
| Course model | 0.244 | 0.044 | 0.267 |
| Learned mix of 12 audio layers, learned temperature | 0.273 | 0.051 | 0.257 |
| Residual MLP heads | 0.343 | 0.059 | 0.327 |
| Time crops and aspect lists | 0.347 | 0.065 | 0.344 |
| Grid search | 0.366 | 0.066 | 0.349 |
| Last 2 text layers fine-tuned | 0.411 | 0.076 | 0.359 |
| Last 4 text layers fine-tuned | 0.428 | 0.082 | 0.372 |
| Ensemble of 3 seeds | 0.440 | 0.086 | 0.370 |
| Whole song and QB-norm | 0.462 (QB-norm only) | 0.099 | 0.425 |
| Final model: trained again on all of MusicCaps | none left | 0.095 | 0.416 |

### Findings

- **Fine-tuning the text encoder** gives the largest gain on validation after the MLP heads (0.366 to 0.428). The text encoder was trained on general sentences, while this OMAR-RQ checkpoint was already trained for text-audio matching.
- **Whole songs** matter at test time. Without any training, they raise Recall@10 of the validated ensemble from 0.370 to 0.401, and to 0.425 together with QB-norm.
- **Overfitting** limits the heads. With 4,383 training pairs, the first MLP models reached their best epoch after 4 or 5 of 100 epochs. Strong dropout and a short schedule helped.
- **The best single audio layer** on validation is layer 9, not layer 6 of the course model.

![Validation score of each audio layer](figures/audio_layers.png)

### What did not help

- A transformer over the audio tokens instead of the time average: validation score 0.326 against 0.347.
- QB-norm on the central 30 s of the songs: Recall@10 falls from 0.370 to 0.359, although it helps on validation.
- Training on 22 % more data: the final model is slightly below the validated ensemble (0.416 against 0.425). The difference is about the size of the variation between seeds.

## Limitations

- Song Describer is small, so differences of about 0.01 between models should not be interpreted.
- MusicCaps has 10 s clips and a different caption style, which limits what validation can predict about full songs.
- The audio encoder is frozen. Fine-tuning it would need much more GPU time.
- Trained weights are not published. OMAR-RQ weights are licensed for non-commercial use only.

## Usage

Python 3.10 or later and a GPU with 16 GB of memory are recommended. The datasets and encoders are downloaded from Hugging Face on the first run.

```bash
pip install -e .
python scripts/extract_features.py    # frozen features, stored in data/
python scripts/train_heads.py         # course model, audio layers, MLP heads, grid search
python scripts/train_final.py         # text fine-tuning, ensemble, final model
python scripts/make_figures.py        # figures from the tables in results/
```

On a Tesla T4, feature extraction took about 11 minutes and the training in `train_final.py` about 63 minutes.

The tests use synthetic data and need neither a GPU nor downloads:

```bash
pip install -e ".[test]"
pytest
```

**Origin of the numbers.** All results come from one complete run of the [notebook](notebooks/text_audio_clap.ipynb) on Kaggle ([public version](https://www.kaggle.com/code/aidinsahneh/text-audio-clap-on-song-describer-aidin-sahneh)). The package in `src/` is a reorganized version of that code. On synthetic data with the same seeds, both gave identical losses, similarities and metrics. The scripts have not been run on the full datasets, and a new run will differ slightly because GPU training is not fully deterministic.

## Files

| Path | Content |
|---|---|
| `src/clap_retrieval/` | features, splits, model, training, evaluation |
| `scripts/` | feature extraction, experiments, figures |
| `tests/` | tests on synthetic data |
| `results/` | result tables of the notebook run |
| `notebooks/` | executed notebook with the full report (audio players removed) |

## References

- B. Elizalde et al., "CLAP: Learning Audio Concepts From Natural Language Supervision", ICASSP 2023. [arXiv:2206.04769](https://arxiv.org/abs/2206.04769)
- P. Alonso-Jiménez et al., "OMAR-RQ: Open Music Audio Representation Model Trained with Multi-Feature Masked Token Prediction", ACM Multimedia 2025. [arXiv:2507.03482](https://arxiv.org/abs/2507.03482), [code](https://github.com/MTG/omar-rq)
- A. Agostinelli et al., "MusicLM: Generating Music From Text", 2023 (MusicCaps). [arXiv:2301.11325](https://arxiv.org/abs/2301.11325)
- I. Manco et al., "The Song Describer Dataset: a Corpus of Audio Captions for Music-and-Language Evaluation", 2023. [arXiv:2311.10057](https://arxiv.org/abs/2311.10057)
- S.-V. Bogolin et al., "Cross Modal Retrieval with Querybank Normalisation", CVPR 2022. [arXiv:2112.12777](https://arxiv.org/abs/2112.12777)
- Course notebook that provided the starting model: [MTG/machine_learning_for_sound_and_music_25](https://github.com/MTG/machine_learning_for_sound_and_music_25) (MIT License)
