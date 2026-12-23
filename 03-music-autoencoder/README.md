# Music autoencoder

A convolutional autoencoder compresses one second of music to 512 values and reconstructs the waveform. It is trained on MagnaTagATune. The project starts from the autoencoder of the [course notebook](https://github.com/MTG/machine_learning_for_sound_and_music_25) and lowers its reconstruction error by 35 % without changing the size of the bottleneck.

![Architecture of the final model](figures/architecture.svg)

## Result

| Model | Parameters | Validation MSE | Test MSE | Test MR-STFT |
|---|---|---|---|---|
| Silence (reference) | | 0.06389 | 0.06596 | |
| Course model | 65.6 M | 0.00411 | 0.00440 | 1.815 |
| **Final model** | 33.1 M | **0.00266** | **0.00284** | **1.344** |

MSE is the mean squared error of the waveform, on crops scaled to a peak of 1. An output of pure silence gives the first row, so the final model leaves about 4 % of the signal energy as error. MR-STFT is a distance between spectrograms at three resolutions and is closer to what we hear. Lower is better for both.

![Spectrograms of three validation crops: original, course model and final model](figures/spectrograms.png)

*Three validation crops. Left: original. Center: course model ("baseline"). Right: final model.*

## Data

MagnaTagATune contains 25,863 music clips of about 29 s at 16 kHz.

| | Training | Validation | Test |
|---|---|---|---|
| Folders | 0 to b | c | d to f |
| Clips | 18,706 | 1,825 | 5,329 |
| Crops of 1 s | one random crop per clip and epoch | 5,475 fixed crops | 15,987 fixed crops |

This is the usual split of the dataset. Three training files could not be decoded.

**Long audio.** A 29 s input with the same compression would need a bottleneck of 14,848 values and fully connected layers with about 55 billion weights. The model therefore works on crops of 1 s, taken from the middle 3 s of each clip. A complete clip is reconstructed second by second.

## Method

**Compression.** Every model maps 16,000 samples to 512 values, 31.25 times fewer. This was a condition of the task and was never changed.

**Course model.** Three stages of convolution and max-pooling (8, 16 and 32 channels), a fully connected layer to the 512 values, and a decoder with max-unpooling.

**Final model.** It keeps the three pooling stages and adds:

- a residual block in every stage of the encoder and the decoder
- two strided convolutions that shorten the signal from 2,000 to 500 steps before the bottleneck, mirrored in the decoder
- BatchNorm in the decoder

It has 30 convolution layers instead of 6, but half of the parameters, because the fully connected layers are smaller.

**Training.** Adam, batches of 32, in two stages of 10 epochs, both with a cosine learning rate schedule:

1. MSE loss, learning rate 1e-3
2. MSE + 0.001 x MR-STFT loss, learning rate 5e-4, BatchNorm statistics frozen

**Selection.** For every model, the epoch with the lowest validation MSE is kept. The final model is the one with the lowest validation MSE.

## Experiments

![Validation MSE of the models](figures/model_comparison.png)

| Model | Epochs | Validation MSE | Change | Validation MR-STFT | Test MSE |
|---|---|---|---|---|---|
| Course model | 10 | 0.00411 | | 1.863 | 0.00440 |
| Cosine schedule | 10 | 0.00371 | -9.8 % | 1.839 | 0.00403 |
| Cosine, MR-STFT weight 0.001 | 10 | 0.00372 | -9.7 % | 1.570 | 0.00401 |
| Cosine, MR-STFT weight 0.01 | 10 | 0.00457 | +11.1 % | 1.405 | 0.00480 |
| Cosine, MR-STFT weight 0.001 | 20 | 0.00390 | -5.3 % | 1.547 | 0.00421 |
| Deeper model, cosine | 10 | 0.00347 | -15.7 % | 1.761 | 0.00366 |
| Deeper, BatchNorm frozen from epoch 6 | 10 | 0.00545 | +32.4 % | 1.911 | 0.00574 |
| Deeper, second stage | 10 + 10 | 0.00290 | -29.6 % | 1.385 | 0.00311 |
| **Deeper, second stage, frozen BatchNorm (final)** | 10 + 10 | **0.00266** | **-35.4 %** | **1.353** | **0.00284** |

The change is relative to the course model and was computed before rounding.

### Findings

- **The second training stage** gives the largest gain. It lowers the validation MSE of the deeper model from 0.00347 to 0.00266.
- **The deeper model** is better with half of the parameters. Training the course model for 20 epochs did not close the gap (0.00390).
- **The cosine schedule** is the cheapest improvement, about 10 % with no extra training time.
- **The MR-STFT loss** needs a small weight. With 0.001, the MSE stays the same and the spectral distance falls from 1.84 to 1.57. With 0.01, the MSE becomes worse than that of the course model.
- **Freezing BatchNorm** depends on the moment. In the middle of the first stage it failed: the validation MSE jumped from 0.00545 to 0.01041 and did not recover. In the second stage, with trained weights and a lower learning rate, training was smoother and the result slightly better.

### What passes around the bottleneck

Max-unpooling needs the positions of the maxima found by the encoder. These are 192,000 binary choices per second of audio, and they reach the decoder without passing through the 512 values.

To measure their effect, the course model was also trained with simple upsampling and no positions. Its validation MSE is 0.02627, which is 6.4 times higher. Much of the waveform detail therefore travels around the bottleneck, and the rate of 31.25 describes only the 512 values. The final model uses exactly the same number of positions as the course model, so the comparison is fair. A real codec would have to transmit them too.

## Limitations

- Each configuration was trained once. GPU training is not fully deterministic: in an earlier run with the same seed, the deeper model reached 0.00377 instead of 0.00347. Differences of a few percent should not be interpreted.
- The final model was trained for 20 epochs in total and the course model for 10. The 20-epoch run of the course model used the cosine schedule and the MR-STFT loss, but the second stage was not tried on it.
- The high frequencies of the reconstructions are still noisy. MSE is dominated by the low frequencies, where music has most of its energy.
- Each second is coded independently, so small jumps can appear at the borders of a long reconstruction.

Possible next steps are several seeds, overlapping windows for long audio, and a decoder that uses only the bottleneck.

## Usage

The project is one [notebook](notebooks/autoencoder_mtat.ipynb) that installs its dependencies, downloads the dataset, trains the 10 models and prints all results. The [shared version on Google Colab](https://colab.research.google.com/drive/1zbEOT4ocTaurhM9NMUvBM2pwB5gi5omJ?usp=sharing) has the same results and audio examples. A full run takes about 95 minutes on a Tesla T4. With the environment variable `QUICK_RUN=1`, it runs one epoch on a small subset as a test.

`python make_figures.py` draws the model comparison again from `results/models.csv`.

## Files

| Path | Content |
|---|---|
| `notebooks/autoencoder_mtat.ipynb` | code, outputs and report (text edited for this repository, audio players removed) |
| `results/models.csv` | parameters, scores and training time of the 10 models |
| `results/training_log.csv` | loss and validation scores of every epoch |
| `results/silence_reference.csv` | error of a silent output, equal to the mean square of the evaluation crops |
| `make_figures.py` | figure of the model comparison |

## References

- E. Law et al., "Evaluation of Algorithms Using Games: The Case of Music Tagging", ISMIR 2009 ([MagnaTagATune](https://mirg.city.ac.uk/codeapps/the-magnatagatune-dataset))
- R. Yamamoto et al., "Parallel WaveGAN", ICASSP 2020, for the multi-resolution STFT loss. [arXiv:1910.11480](https://arxiv.org/abs/1910.11480)
- C. Steinmetz and J. Reiss, "auraloss: Audio-focused loss functions in PyTorch", 2020 ([code](https://github.com/csteinmetz1/auraloss))
- Course notebook with the first autoencoder: [MTG/machine_learning_for_sound_and_music_25](https://github.com/MTG/machine_learning_for_sound_and_music_25) (MIT License)
