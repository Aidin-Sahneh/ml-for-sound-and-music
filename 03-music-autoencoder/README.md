# Music autoencoder

A convolutional autoencoder for music waveforms, trained on MagnaTagATune. The goal is a lower reconstruction error at an unchanged bottleneck size (16,000 samples to 512 values).

## Result

| Model | Validation MSE | Test MSE |
|---|---|---|
| Course model | 0.00411 | 0.00440 |
| Deeper model, two training stages | 0.00266 | 0.00284 |

The decoder also receives the max-pooling indices of the encoder, so the bottleneck is not the only path for information. Each configuration was trained once.

The notebook is already online: [shared version on Google Colab](https://colab.research.google.com/drive/1zbEOT4ocTaurhM9NMUvBM2pwB5gi5omJ?usp=sharing), with audio examples. Code, notebook and full results will be added to this folder.
