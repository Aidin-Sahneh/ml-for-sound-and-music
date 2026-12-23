# Genre classification with CNNs

A CNN trained from scratch and a fine-tuned VGG16 on GTZAN mel-spectrograms, compared with descriptor models and with a frozen pretrained audio model.

## Result

| Model | Test accuracy (200 songs) | Mean of 5 splits |
|---|---|---|
| Frozen CLAP features + logistic regression | 0.870 | not measured |
| Ensemble: CNN + VGG16 + MLP | 0.860 | 0.824 ± 0.015 |
| VGG16, fine-tuned | 0.815 | 0.763 ± 0.026 |
| CNN from scratch | 0.810 | 0.765 ± 0.021 |
| MLP on descriptors | 0.745 | 0.734 ± 0.036 |

The notebook is already online: [public version on Kaggle](https://www.kaggle.com/code/aidinshn/machine-learning-lab-2-aidin-sahneh). Code, notebook and full results will be added to this folder.
