# Genre classification with CNNs

A CNN trained from scratch and a fine-tuned VGG16 predict the genre of a song from its mel-spectrogram. They are compared, on the same test songs, with the descriptor models of [project 1](../01-genre-classification/) and with a frozen pretrained audio model (CLAP). The project was an assignment of the course and also answers ten research questions about the comparison.

![The compared approaches](figures/approaches.svg)

## Result

| Model | Input | Test accuracy, 200 songs | Mean of 5 splits |
|---|---|---|---|
| Frozen CLAP features + logistic regression | waveform | **0.870** | not measured |
| Ensemble: CNN + VGG16 + MLP | spectrogram, descriptors | 0.860 | **0.824 ± 0.015** |
| VGG16, fine-tuned | spectrogram | 0.815 | 0.763 ± 0.026 |
| CNN from scratch | spectrogram | 0.810 | 0.765 ± 0.021 |
| MLP, best descriptor model | descriptors | 0.745 | 0.734 ± 0.036 |

The first column of scores uses one split (seed 42). The second one repeats the training on five random splits and is the more reliable number. With 10 genres of about the same size, chance is 0.10.

![Test accuracy on five random splits](figures/five_splits.png)

*Small dots: the five splits. Large dots: their mean.*

## Data

The data is the [Kaggle version of GTZAN](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification): 10 genres with 100 songs of 30 s each. One jazz song has no spectrogram, so 999 songs are used.

| Part | Songs | Use |
|---|---|---|
| Training | 639 | training during the search for a configuration |
| Validation | 160 | choice of the configuration |
| Test | 200 | final evaluation |

The split is stratified by genre. For the final models, training and validation songs are joined (799 songs).

The spectrogram images are cropped to the plot area and resized to 128 × 192 (frequency × time) with three colour channels. The descriptors are the 57 values per song of `features_30_sec.csv`.

## Method

**CNN from scratch.** Four blocks of 3 × 3 convolution, BatchNorm, ReLU and 2 × 2 max-pooling with 32, 64, 128 and 256 filters. Global average pooling, dropout of 0.3 and a linear layer follow. The model has 391,946 parameters and is trained for 30 epochs with Adam and a cosine learning rate schedule that starts at 1e-3.

**VGG16.** The convolutional part is pretrained on ImageNet and gets a new classifier. All 14.7 million parameters are fine-tuned for 10 epochs, with a cosine schedule from 1e-4.

**CLAP.** The audio encoder of `laion/clap-htsat-unfused` is not trained. Each song is cut into three parts of 10 s, their embeddings of 512 values are averaged, and logistic regression predicts the genre.

**Descriptor models.** The five models of project 1 with a Yeo-Johnson transform fitted on the training songs.

**Ensemble.** The mean of the predicted probabilities, with equal weights.

## Experiments

### Finding a stable training procedure

| | First procedure | Final procedure |
|---|---|---|
| Learning rate | constant | cosine schedule |
| Weights kept | best validation epoch | last epoch |
| Selected CNN | 3 blocks, 32 base filters | 4 blocks, 32 base filters |
| Validation accuracy | 0.706 | 0.806 |
| Test accuracy | 0.600 | 0.810 |

With a constant learning rate, the accuracy changed strongly from epoch to epoch, and the best epoch on 160 songs was partly luck. The schedule removes the need to pick an epoch.

### Model size and amount of data

![Accuracy against model size and against the number of training songs](figures/size_and_data.png)

*Left: nine CNN configurations, trained on 799 songs. Right: means of three random subsets, with one standard deviation. The points at 799 songs are single runs.*

- **Size.** Up to three blocks, training and test accuracy are close. With four blocks the network starts to overfit, but the test accuracy still improves until 0.39 million parameters. Four times more parameters bring no gain.
- **Data.** The CNN is 5 to 7 points better than the MLP at every size, even with 79 songs. Neither curve has flattened, so more songs would probably help both.

### Shape of the first filters

| First layer | Test accuracy, 3 seeds |
|---|---|
| Square, 3 × 3 | **0.802 ± 0.012** |
| Tall and wide filters in parallel | 0.775 ± 0.010 |
| Tall, 31 × 1 (frequency) | 0.755 ± 0.010 |
| Wide, 1 × 31 (time) | 0.753 ± 0.016 |

Long filters along one axis were proposed for music by Pons et al. In this network, where only the first layer was changed, square filters work best.

### Which errors do the models make?

![Confusion matrices of the CNN, the MLP and the CLAP features](figures/confusion_matrices.png)

*Test songs of seed 42, 20 per genre. The colour scale ends at 10 songs.*

- **Different inputs give different errors.** The CNN and the MLP share 35 % of their errors: 23 songs are missed by both, out of 66 missed by at least one. The MLP and logistic regression, which use the same descriptors, share 56 %.
- **The ensemble uses this.** CNN + VGG16 + MLP is better than the CNN on all five splits, by 5.9 points on average.
- **Rock is the hardest genre** for the CNN and for CLAP. Country and rock are confused by all models, as in project 1.
- **13 of the 200 songs** are missed by the CNN, VGG16, the MLP, logistic regression and the random forest together.

### Frozen features or fine-tuning?

| Pretrained model | Frozen + logistic regression | Fine-tuned |
|---|---|---|
| VGG16, trained on photos | 0.615 | 0.815 |
| CLAP, trained on audio | 0.870 | not tested |

Features learned from photos need adaptation to spectrograms. Features learned from audio work without it.

### Cost

| Model | Training | Prediction of 200 songs | Size |
|---|---|---|---|
| VGG16, fine-tuned | 166 s on a GPU | 1,185 ms | 56 MB |
| CNN from scratch | 54 s on a GPU | 130 ms | 1.5 MB |
| MLP | 2.5 s on a CPU | 4.5 ms | 0.2 MB |

VGG16 costs three times the training of the CNN and is not better. The MLP is about 3 points below the CNN and much cheaper. Extracting the CLAP features of all 999 songs took 256 s on the GPU. The computation of spectrograms and descriptors is not included, because both come with the dataset.

## Limitations

- **One split is not enough.** On seed 42 the CNN reaches 0.810, but its mean over five splits is 0.765. A second run on the same split gave 0.800, so repeated training also changes the result a little. CLAP and the frozen VGG16 were measured only on seed 42.
- **Small test set.** One song is half a point of accuracy. On seed 42, neither the CNN against the MLP (p = 0.066) nor the ensemble against the CNN (p = 0.064) is significant in a McNemar test. The five splits share songs, so they are not independent tests.
- **The test set was seen once before the final model.** The training procedure was changed after the first test score of 0.600. The configuration was then chosen again on the validation songs only.
- **The configuration of the CNN** was chosen with songs that appear in the test sets of the other four splits. This can make their scores slightly optimistic.
- **Copied songs.** GTZAN contains repeated recordings. According to the descriptors, 1 to 9 of the 200 test songs of each split have an exact copy in the training part (5 for seed 42). The split is not grouped by artist either.
- **CLAP** was pretrained on a very large audio collection. It may contain recordings of GTZAN.

Possible next steps are CLAP on several splits, a split grouped by artist, and a fine-tuned audio model.

## Usage

The project is one [notebook](notebooks/genre_cnn.ipynb), written for Kaggle with a GPU (Tesla T4). The [public version on Kaggle](https://www.kaggle.com/code/aidinshn/machine-learning-lab-2-aidin-sahneh) has the dataset attached and can be copied and run there. In another environment, set `ROOT` in the second code cell to the folder that contains the dataset.

`python make_figures.py` draws the result figures again from the files in `results/`.

## Files

| Path | Content |
|---|---|
| `notebooks/genre_cnn.ipynb` | code, outputs and answers to the ten research questions (text edited for this repository, download messages removed) |
| `results/test_set.csv` | accuracy, parameters, time and size of all models on the 200 test songs |
| `results/splits.csv` | accuracy of ten models on five random splits |
| `results/configurations.csv` | CNN configurations with both training procedures |
| `results/learning_curves.csv` | accuracy with 10, 25, 50 and 100 % of the training songs |
| `results/kernel_shapes.csv` | shapes of the first filters |
| `results/error_overlap.csv` | shared errors and McNemar tests for pairs of models |
| `results/confusion_matrices.csv` | confusion matrices of four models |
| `make_figures.py` | result figures |

Standard deviations in this project are sample standard deviations (n - 1).

## References

- G. Tzanetakis and P. Cook, "Musical Genre Classification of Audio Signals", IEEE Transactions on Speech and Audio Processing, 2002, for the GTZAN dataset
- B. Sturm, "The GTZAN dataset: Its contents, its faults, their effects on evaluation, and its future use", 2013. [arXiv:1306.1461](https://arxiv.org/abs/1306.1461)
- K. Simonyan and A. Zisserman, "Very Deep Convolutional Networks for Large-Scale Image Recognition", ICLR 2015, for VGG16. [arXiv:1409.1556](https://arxiv.org/abs/1409.1556)
- J. Pons, T. Lidy and X. Serra, "Experimenting with Musically Motivated Convolutional Neural Networks", CBMI 2016
- Y. Wu et al., "Large-scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation", ICASSP 2023, for CLAP. [arXiv:2211.06687](https://arxiv.org/abs/2211.06687)
