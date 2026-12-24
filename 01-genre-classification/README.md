# Genre classification with audio descriptors

Five classical models predict the genre of a song from audio descriptors. They are compared on three descriptor tables with the same 10-fold cross-validation, in which every preprocessing choice is made without seeing the test fold. The project was the first assignment of the course and is joint work with a classmate.

![Nested cross-validation](figures/protocol.svg)

## Result

| Table | Best model | Accuracy |
|---|---|---|
| Essentia descriptors, 993 songs | MLP | **0.857 ± 0.041** |
| GTZAN descriptors, 30 s | MLP | **0.739 ± 0.058** |
| GTZAN descriptors, 3 s, folds grouped by song | MLP | **0.712 ± 0.031** |

Values are the mean and standard deviation of the 10 test folds. With 10 genres of about the same size, chance is 0.10.

![Accuracy of the five models on the three tables](figures/model_comparison.png)

*Accuracy with nested preprocessing selection. The lines show one standard deviation of the 10 folds.*

## Data

| Table | Rows | Descriptors | Content |
|---|---|---|---|
| Essentia | 993 songs | 238 (235 numeric, 3 categorical) | spectral, rhythm, tonal and high-level descriptors, already standardised |
| GTZAN, 30 s | 1,000 songs | 57 | means and variances of MFCC, chroma and spectral features, tempo |
| GTZAN, 3 s | 9,990 excerpts of the same 1,000 songs | the same 57 | about ten excerpts per song |

All tables have the same 10 genres with 100 songs each, except classical with 93 songs in the Essentia table. Two constant columns of that table were removed.

The Essentia table was provided by the course and is not redistributed. The GTZAN tables are in the [Kaggle version of GTZAN](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification).

## Method

**Models.** Logistic regression, k-NN with 5 neighbours, a decision tree of depth 10, a random forest of 100 trees, and an MLP with one hidden layer of 100 units (scikit-learn).

**Preprocessing options.** An analysis of the descriptors, made without any model score, led to six options:

| Observation (Essentia table) | Option |
|---|---|
| reference | standard scaling |
| 171 of 235 numeric descriptors have an absolute skewness above 1 | Yeo-Johnson transform |
| up to 33 % outliers in one descriptor | robust scaling |
| 38 descriptors are redundant at a correlation of 0.90 | removal of correlated descriptors |
| half of the total ANOVA F-score is in about 55 descriptors | 50 best descriptors (15 for GTZAN) |
| 95 % of the variance is in 79 components | PCA |

**Evaluation.** 10 stratified folds. Inside the training folds, a second cross-validation with 3 folds selects one of the six options, and the test fold gives the score of the complete procedure. The MLP chooses between three options only (standard, Yeo-Johnson, best descriptors) because it is slow to train.

**Excerpts of 3 s.** All excerpts of a song stay in the same fold, in both cross-validations.

## Experiments

### Preprocessing and tuning, Essentia table

| Model | Standard scaling | Selected preprocessing | Tuned hyperparameters | Most selected option |
|---|---|---|---|---|
| MLP | 0.848 ± 0.030 | **0.857 ± 0.041** | 0.849 ± 0.030 | Yeo-Johnson, 10 of 10 folds |
| Logistic regression | 0.832 ± 0.043 | 0.848 ± 0.032 | 0.844 ± 0.039 | Yeo-Johnson, 9 of 10 |
| Random forest | 0.798 ± 0.051 | 0.794 ± 0.049 | | standard, 6 of 10 |
| k-NN | 0.730 ± 0.047 | 0.756 ± 0.042 | | Yeo-Johnson, 10 of 10 |
| Decision tree | 0.640 ± 0.039 | 0.620 ± 0.038 | | correlation, 4 of 10 |

Tuning was done in an inner cross-validation too, with standard scaling: regularisation strength and L1 or L2 penalty for logistic regression, layer sizes and weight decay for the MLP.

- **The Yeo-Johnson transform** is the most useful option. It adds 2.6 points to k-NN and 1.5 points to logistic regression. On the GTZAN tables, preprocessing changes the accuracy by about 1 point or less.
- **Robust scaling** is harmful for k-NN, which falls from 0.730 to 0.620.
- **Fewer descriptors** do not help the linear model: with the 50 best ones it falls to 0.766. k-NN has a flat optimum at about 100 descriptors (0.749).
- **A simple model is nearly as good.** Logistic regression is within 1 point of the MLP on this table.

### Overfitting

The MLP and the random forest fit the training folds almost perfectly (accuracy above 0.99 on all tables). The difference between training and test accuracy is 0.14 for the best model and 0.32 for the decision tree. Selecting the preprocessing reduces this difference only slightly, from 0.166 to 0.151 for logistic regression.

### Why the excerpts are grouped by song

![Accuracy on 3 s excerpts with and without grouping by song](figures/leakage.png)

If the folds ignore the song, excerpts of one song are in training and test at the same time. The accuracy of k-NN then rises from 0.683 to 0.905, because it finds other excerpts of the same song. This measures song recognition, not genre recognition, and the ranking of the models changes too. Only the grouped values are reported as results.

With grouped folds, 3 s are almost enough: the MLP loses 2.7 points and the random forest 1.4 points compared with 30 s.

### Errors

<img src="figures/confusion_matrix.png" width="520" alt="Confusion matrix of the best model">

*MLP with selected preprocessing, Essentia table, predictions of the 10 test folds. The colour scale ends at 20 songs.*

- **Best and worst genres.** Metal and classical are the easiest (F1 0.94 and 0.93), rock is the hardest (0.75). Rock is confused with several genres, mostly with disco.
- **Average of the five models.** Country and rock are the most confused pair, with 24 songs per model, almost twice as many as the next pair (pop and reggae, 13).
- **Songs that no model can classify.** 56 of the 993 songs (5.6 %) are missed by all five models with standard scaling. Logistic regression and the MLP make the most similar errors: 59 % of the songs missed by at least one of them are missed by both.

## Limitations

- The best model is the highest of 17 configurations on the Essentia table, chosen with the same 10 folds. Its score is therefore slightly optimistic, and the differences between the first models are smaller than the spread of the folds. No significance test was made.
- The Essentia and GTZAN tables differ in the descriptors and in the number of songs, so the difference between 0.857 and 0.739 cannot be assigned to one cause.
- In the Essentia table, 14 songs have exactly the same descriptors as another song, eight of them in metal. The GTZAN table for 30 s shows the same number. One copy can be in the training folds while the other one is tested. Without these copies, the best model reaches 0.840 ± 0.037 instead of 0.857 ± 0.041. The folds are then different too, so not all of this change comes from the copies.
- The folds are grouped by song but not by artist, and GTZAN contains several songs of the same artist.
- Some logistic regression and MLP runs reached the limit of 1,000 iterations before convergence.

Possible next steps are folds grouped by artist, a paired test between the best models, and more than one seed.

## Usage

```
pip install numpy pandas scipy scikit-learn matplotlib jupyter
```

1. Copy `features_30_sec.csv` and `features_3_sec.csv` from the Kaggle version of GTZAN into a folder `data/` next to this README. `GenreAll.csv` is the Essentia table of the course.
2. Open the notebooks from the folder `notebooks/` and run them from top to bottom.

Without the Essentia table, the GTZAN part still works: in `genre_classification.ipynb`, run the first two code cells and then the cells from "Task 2" to research question A.

The main notebook takes about 45 minutes on a laptop with three parallel processes. The environment variable `GENRE_LAB_JOBS` sets this number. Tested with Python 3.12, scikit-learn 1.9.1, NumPy 2.5 and pandas 3.1.

The saved outputs come from the original run. A new complete run with this code gives the same ranking of the models in every experiment, with mean accuracies within 0.006 of the saved ones.

`python make_figures.py` draws the three result figures again from the files in `results/`.

## Files

| Path | Content |
|---|---|
| `notebooks/feature_analysis.ipynb` | analysis of the descriptors that led to the preprocessing options |
| `notebooks/genre_classification.ipynb` | all experiments with outputs and discussion (text edited for this repository, warnings and one duplicate table removed) |
| `genre_lab/` | helper functions of the notebooks: data, features, cross-validation, plots |
| `results/models.csv` | scores of the 62 runs: training and test accuracy, spread, F1 and selected option |
| `results/preprocessing.csv` | single preprocessing options with logistic regression and k-NN, Essentia table |
| `results/confusion_matrix.csv` | confusion matrix of the best model |
| `make_figures.py` | result figures |

In `models.csv`, `full` means standard scaling with all descriptors and `nested` means selected preprocessing. The `reduced` runs remove correlated descriptors (0.95) on the whole table before cross-validation. They only show that this step has little effect and are not used as results.

## References

- G. Tzanetakis and P. Cook, "Musical Genre Classification of Audio Signals", IEEE Transactions on Speech and Audio Processing, 2002, for the GTZAN dataset
- B. Sturm, "The GTZAN dataset: Its contents, its faults, their effects on evaluation, and its future use", 2013. [arXiv:1306.1461](https://arxiv.org/abs/1306.1461)
- D. Bogdanov et al., "Essentia: An Audio Analysis Library for Music Information Retrieval", ISMIR 2013 ([website](https://essentia.upf.edu))
- I. Yeo and R. Johnson, "A New Family of Power Transformations to Improve Normality or Symmetry", Biometrika, 2000
- F. Pedregosa et al., "Scikit-learn: Machine Learning in Python", JMLR 2011 ([website](https://scikit-learn.org))
