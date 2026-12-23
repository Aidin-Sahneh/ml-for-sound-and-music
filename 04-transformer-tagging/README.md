# Music tagging with a transformer

A transformer encoder on mel-spectrogram patches for multi-label tagging of MagnaTagATune (50 tags).

## Result

| Model | Test ROC-AUC | Test PR-AUC |
|---|---|---|
| Course model | 0.867 | 0.313 |
| CNN of the course | 0.876 | 0.334 |
| Larger transformer with overlapping patches | 0.897 | 0.368 |

Each configuration was trained once.

Code, notebook and full results will be added to this folder.
