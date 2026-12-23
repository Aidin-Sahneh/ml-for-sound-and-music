# Genre classification with audio descriptors

Five classical model families (logistic regression, k-nearest neighbours, decision tree, random forest, multilayer perceptron) compared on three descriptor tables with the same 10-fold protocol. Joint work by a classmate and Aidin Sahneh.

## Result

| Data | Best model | Accuracy |
|---|---|---|
| Essentia descriptors, 993 songs | MLP | 0.857 ± 0.041 |
| GTZAN descriptors, 30 s | MLP | 0.739 ± 0.058 |
| GTZAN descriptors, 3 s, folds grouped by song | MLP | 0.712 ± 0.031 |

Code, notebook and full results will be added to this folder.
