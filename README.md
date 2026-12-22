# Principal Component Analysis on the Wine Dataset

Assignment 2 for CS F320 (Foundations of Data Science), BITS Pilani.
By Abhiram Putta, Tarun Teja Uppuluri and Shriyans Pillutla.

The project builds PCA from scratch and uses it to study a small wine dataset: 13 chemical measurements per wine, three classes, 124 training samples and 54 test samples. It looks at how many components are worth keeping, how much the preprocessing matters, and whether PCA or feature selection gives a classifier better inputs.

## What each part does

**P1: PCA from first principles.** Standardises the data, builds the covariance matrix by hand and takes its eigenvectors. The result agrees with scikit-learn's `PCA` to within about 10⁻¹⁴. The first component mostly reflects phenolic content (flavanoids, total phenols), and the second reflects colour intensity, alcohol and proline.

**P2: How many components to keep.** Compares several common rules and measures the reconstruction error on training and test data.

**P3: Effect of preprocessing.** Runs PCA on centred, min–max scaled and z-scored data, then classifies the 2-D projections with 5-nearest neighbours.

**P4: PCA vs. feature selection.** Trains logistic regression on `k` inputs chosen in three ways: PCA components, the features with the highest ANOVA F-scores (a filter), and our own sequential forward selection (a wrapper).

## Results

**Choosing the number of components.** The elbow and Kaiser rules both suggest 3 components, but those keep only 66% of the variance. Reaching 80%, 90% and 95% takes 5, 7 and 10.

**Scaling matters a lot.** Without it, proline's large numeric range takes over the first component. Two components then "explain" almost all the variance, yet they separate the classes worst:

| Preprocessing | Variance in 2 components | 5-NN test accuracy |
|---|---|---|
| Centred only | 99.98% | 72.2% |
| Min–max | 61.1% | 98.1% |
| Z-score | 54.9% | 94.4% |

**PCA did as well as or better than feature selection at every `k`:**

| k | PCA | Filter | Wrapper |
|---|---|---|---|
| 1 | 87.0% | 85.2% | 85.2% |
| 2 | 94.4% | 90.7% | 88.9% |
| 3 | 98.1% | 90.7% | 87.0% |
| 5 | 100% | 98.1% | 90.7% |
| 8 | 98.1% | 98.1% | 96.3% |

Using all 13 features gives 98.1%, which PCA matches with just 3 components. The test set has only 54 samples, so one wine is worth almost 2 percentage points and small differences shouldn't be read into.

![Test accuracy against number of inputs](outputs/figures/p4_accuracy_vs_k.png)

![2-D projections under each preprocessing choice](outputs/figures/p3_projections.png)

## Running it

```
pip install -r requirements.txt
python src/run_all.py        # runs P1 to P4
python src/build_report.py   # rebuilds the PDF report
```

## Layout

- `data/`: the training and test CSVs supplied with the course, used unchanged
- `src/common.py`: shared code for standardising, covariance and eigendecomposition
- `src/p1_*.py` to `src/p4_*.py`: one script per part
- `outputs/`: generated figures, tables and printed results
- `report/FoDS_A2_Report.pdf`: full write-up with derivations and discussion
