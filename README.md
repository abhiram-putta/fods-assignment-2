# CS F320 FoDS: Assignment 2 (PCA)

## Layout
```
data/      wine_train.csv (124), wine_test.csv (54)  (official course files)
src/       common.py              shared code: C2 z-score, C3 covariance, C4 eigh + sign rule, C5 ratios
           p1_pca_first_principles.py
           p2_variance_vs_k.py
           p3_preprocessing.py
           p4_pca_vs_selection.py  (own SFS, cross-checked against sklearn SequentialFeatureSelector)
           run_all.py             runs P1-P4
           build_report.py        builds report/FoDS_A2_Report.pdf
outputs/   figures/*.png, results/*.txt (printed output), *.csv (tables), *.json
report/    FoDS_A2_Report.pdf
```

## Run
```
pip install -r requirements.txt
python src/run_all.py
python src/build_report.py
```

## Data
`data/wine_train.csv` and `data/wine_test.csv` are the official course files, used unchanged.
