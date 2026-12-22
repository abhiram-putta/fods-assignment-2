"""Shared utilities for FoDS Assignment 2 (PCA). Implements conventions C1-C6."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIG = ROOT / "outputs" / "figures"
RES = ROOT / "outputs" / "results"
FIG.mkdir(parents=True, exist_ok=True)
RES.mkdir(parents=True, exist_ok=True)

FEATURES = ["alcohol", "malic_acid", "ash", "alcalinity_of_ash", "magnesium",
            "total_phenols", "flavanoids", "nonflavanoid_phenols", "proanthocyanins",
            "color_intensity", "hue", "od280/od315_of_diluted_wines", "proline"]
CLASS_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c"]


def load_data():
    """Return X_train, y_train, X_test, y_test as numpy arrays (features in column order 0..12)."""
    tr = pd.read_csv(DATA / "wine_train.csv")
    te = pd.read_csv(DATA / "wine_test.csv")
    assert list(tr.columns[:13]) == FEATURES and tr.columns[13] == "class"
    return (tr[FEATURES].to_numpy(float), tr["class"].to_numpy(int),
            te[FEATURES].to_numpy(float), te["class"].to_numpy(int))


# ---------- C2: z-score with training statistics (ddof = 1) ----------
def zscore_fit(X):
    return X.mean(axis=0), X.std(axis=0, ddof=1)


def zscore_apply(X, mu, s):
    return (X - mu) / s


# ---------- C3: sample covariance, 1/(N-1), computed by hand ----------
def sample_covariance(X):
    Xc = X - X.mean(axis=0)
    return Xc.T @ Xc / (X.shape[0] - 1)


# ---------- C4: sign rule ----------
def fix_signs(U):
    """Flip each column so that its entry of largest absolute value is positive."""
    U = U.copy()
    idx = np.argmax(np.abs(U), axis=0)
    signs = np.sign(U[idx, np.arange(U.shape[1])])
    signs[signs == 0] = 1.0
    return U * signs


# ---------- C4: eigendecomposition with symmetric solver, descending ----------
def pca_fit(Xtrain):
    """PCA from first principles. Returns (S, eigenvalues desc, U with eigenvectors as columns)."""
    S = sample_covariance(Xtrain)
    lam, U = np.linalg.eigh(S)
    order = np.argsort(lam)[::-1]
    lam, U = lam[order], U[:, order]
    return S, lam, fix_signs(U)


def evr(lam):
    """C5: explained-variance ratio and cumulative ratio."""
    r = lam / lam.sum()
    return r, np.cumsum(r)


def f4(x):
    return f"{x:.4f}"


def sci(x):
    return f"{x:.1e}"


def save_json(name, obj):
    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        raise TypeError(type(o))
    with open(RES / name, "w") as fh:
        json.dump(obj, fh, indent=2, default=conv)
