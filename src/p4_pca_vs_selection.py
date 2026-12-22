"""P4: PCA vs filter (F-score) vs wrapper (SFS) feature selection for logistic regression."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.feature_selection import SequentialFeatureSelector
from common import load_data, zscore_fit, zscore_apply, pca_fit, FEATURES, RES, FIG, save_json

KS = [1, 2, 3, 5, 8]


def clf():
    return LogisticRegression(C=1.0, max_iter=1000)


def f_scores(Z, y):
    """F-score as defined in the assignment (one-way ANOVA F statistic per feature)."""
    N, C = len(y), len(np.unique(y))
    m = Z.mean(axis=0)
    between = np.zeros(Z.shape[1]); within = np.zeros(Z.shape[1])
    for c in np.unique(y):
        Zc = Z[y == c]
        mc = Zc.mean(axis=0)
        between += len(Zc) * (mc - m) ** 2
        within += ((Zc - mc) ** 2).sum(axis=0)
    return (between / (C - 1)) / (within / (N - C))


def sfs_own(Z, y, k, folds):
    """Own SFS: increasing column index, first maximum kept. Returns list of selected indices in order."""
    chosen, scores = [], []
    while len(chosen) < k:
        best_j, best_s = None, -np.inf
        for j in range(Z.shape[1]):
            if j in chosen:
                continue
            s = cross_val_score(clf(), Z[:, chosen + [j]], y, cv=folds, scoring="accuracy").mean()
            if s > best_s:
                best_j, best_s = j, s
        chosen.append(best_j); scores.append(best_s)
    return chosen, scores


def acc(Ftr, ytr, Fte, yte):
    return clf().fit(Ftr, ytr).score(Fte, yte)


def main():
    Xtr, ytr, Xte, yte = load_data()
    mu, s = zscore_fit(Xtr)
    Ztr, Zte = zscore_apply(Xtr, mu, s), zscore_apply(Xte, mu, s)
    _, lam, U = pca_fit(Ztr)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)  # constructed once, reused

    baseline = acc(Ztr, ytr, Zte, yte)
    F = f_scores(Ztr, ytr)
    f_rank = list(np.argsort(-F, kind="stable"))

    # Own SFS run once up to k = 8: greedy => the k-subset is the first k picks.
    sfs_order, sfs_cv = sfs_own(Ztr, ytr, max(KS), folds)

    rows, sets = [], {}
    for k in KS:
        a = acc(Ztr @ U[:, :k], ytr, Zte @ U[:, :k], yte)
        fb = sorted(f_rank[:k]); b = acc(Ztr[:, fb], ytr, Zte[:, fb], yte)
        sc = sorted(sfs_order[:k]); c = acc(Ztr[:, sc], ytr, Zte[:, sc], yte)
        # cross-check own SFS with sklearn's SequentialFeatureSelector
        sk = SequentialFeatureSelector(clf(), n_features_to_select=k, direction="forward",
                                       scoring="accuracy", cv=folds).fit(Ztr, ytr)
        sk_sel = sorted(np.flatnonzero(sk.get_support()).tolist())
        rows.append(dict(k=k, PCA=a, Filter=b, Wrapper=c, sfs_matches_sklearn=(sk_sel == sc)))
        sets[k] = dict(filter=[FEATURES[i] for i in fb], wrapper=[FEATURES[i] for i in sc],
                       shared=sorted(set(fb) & set(sc)))

    tab = pd.DataFrame(rows)
    tab[["k", "PCA", "Filter", "Wrapper"]].to_csv(RES / "p4_table.csv", index=False, float_format="%.4f")
    thr = baseline - 1 / len(yte)
    smallest = {m: next((r["k"] for r in rows if r[m] >= thr - 1e-12), None)
                for m in ("PCA", "Filter", "Wrapper")}

    n = len(yte)
    lines = ["=== P4: PCA vs feature selection (logistic regression) ===", ""]
    lines.append(f"Baseline (all 13 standardised features) test accuracy = {baseline:.4f}  ({round(baseline*n)}/{n})")
    lines.append(f"Threshold baseline - 1/{n} = {thr:.4f}")
    lines.append("")
    lines.append(f"{'k':>3}{'(A) PCA':>10}{'(B) Filter':>12}{'(C) Wrapper':>13}   SFS==sklearn")
    for r in rows:
        lines.append(f"{r['k']:>3}{r['PCA']:>10.4f}{r['Filter']:>12.4f}{r['Wrapper']:>13.4f}   {r['sfs_matches_sklearn']}")
    lines.append("")
    lines.append("Smallest k within one test sample of baseline: " +
                 ", ".join(f"{m}: {v}" for m, v in smallest.items()))
    lines.append("")
    lines.append("F-score ranking (best first):")
    for pos, i in enumerate(f_rank, 1):
        lines.append(f"  {pos:>2}. {FEATURES[i]:<30} F = {F[i]:.4f}")
    lines.append("")
    lines.append("SFS order of selection (mean 5-fold CV accuracy after adding):")
    for pos, (i, sc) in enumerate(zip(sfs_order, sfs_cv), 1):
        lines.append(f"  {pos}. {FEATURES[i]:<30} CV acc = {sc:.4f}")
    for k in (3, 8):
        lines.append("")
        lines.append(f"k = {k}:")
        lines.append(f"  (B) Filter : {', '.join(sets[k]['filter'])}")
        lines.append(f"  (C) Wrapper: {', '.join(sets[k]['wrapper'])}")
        lines.append(f"  shared ({len(sets[k]['shared'])}): {', '.join(FEATURES[i] for i in sets[k]['shared'])}")
    text = "\n".join(lines)
    print(text)
    (RES / "p4_output.txt").write_text(text + "\n")

    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.plot(KS, tab["PCA"], "o-", label="(A) PCA scores")
    ax.plot(KS, tab["Filter"], "s-", label="(B) Filter (F-score)")
    ax.plot(KS, tab["Wrapper"], "^-", label="(C) Wrapper (SFS)")
    ax.axhline(baseline, ls="--", color="black", lw=1.2, label=f"baseline, all 13 features ({baseline:.4f})")
    ax.set_xticks(KS); ax.set_xlabel("number of features / components $k$")
    ax.set_ylabel("test accuracy (54 samples)")
    ax.set_title("Logistic regression test accuracy vs $k$")
    ax.legend(loc="lower right"); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(FIG / "p4_accuracy_vs_k.png", dpi=200); plt.close(fig)

    save_json("p4.json", dict(baseline=baseline, rows=rows, F=F, f_rank=[FEATURES[i] for i in f_rank],
                              sfs_order=[FEATURES[i] for i in sfs_order], sfs_cv=sfs_cv,
                              sets={str(k): {**v, "shared": [FEATURES[i] for i in v["shared"]]}
                                    for k, v in sets.items()},
                              smallest=smallest, n_test=n))


if __name__ == "__main__":
    main()
