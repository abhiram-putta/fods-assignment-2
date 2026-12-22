"""P3: effect of preprocessing (V1 centred, V2 min-max, V3 z-score) and 2-D projection."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.neighbors import KNeighborsClassifier
from common import (load_data, zscore_fit, zscore_apply, pca_fit, evr, FEATURES, CLASS_COLORS,
                    RES, FIG, save_json)


def preprocess(variant, Xtr, Xte):
    if variant == "V1":
        mu = Xtr.mean(axis=0)
        return Xtr - mu, Xte - mu
    if variant == "V2":
        mn, mx = Xtr.min(axis=0), Xtr.max(axis=0)
        Ptr, Pte = (Xtr - mn) / (mx - mn), (Xte - mn) / (mx - mn)
        m = Ptr.mean(axis=0)
        return Ptr - m, Pte - m
    if variant == "V3":
        mu, s = zscore_fit(Xtr)
        return zscore_apply(Xtr, mu, s), zscore_apply(Xte, mu, s)
    raise ValueError(variant)


NAMES = {"V1": "V1: centred only", "V2": "V2: min-max (+ centred)", "V3": "V3: z-score"}


def main():
    Xtr, ytr, Xte, yte = load_data()
    rows, proj = [], {}
    for v in ("V1", "V2", "V3"):
        Ptr, Pte = preprocess(v, Xtr, Xte)
        S, lam, U = pca_fit(Ptr)
        r, _ = evr(lam)
        Ctr, Cte = Ptr @ U[:, :2], Pte @ U[:, :2]
        knn = KNeighborsClassifier(n_neighbors=5).fit(Ctr, ytr)
        acc = knn.score(Cte, yte)
        top = FEATURES[int(np.argmax(np.abs(U[:, 0])))]
        rows.append(dict(variant=v, r1=r[0], r2=r[1], r1_plus_r2=r[0] + r[1],
                         top_PC1_feature=top, top_PC1_loading=U[np.argmax(np.abs(U[:, 0])), 0],
                         knn5_test_acc=acc, knn5_test_correct=int(round(acc * len(yte)))))
        proj[v] = (Ctr, Cte, r)

    tab = pd.DataFrame(rows)
    tab.to_csv(RES / "p3_table.csv", index=False, float_format="%.4f")

    var = Xtr.var(axis=0, ddof=1)
    top_var = np.argsort(-var)[:3]
    lines = ["=== P3: Effect of preprocessing ===", ""]
    lines.append(f"{'variant':<8}{'r1':>8}{'r2':>8}{'r1+r2':>8}  {'top |loading| PC1':<30}{'5-NN acc':>9}")
    for rw in rows:
        lines.append(f"{rw['variant']:<8}{rw['r1']:>8.4f}{rw['r2']:>8.4f}{rw['r1_plus_r2']:>8.4f}  "
                     f"{rw['top_PC1_feature']:<30}{rw['knn5_test_acc']:>9.4f}  ({rw['knn5_test_correct']}/{len(yte)})")
    lines.append("")
    lines.append("V1: three features with largest raw sample variance (ddof=1):")
    for i in top_var:
        lines.append(f"  {FEATURES[i]:<30} s^2 = {var[i]:.4f}   (share of tr(S) = {var[i]/var.sum():.4f})")
    text = "\n".join(lines)
    print(text)
    (RES / "p3_output.txt").write_text(text + "\n")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, v in zip(axes, ("V1", "V2", "V3")):
        Ctr, Cte, r = proj[v]
        for c in range(3):
            ax.scatter(Ctr[ytr == c, 0], Ctr[ytr == c, 1], s=28, color=CLASS_COLORS[c], alpha=0.75,
                       edgecolor="white", linewidth=0.4)
            ax.scatter(Cte[yte == c, 0], Cte[yte == c, 1], s=46, marker="x", color=CLASS_COLORS[c],
                       linewidth=1.6)
        acc = next(rw["knn5_test_acc"] for rw in rows if rw["variant"] == v)
        ax.set_title(f"{NAMES[v]}\n$r_1$={r[0]:.4f}, $r_2$={r[1]:.4f}, 5-NN acc={acc:.4f}")
        ax.set_xlabel("PC1 score"); ax.set_ylabel("PC2 score")
        ax.grid(alpha=0.25)
    handles = [Line2D([], [], marker="o", ls="", color=CLASS_COLORS[c], label=f"class {c} (train)")
               for c in range(3)]
    handles += [Line2D([], [], marker="x", ls="", color=CLASS_COLORS[c], markeredgewidth=1.6,
                       label=f"class {c} (test)") for c in range(3)]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False)
    fig.suptitle("PC1-PC2 projection under three preprocessing variants (fitted on training set)")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(FIG / "p3_projections.png", dpi=200); plt.close(fig)

    save_json("p3.json", dict(rows=rows, top_var=[FEATURES[i] for i in top_var],
                              top_var_values=var[top_var], total_var=var.sum()))


if __name__ == "__main__":
    main()
