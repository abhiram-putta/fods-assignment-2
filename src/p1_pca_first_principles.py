"""P1: PCA from first principles + verification against sklearn."""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from common import (load_data, zscore_fit, zscore_apply, pca_fit, fix_signs, FEATURES,
                    RES, f4, sci, save_json)


def main():
    Xtr, ytr, Xte, yte = load_data()
    mu, s = zscore_fit(Xtr)
    Z = zscore_apply(Xtr, mu, s)

    S, lam, U = pca_fit(Z)
    lines = []
    out = lines.append
    out("=== P1: PCA from first principles (standardised training data, N = %d) ===" % len(Z))
    out("")
    for j, l in enumerate(lam, 1):
        out(f"lambda_{j} = {l:.4f}")

    D = Z.shape[1]
    ortho = np.linalg.norm(U.T @ U - np.eye(D), "fro")
    trS = np.trace(S)
    tr_diff = abs(trS - lam.sum())
    out("")
    out(f"||U^T U - I||_F         = {sci(ortho)}")
    out(f"|tr(S) - sum_j lambda_j| = {sci(tr_diff)}")
    out(f"tr(S)                    = {f4(trS)}")

    # Verification against sklearn
    pca = PCA(n_components=13, svd_solver="full").fit(Z)
    comp = fix_signs(pca.components_.T)          # sign rule applied to rows of components_
    d_eig = np.max(np.abs(lam - pca.explained_variance_))
    d_vec = np.max(np.abs(U - comp))
    out("")
    out("Verification vs sklearn.decomposition.PCA(n_components=13, svd_solver='full'):")
    out(f"  max |lambda - explained_variance_|  = {sci(d_eig)}  -> agree: {d_eig < 1e-8}")
    out(f"  max |U - components_^T| (signs fixed) = {sci(d_vec)}  -> agree: {d_vec < 1e-8}")

    load = pd.DataFrame({"feature": FEATURES, "u1 (PC1)": U[:, 0], "u2 (PC2)": U[:, 1]})
    load.to_csv(RES / "p1_loadings.csv", index=False, float_format="%.4f")
    top1 = [FEATURES[i] for i in np.argsort(-np.abs(U[:, 0]))[:3]]
    top2 = [FEATURES[i] for i in np.argsort(-np.abs(U[:, 1]))[:3]]
    out("")
    out("Loadings of u1 and u2:")
    out(f"  {'feature':<30}{'u1':>9}{'u2':>9}")
    for f, a, b in zip(FEATURES, U[:, 0], U[:, 1]):
        out(f"  {f:<30}{a:>9.4f}{b:>9.4f}")
    out(f"Top-3 |loading| on PC1: {', '.join(top1)}")
    out(f"Top-3 |loading| on PC2: {', '.join(top2)}")

    text = "\n".join(lines)
    print(text)
    (RES / "p1_output.txt").write_text(text + "\n")
    save_json("p1.json", dict(eigenvalues=lam, U=U, ortho=ortho, tr_S=trS, tr_diff=tr_diff,
                              diff_eig=d_eig, diff_vec=d_vec, top_pc1=top1, top_pc2=top2))


if __name__ == "__main__":
    main()
