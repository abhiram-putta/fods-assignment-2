"""P2: variance captured / reconstruction error vs number of components."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import load_data, zscore_fit, zscore_apply, pca_fit, evr, RES, FIG, f4, sci, save_json


def recon_error(Z, U, k):
    Uk = U[:, :k]
    Zhat = Z @ Uk @ Uk.T
    return np.sum((Z - Zhat) ** 2) / (Z.shape[0] - 1)


def main():
    Xtr, _, Xte, _ = load_data()
    mu, s = zscore_fit(Xtr)
    Ztr, Zte = zscore_apply(Xtr, mu, s), zscore_apply(Xte, mu, s)
    S, lam, U = pca_fit(Ztr)
    D = len(lam)
    r, R = evr(lam)
    ks = np.arange(1, D + 1)

    k_elbow = int(max(k for k in ks if r[k - 1] >= 0.10))
    k_tau = {t: int(np.argmax(R >= t - 1e-12) + 1) for t in (0.80, 0.90, 0.95)}
    kaiser = int(np.sum(lam > np.trace(S) / D))

    Jtr = np.array([recon_error(Ztr, U, k) for k in ks])
    Jte = np.array([recon_error(Zte, U, k) for k in ks])
    tail = np.array([lam[k:].sum() for k in ks])
    ident = np.max(np.abs(Jtr - tail))

    tab = pd.DataFrame({"k": ks, "r_k": r, "R(k)": R, "J_train(k)": Jtr, "J_test(k)": Jte})
    tab.to_csv(RES / "p2_table.csv", index=False, float_format="%.4f")

    lines = ["=== P2: Variance captured vs number of components ===", ""]
    lines.append(f"k_elbow (max k with r_k >= 0.10) = {k_elbow}   (R(k_elbow) = {f4(R[k_elbow-1])})")
    for t, k in k_tau.items():
        lines.append(f"k_{t:.2f} = {k}")
    lines.append(f"Kaiser (lambda_j > tr(S)/D = {f4(np.trace(S)/D)}): {kaiser} components")
    lines.append(f"max_k |J_train(k) - sum_(j>k) lambda_j| = {sci(ident)}  -> agree: {ident < 1e-8}")
    lines.append(f"J_test non-increasing in k: {bool(np.all(np.diff(Jte) <= 1e-12))}")
    lines.append("")
    lines.append(f"{'k':>3}{'r_k':>10}{'R(k)':>10}{'J_train':>10}{'J_test':>10}")
    for k in ks:
        lines.append(f"{k:>3}{r[k-1]:>10.4f}{R[k-1]:>10.4f}{Jtr[k-1]:>10.4f}{Jte[k-1]:>10.4f}")
    text = "\n".join(lines)
    print(text)
    (RES / "p2_output.txt").write_text(text + "\n")

    # Scree plot
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(ks, r, color="#4c72b0", label="explained variance ratio $r_j$")
    ax.axvline(k_elbow, ls="--", color="#c44e52", label=f"$k_{{elbow}}$ = {k_elbow}")
    ax.axhline(0.10, ls=":", color="grey", lw=1, label="$r = 0.10$ threshold")
    ax.set_xticks(ks); ax.set_xlabel("component $j$"); ax.set_ylabel("explained variance ratio $r_j$")
    ax.set_title("Scree plot (standardised wine training data)"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "p2_scree.png", dpi=200); plt.close(fig)

    # Cumulative
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(ks, R, "o-", color="#4c72b0", label="cumulative ratio $R(k)$")
    for t, c in zip((0.80, 0.90, 0.95), ("#dd8452", "#55a868", "#c44e52")):
        ax.axhline(t, ls="--", color=c, lw=1, label=f"$\\tau$ = {t:.2f} ($k_\\tau$ = {k_tau[t]})")
    ax.set_xticks(ks); ax.set_ylim(0, 1.02)
    ax.set_xlabel("number of components $k$"); ax.set_ylabel("cumulative explained variance $R(k)$")
    ax.set_title("Cumulative explained variance"); ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(FIG / "p2_cumulative.png", dpi=200); plt.close(fig)

    # Reconstruction error
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(ks, Jtr, "o-", label="$J_{train}(k)$ (N = %d)" % len(Ztr))
    ax.plot(ks, Jte, "s--", label="$J_{test}(k)$ (N = %d)" % len(Zte))
    ax.set_xticks(ks); ax.set_xlabel("number of components $k$")
    ax.set_ylabel("reconstruction error $J(k)$")
    ax.set_title("Reconstruction error vs number of components"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "p2_reconstruction_error.png", dpi=200); plt.close(fig)

    save_json("p2.json", dict(r=r, R=R, Jtr=Jtr, Jte=Jte, k_elbow=k_elbow,
                              k_tau={str(k): v for k, v in k_tau.items()}, kaiser=kaiser,
                              ident=ident, Jte_nonincreasing=bool(np.all(np.diff(Jte) <= 1e-12))))


if __name__ == "__main__":
    main()
