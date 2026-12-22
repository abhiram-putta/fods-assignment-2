"""Build report/FoDS_A2_Report.pdf from outputs/results/*.json and outputs/figures/*.png."""
import json
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image,
                                Preformatted, PageBreak, KeepTogether)
from common import ROOT, RES, FIG, FEATURES
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.fonts import addMapping
_SUP = "/System/Library/Fonts/Supplemental/"
pdfmetrics.registerFont(TTFont("UF", _SUP + "Arial Unicode.ttf"))
pdfmetrics.registerFont(TTFont("UF-B", _SUP + "Arial Bold.ttf"))
addMapping("UF", 0, 0, "UF"); addMapping("UF", 1, 0, "UF-B"); addMapping("UF", 0, 1, "UF"); addMapping("UF", 1, 1, "UF-B")

P1, P2, P3, P4 = (json.load(open(RES / f"p{i}.json")) for i in (1, 2, 3, 4))
ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=15, spaceAfter=6)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12, spaceBefore=8, spaceAfter=4)
B = ParagraphStyle("B", parent=ss["BodyText"], fontName="UF", fontSize=9.5, leading=13)
NOTE = ParagraphStyle("N", parent=B, backColor=colors.HexColor("#fff4e0"), borderPadding=5,
                      borderColor=colors.HexColor("#e0a040"), borderWidth=0.6)
MONO = ParagraphStyle("M", parent=ss["Code"], fontSize=8, leading=10)
W = A4[0] - 4 * cm


def table(data, widths=None, align="CENTER"):
    t = Table(data, colWidths=widths, hAlign=align)
    t.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, 0), "UF-B", 8.5), ("FONT", (0, 1), (-1, -1), "UF", 8.5),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef7")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9aa5b5")),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    return t


def img(name, width):
    from PIL import Image as PI
    w, h = PI.open(FIG / name).size
    return Image(str(FIG / name), width=width, height=width * h / w)


f4 = lambda x: f"{x:.4f}"
sci = lambda x: f"{x:.1e}"
s = []
s.append(Paragraph("CS F320 Foundations of Data Science — Assignment 2: Principal Component Analysis", H1))
s.append(Paragraph("All code is in <font face='Courier'>src/</font>; run "
                   "<font face='Courier'>python src/run_all.py</font> then "
                   "<font face='Courier'>python src/build_report.py</font> to regenerate every number, "
                   "table and figure in this report. Conventions C1–C6 are followed throughout: all "
                   "statistics are fitted on the training set only, standard deviations and covariances "
                   "use divisor N−1, eigenvectors come from <font face='Courier'>numpy.linalg.eigh</font>, "
                   "are sorted by descending eigenvalue and sign-fixed so that the largest-|entry| is positive.", B))
s.append(Spacer(1, 4))
s.append(Paragraph("<b>Data.</b> The course-provided <font face='Courier'>wine_train.csv</font> (N = 124) and "
                   "<font face='Courier'>wine_test.csv</font> (N = 54) are used unchanged (in <font face='Courier'>data/</font>).", B))

# ---------------- P1 ----------------
s.append(Paragraph("P1: PCA from First Principles", H2))
s.append(Paragraph("<b>Derivation (summary).</b> For a unit vector u, the projections u<super>T</super>x<sub>n</sub> have "
                   "mean u<super>T</super>μ (μ = training mean vector) and variance (1/(N−1)) Σ<sub>n</sub> (u<super>T</super>(x<sub>n</sub>−μ))<super>2</super> "
                   "= u<super>T</super>Su. Maximising u<super>T</super>Su subject to u<super>T</super>u = 1 with Lagrangian "
                   "u<super>T</super>Su + λ(1 − u<super>T</super>u) gives ∇ = 2Su − 2λu = 0, i.e. Su = λu, and "
                   "u<super>T</super>Su = λ, so the maximum is the top eigenvector. Adding u<super>T</super>u<sub>1</sub> = 0 with "
                   "multiplier η and left-multiplying the stationarity condition by u<sub>1</sub><super>T</super> forces η = 0, so "
                   "u<sub>2</sub> is the second eigenvector, and so on. Since S = UΛU<super>T</super>, tr(S) = Σλ<sub>j</sub> = Σ s<sub>j</sub><super>2</super> = D = 13 "
                   "for standardised data.", B))
s.append(Paragraph("<b>Implementation.</b> S = Z<sub>c</sub><super>T</super>Z<sub>c</sub>/(N−1) (Z<sub>c</sub> = mean-centred data matrix) is built by hand from the z-scored training data "
                   "(<font face='Courier'>src/common.py</font>), then decomposed with <font face='Courier'>eigh</font>. "
                   "Printed output:", B))
s.append(Preformatted("\n".join(f"lambda_{j} = {l:.4f}" for j, l in enumerate(P1["eigenvalues"], 1)), MONO))
s.append(table([["Check", "Value"],
                ["||U^T U − I||_F", sci(P1["ortho"])],
                ["|tr(S) − Σ λ_j|", sci(P1["tr_diff"])],
                ["tr(S)", f4(P1["tr_S"])],
                ["max |λ − sklearn explained_variance_|", sci(P1["diff_eig"])],
                ["max |U − (components_)^T| (sign rule applied)", sci(P1["diff_vec"])]], [8 * cm, 4 * cm]))
s.append(Spacer(1, 4))
s.append(Paragraph(f"Both differences against <font face='Courier'>PCA(n_components=13, svd_solver=\"full\")</font> are "
                   f"below 10<super>−8</super>, so the from-scratch implementation agrees with scikit-learn (C6). "
                   f"tr(S) = {f4(P1['tr_S'])} = D, as expected for z-scored data.", B))
U = P1["U"]
rows = [["Feature", "u1 (PC1)", "u2 (PC2)"]] + [[f, f4(U[i][0]), f4(U[i][1])] for i, f in enumerate(FEATURES)]
s.append(Spacer(1, 4))
s.append(table(rows, [6.5 * cm, 3 * cm, 3 * cm]))
s.append(Spacer(1, 4))
s.append(Paragraph(f"Largest |loading| on PC1: <b>{', '.join(P1['top_pc1'])}</b>. "
                   f"Largest |loading| on PC2: <b>{', '.join(P1['top_pc2'])}</b>. "
                   "PC1 is a phenolic-content axis (flavanoids, total phenols, OD280/OD315 load positively; "
                   "nonflavanoid phenols, malic acid and alcalinity load negatively), while PC2 contrasts "
                   "colour intensity, alcohol and proline against hue.", B))

# ---------------- P2 ----------------
s.append(PageBreak())
s.append(Paragraph("P2: Variance Captured vs. Number of Components", H2))
kt = P2["k_tau"]; R = P2["R"]; r = P2["r"]; ke = P2["k_elbow"]
s.append(Paragraph(f"<b>Elbow:</b> k<sub>elbow</sub> = max{{k : r<sub>k</sub> ≥ 0.10}} = <b>{ke}</b> "
                   f"(r<sub>{ke}</sub> = {f4(r[ke-1])}, r<sub>{ke+1}</sub> = {f4(r[ke])}), with R(k<sub>elbow</sub>) = {f4(R[ke-1])}. "
                   f"<b>Thresholds:</b> k<sub>0.80</sub> = {kt['0.8']}, k<sub>0.90</sub> = {kt['0.9']}, "
                   f"k<sub>0.95</sub> = {kt['0.95']}. <b>Kaiser</b> (λ<sub>j</sub> &gt; tr(S)/D = 1): {P2['kaiser']} components.", B))
s.append(Table([[img("p2_scree.png", W * 0.49), img("p2_cumulative.png", W * 0.49)]], colWidths=[W * 0.5] * 2))
rows = [["k", "r_k", "R(k)", "J_train(k)", "J_test(k)"]] + \
       [[k, f4(r[k-1]), f4(R[k-1]), f4(P2["Jtr"][k-1]), f4(P2["Jte"][k-1])] for k in range(1, 14)]
s.append(table(rows, [1.5 * cm, 2.5 * cm, 2.5 * cm, 2.8 * cm, 2.8 * cm]))
s.append(Spacer(1, 4))
s.append(Paragraph(f"<b>Identity check.</b> With J<sub>train</sub>(k) computed directly from the reconstructions "
                   f"U<sub>k</sub>U<sub>k</sub><super>T</super>z<sub>n</sub>: "
                   f"max<sub>k</sub> |J<sub>train</sub>(k) − Σ<sub>j&gt;k</sub> λ<sub>j</sub>| = <b>{sci(P2['ident'])}</b> &lt; 10<super>−8</super>, "
                   "confirming J<sub>train</sub>(k)/tr(S) = 1 − R(k).", B))
s.append(img("p2_reconstruction_error.png", W * 0.62))
Jte = P2["Jte"]; Jtr = P2["Jtr"]
s.append(Paragraph("<b>Discussion.</b> "
    f"(i) k<sub>elbow</sub> = {ke} coincides with the Kaiser count ({P2['kaiser']}) but is well below k<sub>0.80</sub> = {kt['0.8']}, "
    f"k<sub>0.90</sub> = {kt['0.9']} and k<sub>0.95</sub> = {kt['0.95']}; R(k<sub>elbow</sub>) = {f4(R[ke-1])} means the elbow keeps only about two "
    f"thirds of the variance, so it is a compact choice that knowingly discards a third of the variance (5 components would be needed for 80%). "
    "(ii) Yes: since ||z<sub>n</sub> − U<sub>k</sub>U<sub>k</sub><super>T</super>z<sub>n</sub>||<super>2</super> = Σ<sub>j&gt;k</sub>(u<sub>j</sub><super>T</super>z<sub>n</sub>)<super>2</super> holds for any point, "
    "J<sub>test</sub>(k) − J<sub>test</sub>(k+1) = (1/(n<sub>D</sub>−1)) Σ<sub>n</sub>(u<sub>k+1</sub><super>T</super>z<sub>n</sub>)<super>2</super> ≥ 0, "
    "so J<sub>test</sub> can never increase with k (unlike a fitted model's test error, there is no overfitting here because adding a basis direction only removes a non-negative term). "
    f"The plot confirms this: J<sub>test</sub> falls monotonically from {f4(Jte[0])} to 0 at k = 13, staying slightly above J<sub>train</sub> at every intermediate k because U was fitted to the training data, "
    "but neither curve ever rises.", B))

# ---------------- P3 ----------------
s.append(PageBreak())
s.append(Paragraph("P3: Effect of Preprocessing, and the Two-Dimensional Projection", H2))
rows = [["Variant", "r1", "r2", "r1 + r2", "Largest |loading| on PC1", "5-NN test acc."]]
for rw in P3["rows"]:
    name = {"V1": "V1 centred", "V2": "V2 min–max", "V3": "V3 z-score"}[rw["variant"]]
    rows.append([name, f4(rw["r1"]), f4(rw["r2"]), f4(rw["r1_plus_r2"]), rw["top_PC1_feature"],
                 f"{f4(rw['knn5_test_acc'])} ({rw['knn5_test_correct']}/54)"])
s.append(table(rows, [2.4 * cm, 1.7 * cm, 1.7 * cm, 1.8 * cm, 4.2 * cm, 3.2 * cm]))
s.append(Spacer(1, 4))
tv = ", ".join(f"{n} (s² = {v:.4f})" for n, v in zip(P3["top_var"], P3["top_var_values"]))
s.append(Paragraph(f"<b>V1 — three features with the largest raw sample variance:</b> {tv}. "
                   f"Proline alone accounts for {P3['top_var_values'][0]/P3['total_var']:.4f} of tr(S) = {P3['total_var']:.4f}.", B))
s.append(img("p3_projections.png", W))
V = {rw["variant"]: rw for rw in P3["rows"]}
s.append(Paragraph("<b>Discussion.</b> "
    f"(i) Under V1 the total variance is dominated by proline, whose variance ({P3['top_var_values'][0]:.1f}) is about 400 times that of the next feature, "
    f"so — exactly as in the rescaling argument (r<sub>1</sub> ≥ S<sub>jj</sub>/tr(S)) — PC1 is essentially the proline axis and r<sub>1</sub> = {f4(V['V1']['r1'])}, whereas V3 analyses the correlation matrix, "
    f"where every feature has unit variance and r<sub>1</sub> = {f4(V['V3']['r1'])} reflects genuine shared structure. "
    f"(ii) V1 captures {f4(V['V1']['r1_plus_r2'])} of the variance in two components against {f4(V['V3']['r1_plus_r2'])} for V3, yet its 5-NN accuracy is far worse "
    f"({f4(V['V1']['knn5_test_acc'])} vs {f4(V['V3']['knn5_test_acc'])}), because its 2-D plane is essentially proline plus magnesium and the classes overlap heavily in the left panel. "
    "Variance captured is therefore a statement about scale, not about class-relevant structure: a high R(k) is only meaningful once the features are on comparable scales. "
    f"(iii) I would use V3 (z-score): it is unit-invariant, gives PCA of the correlation matrix and separates the three classes cleanly; V2 scored slightly higher here "
    f"({V['V2']['knn5_test_correct']}/54 vs {V['V3']['knn5_test_correct']}/54), but that two-sample gap is within noise and min–max scaling depends on the training extremes, making it sensitive to outliers. "
    "Both scaled variants are acceptable, while unscaled V1 should not be used on this data.", B))

# ---------------- P4 ----------------
s.append(PageBreak())
s.append(Paragraph("P4: PCA versus Feature Selection for a Downstream Classifier", H2))
bl = P4["baseline"]
s.append(Paragraph("Classifier: <font face='Courier'>LogisticRegression(C=1.0, max_iter=1000)</font>; folds: "
                   "<font face='Courier'>StratifiedKFold(5, shuffle=True, random_state=0)</font>, built once and reused. "
                   "(A) uses U<sub>k</sub><super>T</super>z<sub>n</sub> from P1; (B) ranks features by the ANOVA F-score on the training set; "
                   "(C) uses an own implementation of sequential forward selection (increasing column index, first maximum kept), "
                   "which was cross-checked against <font face='Courier'>SequentialFeatureSelector</font> and selects identical sets for every k. "
                   "SFS up to k = 8 evaluates 13 + 12 + … + 6 = 76 candidate subsets (vs 8191 for exhaustive search).", B))
s.append(Spacer(1, 3))
s.append(Paragraph(f"<b>Baseline</b> (all 13 standardised features): test accuracy = <b>{f4(bl)}</b> ({round(bl*54)}/54).", B))
rows = [["k", "(A) PCA", "(B) Filter (F-score)", "(C) Wrapper (SFS)"]] + \
       [[rw["k"], f4(rw["PCA"]), f4(rw["Filter"]), f4(rw["Wrapper"])] for rw in P4["rows"]]
s.append(table(rows, [1.5 * cm, 3 * cm, 4 * cm, 4 * cm]))
s.append(img("p4_accuracy_vs_k.png", W * 0.7))
F = P4["F"]
fr = [f"{i}. {n} ({F[FEATURES.index(n)]:.4f})" for i, n in enumerate(P4["f_rank"], 1)]
s.append(Paragraph("<b>F-score ranking (best first):</b> " + "; ".join(fr) + ".", B))
s.append(Paragraph("<b>SFS selection order</b> (mean CV accuracy after each addition): " +
                   "; ".join(f"{n} ({c:.4f})" for n, c in zip(P4["sfs_order"], P4["sfs_cv"])) + ".", B))
rows = [["k", "(B) Filter features", "(C) Wrapper features", "Shared"]]
for k in ("3", "8"):
    st = P4["sets"][k]
    rows.append([k, Paragraph(", ".join(st["filter"]), B), Paragraph(", ".join(st["wrapper"]), B),
                 Paragraph(f"{len(st['shared'])}: " + ", ".join(st["shared"]), B)])
s.append(Spacer(1, 3))
s.append(table(rows, [0.8 * cm, 5.2 * cm, 5.2 * cm, 3.8 * cm]))
sm = P4["smallest"]
rr = {rw["k"]: rw for rw in P4["rows"]}
s.append(Spacer(1, 4))
s.append(Paragraph("<b>Discussion.</b> "
    f"(i) With baseline {f4(bl)} the threshold is baseline − 1/54 = {f4(bl - 1/54)} (≥ 52/54 correct); PCA reaches it at k = {sm['PCA']}, "
    f"the filter at k = {sm['Filter']} and the wrapper at k = {sm['Wrapper']}. "
    "(ii) If label information were decisive we would expect (B) and (C) to lie above (A), but the plot shows the opposite: the unsupervised PCA curve is on or above both supervised curves at every k, "
    "which is consistent with the P3 picture that the leading z-scored PCs already align with the class structure, and with each PC score pooling information from all 13 features while a selected subset discards the rest. "
    f"Using labels also has a cost: SFS reaches a CV accuracy of {P4['sfs_cv'][-1]:.4f} at k = 8 on only 124 training samples yet scores {f4(rr[8]['Wrapper'])} on test, a sign that greedy selection on noisy CV scores overfits the folds (e.g. it picks ash and magnesium, the two lowest-F features). "
    "(iii) One test sample is worth 1/54 ≈ 0.0185 and the binomial standard error at ~95% accuracy is √(0.95·0.05/54) ≈ 0.030, i.e. about 1.6 samples, "
    f"so differences of one or two samples (e.g. PCA vs filter at k = 5 and 8) are not meaningful; only the larger gaps at small k (k = 3: {round(rr[3]['PCA']*54)} vs {round(rr[3]['Wrapper']*54)} correct for PCA vs wrapper) are suggestive, and even these come from a single split, so the ranking should be treated as tentative without repeated cross-validation.", B))


def footer(c, d):
    c.saveState(); c.setFont("Helvetica", 8)
    c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"CS F320 — Assignment 2 — page {d.page}")
    c.restoreState()


out = ROOT / "report" / "FoDS_A2_Report.pdf"
SimpleDocTemplate(str(out), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.6 * cm,
                  bottomMargin=1.8 * cm, title="CS F320 Assignment 2 - PCA").build(s, onFirstPage=footer, onLaterPages=footer)
print("wrote", out)
