"""Run every problem of FoDS Assignment 2 in order."""
import p1_pca_first_principles, p2_variance_vs_k, p3_preprocessing, p4_pca_vs_selection

for mod in (p1_pca_first_principles, p2_variance_vs_k, p3_preprocessing, p4_pca_vs_selection):
    mod.main()
    print()
