# =====================================================================
# --- REWRITTEN MULTICLASS PLS-LOGISTIC REGRESSION REPORT -------------
# =====================================================================
import numpy as np

print("\n" + "="*80)
print("MULTICLASS PLS-MULTINOMIAL LOGISTIC REGRESSION DIAGNOSTICS REPORT")
print("="*80)

print(f"Variable names/total processed count: {Xcal.shape[1]} features")
print("-" * 50)

# --- 1. Global Macro-Averaged Performance Analytics ---
print(f"{'Metric (Macro Unweighted Average)':<40} | {'Train':<10} | {'Test 1':<10} | {'CV (OOF)':<10}")
print("-" * 79)
print(f"{'Global Classification Accuracy':<40} | {accuracy_TR:<10.4f} | {accuracy_TE:<10.4f} | {accuracy_CV:<10.4f}")
print(f"{'Balanced Accuracy (Macro)':<40} | {BalAcc_TR:<10.4f} | {BalAcc_TEST:<10.4f} | {BalAcc_CV:<10.4f}")
print(f"{'Precision (Macro)':<40} | {precision_TR:<10.4f} | {precision_TEST:<10.4f} | {precision_CV:<10.4f}")
print(f"{'Recall/Sensitivity (Macro)':<40} | {recall_TR:<10.4f} | {recall_TEST:<10.4f} | {recall_CV:<10.4f}")
print(f"{'Specificity (Macro)':<40} | {specificity_TR:<10.4f} | {specificity_TEST:<10.4f} | {specificity_CV:<10.4f}")
print(f"{'F1-Score / Dice Metric (Macro)':<40} | {F1_TR:<10.4f} | {F1_TEST:<10.4f} | {F1_CV:<10.4f}")
print(f"{'Area Under ROC Curve (AUROC Macro)':<40} | {AUROC_TR:<10.4f} | {AUROC_TEST:<10.4f} | {AUROC_CV:<10.4f}")

# --- 2. Multiclass Confusion Matrix Projections ---
print("\n" + "-" * 50)
print("MULTICLASS DIAGNOSTIC CONFUSION MATRICES (Rows=Actual, Columns=Predicted)")
print("-" * 50)

for name, matrix in [("EXTERNAL TEST SET", cm_test), 
                      ("CROSS-VALIDATION (OOF)", cm_cv), 
                      ("TRAINING SET", cm_train)]:
    print(f"\n[{name}]")
    # FIXED: Re-enforced proper scalar integer lookup using the shared num_classes variable instead of old tuple properties
    header_str = "        " + "".join([f"Pred_{c:<4}" for c in range(num_classes)])
    print(header_str)
    for r in range(num_classes):
        row_str = f"Actual_{r} " + "".join([f"{matrix[r, c]:<9}" for c in range(num_classes)])
        print(row_str)

# --- 3. Latent Coordinate Engine Coefficients & Block Errors ---
print("\n" + "-" * 50)
print("LATENT COORDINATE MODEL COEFFICIENTS & ASYMPTOTIC STANDARD ERRORS")
print("-" * 50)
print(f"Number of PLS components used: {best_ncomp_multiclass + 1}")

# logitParams2 shape: (num_classes, n_latent_components + 1)
for c in range(num_classes):
    print(f"\n[Class Label {c} Irritation Hazard Boundary]")
    print(f"  Intercept parameter coefficient: {logitParams2[c, 0]:.4f}")
    print(f"  Latent Component Coefficients : {np.array2string(logitParams2[c, 1:], precision=4)}")
    print(f"  Parameter Standard Errors (SE): {np.array2string(Stand_error_of_logitParams2[c, :], precision=4)}")

print("\n" + "-" * 50)
print("PROJECTED FEATURE IMPORTANCE & STABILITY VECTORS (First 5 Descriptors Highlighted)")
print("-" * 50)
print(f"Projected PLS-Log Coefficient Vectors Shape: {Importan_multi.shape}")
for c in range(num_classes):
    feat_slice = Importan_multi[c, :5]
    print(f"  Class {c} Global Importance Vector (Top 5 features): {np.array2string(feat_slice, precision=4)}")

print(f"Vectorized Feature Stabilities Vector (Top 5)       : {np.array2string(var_stab2[:5], precision=4)}")

# --- 4. Sample Distribution Spaces ---
print("\n" + "-" * 50)
print("DATA SET MATRIX GEOMETRIES")
print("-" * 50)
print(f"Training / Calibration Matrix Dimensions : {Xcal.shape}")
print(f"External Test Set Evaluation Matrix Shape: {Xval.shape}")

# --- 5. Goodness-of-Fit Distribution Tests ---
print("\n" + "-" * 50)
print("GLOBAL GOODNESS-OF-FIT PROFILE DISTRIBUTION TESTS (Chi-Square)")
print("-" * 50)
print(f"Chi-Square Test Significance (Training Set)      : Statistic={CHI_TR.statistic:.4f}, p-value={CHI_TR.pvalue:.4f}")
print(f"Chi-Square Test Significance (External Test Set) : Statistic={CHI_TEST.statistic:.4f}, p-value={CHI_TEST.pvalue:.4f}")

# --- 6. Jackknife Multiclass Stability & Bias Tracking ---
print("\n" + "-" * 50)
print("30-FOLD JACKKNIFE BIAS DISTRIBUTION STABILITY ESTIMATION")
print("-" * 76)
print(f"{'Class ID':<10} | {'Mean Sample Jackknife Bias':<30} | {'Median Sample Jackknife Bias':<30}")
print("-" * 76)
for c in range(num_classes):
    print(f"Class {c:<4} | {mean_bias_multi[c]:^30.6f} | {median_bias_multi[c]:^30.6f}")

print("\n" + "="*80)
print("END OF MULTICLASS PLS MODEL INFERENCE REPORT")
print("="*80)
