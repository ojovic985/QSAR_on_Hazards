import numpy as np
from sklearn.metrics import roc_auc_score

print("\n" + "="*50)
print("PLS-LOGISTIC REGRESSION RESULTS (200k Optimized)")
print("="*50)

# --- 1. Primary Metrics (Vectorized Results) ---
print(f"Accuracy:        Test={m_te['acc']:.4f} | Train={m_tr['acc']:.4f} | CV={CV['acc']:.4f}")
print(f"Balanced Acc:    Test={m_te['ba']:.4f}  | Train={m_tr['ba']:.4f}  | CV={CV['ba']:.4f}")
print(f"Precision:       Test={m_te['pr']:.4f}  | Train={m_tr['pr']:.4f}  | CV={CV['pr']:.4f}")
print(f"Recall:          Test={m_te['re']:.4f}  | Train={m_tr['re']:.4f}  | CV={CV['re']:.4f}")
print(f"Specificity:     Test={m_te['sp']:.4f}  | Train={m_tr['sp']:.4f}  | CV={CV['sp']:.4f}")
print(f"F1 Score (Dice): Test={m_te['f1']:.4f}  | Train={m_tr['f1']:.4f}  | CV={CV['f1']:.4f}")

# --- 2. AUROC Section ---
print("-" * 50)
print(f"AUROC (Test):  {AUROC_TEST:.4f}")
print(f"AUROC (Train): {AUROC_TR:.4f}")
print(f"AUROC (CV):    {AUROC_CV:.4f}")

# --- 3. Confusion Matrices (Formatted) ---
print("-" * 50)
print(f"Binary Threshold (argmax F1): {final_threshold:.4f}")

def print_pls_matrix(name, tp, fn, fp, tn):
    print(f"\n[{name} Confusion Matrix]")
    print(f"          Pred_P   Pred_N")
    print(f"Actual_P  {int(tp):<8} {int(fn):<8} (TP | FN)")
    print(f"Actual_N  {int(fp):<8} {int(tn):<8} (FP | TN)")

print_pls_matrix("TEST", m_te['tp'], m_te['fn'], m_te['fp'], m_te['tn'])
print_pls_matrix("CV", CV['tp'], CV['fn'], CV['fp'], CV['tn'])
print_pls_matrix("TRAIN", m_tr['tp'], m_tr['fn'], m_tr['fp'], m_tr['tn'])

# --- 4. PLS Specific Parameters ---
print("-" * 50)
print(f"Number of PLS components used: {best_ncomp + 1}")
print(f"Logistic Intercept: {logitParams2[0]:.6f}")
print(f"Standard Errors (Intercept + Comps): {Stand_error_of_logitParams2.tolist()}")

# --- 5. Variable Importance & Stability ---
print("-" * 50)
print(f"Variable Names: {final_feature_names}")
print(f"PLS-Log Regression Coefficients (Importan):")
print(Importan.tolist())
print(f"\nVariable Stabilities (Mean/Std):")
print(var_stab2.tolist())

# --- 6. Statistical Significance ---
print("-" * 50)
print(f"Chi-Square Test (Test Set): Stat={CHI_TEST.statistic:.2f}, p={CHI_TEST.pvalue:.4e}")
print(f"Chi-Square Test (CV Set):   Stat={CHI_CV.statistic:.2f}, p={CHI_CV.pvalue:.4e}")

# --- 7. Jackknife Bias (30-fold) ---
# Bias was calculated in the stability loop (mean of 30 models)
jk_bias = np.abs((kfold_stab - 1) * (Bias - Y_pred_val_proba[:, 1]))
print(f"Jackknife Bias (Median): {np.median(jk_bias):.6f}")
print(f"Jackknife Bias (Mean):   {np.mean(jk_bias):.6f}")


