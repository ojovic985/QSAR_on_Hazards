# =====================================================================
# --- REWRITTEN LOGISTIC-PLS & XGBOOST MODEL DIAGNOSTICS REPORT -------
# =====================================================================
import numpy as np

print("\n" + "="*80)
print("     QSAR BINARY MODEL INFERENCE & MONDRIAN CONFORMAL PREDICTION REPORT")
print("="*80)

# --- 1. Global Performance Metrics Table ---
print(f"{'Performance Metric':<30} | {'Train':<10} | {'Test Set 1':<11} | {'Test Set 2 (AD)':<12} | {'CV (OOF)':<10}")
print("-" * 85)
print(f"{'Classification Accuracy':<30} | {m_tr['acc']:<10.4f} | {m_te['acc']:<11.4f} | {m_te2['acc']:<12.4f} | {accuracy_CV:<10.4f}")
print(f"{'Balanced Accuracy':<30} | {m_tr['ba']:<10.4f} | {m_te['ba']:<11.4f} | {m_te2['ba']:<12.4f} | {BalAcc_CV:<10.4f}")
print(f"{'Precision / PPV':<30} | {m_tr['pr']:<10.4f} | {m_te['pr']:<11.4f} | {m_te2['pr']:<12.4f} | {precision_CV:<10.4f}")
print(f"{'Recall / Sensitivity':<30} | {m_tr['re']:<10.4f} | {m_te['re']:<11.4f} | {m_te2['re']:<12.4f} | {recall_CV:<10.4f}")
print(f"{'Specificity / TNR':<30} | {m_tr['sp']:<10.4f} | {m_te['sp']:<11.4f} | {m_te2['sp']:<12.4f} | {specificity_CV:<10.4f}")
print(f"{'F1-Score / Dice Metric':<30} | {m_tr['f1']:<10.4f} | {m_te['f1']:<11.4f} | {m_te2['f1']:<12.4f} | {F1_CV:<10.4f}")
print(f"{'Area Under ROC (AUROC)':<30} | {AUROC_TR:<10.4f} | {AUROC_TEST:<11.4f} | {AUROC_TEST_2:<12.4f} | {AUROC_CV:<10.4f}")

# --- 2. Advanced Applicability Domain Profiles ---
print("\n" + "-" * 50)
print("APPLICABILITY DOMAIN (AD) LOGISTICS")
print("-" * 50)
print(f"Fraction of External Test Samples Retained within AD (La_mean) : {La_mean:.4f}")
print(f"Optimal Sequential Sequence Data Split Position Index        : {optimal_AD_test_split}")
print(f"Optimized Feature Search Parameter Geometries (Xcal shape)   : {Xcal.shape}")

# --- 3. Traditional Classification Confusion Matrices ---
print("\n" + "-" * 50)
print("MODEL CONFUSION MATRICES (Evaluated at Best Hard F1 Cutoff)")
print("-" * 50)
print(f"Determined Classification Logic Decision Probability Threshold : {final_threshold:.4f}")

def print_matrix_layout(title, tp, fn, fp, tn):
    print(f"\n[{title} Set Performance Summary]")
    print(f"          Predicted_Positive    Predicted_Negative")
    print(f"Actual_P  {int(tp):<21} {int(fn):<21} (TP | FN)")
    print(f"Actual_N  {int(fp):<21} {int(tn):<21} (FP | TN)")

print_matrix_layout("TRAINING (CALIBRATION)", m_tr['tp'], m_tr['fn'], m_tr['fp'], m_tr['tn'])
print_matrix_layout("CROSS-VALIDATION (OOF)", TP_CV, FN_CV, FP_CV, TN_CV)
print_matrix_layout("EXTERNAL TEST SET 1", m_te['tp'], m_te['fn'], m_te['fp'], m_te['tn'])
print_matrix_layout("EXTERNAL TEST SET 2 (AD FILTERED)", m_te2['tp'], m_te2['fn'], m_te2['fp'], m_te2['tn'])

# --- 4. Mathematically Rigorous Mondrian Conformal Prediction Engine Results ---
print("\n" + "-" * 50)
print(f"VALIDATED MONDRIAN CONFORMAL PREDICTOR ANALYSIS (Confidence Level: {100*(1-epsilon):.0f}%)")
print("-" * 50)
print(f"{'Dataset Split Domain':<30} | {'Overall Validity':<16} | {'Efficiency':<10} | {'Empty Sets':<10} | {'Multi-Sets':<10}")
print("-" * 85)

for group_name, cp_metrics in [("Cross-Validation CAL SET", cp_metrics_cv), 
                              ("EXTERNAL TEST SET 1", cp_metrics_test), 
                              ("EXTERNAL TEST SET 2", cp_metrics_test2)]:
    print(f"{group_name:<30} | {cp_metrics['overall_coverage']:^16.4f} | {cp_metrics['efficiency']:^10.4f} | {cp_metrics['empty_fraction']:^10.4f} | {cp_metrics['multi_fraction']:^10.4f}")

print("\nClass-Specific Empirical Validity Tracking (Nominal Minimum Limit Target: >= " + f"{1-epsilon:.2f})")
print("-" * 85)
for c in range(num_classes):
    cv_v   = cp_metrics_cv['class_coverage'][c]
    t1_v   = cp_metrics_test['class_coverage'][c]
    t2_v   = cp_metrics_test2['class_coverage'][c]
    
    cv_str   = f"{cv_v:.4f}" if not np.isnan(cv_v) else "NA"
    t1_str   = f"{t1_v:.4f}" if not np.isnan(t1_v) else "NA"
    t2_str   = f"{t2_v:.4f}" if not np.isnan(t2_v) else "NA"
    print(f"  Class label {c} -> Calibration CV: {cv_str:^6} | Test Set 1: {t1_str:^6} | Test Set 2 (AD): {t2_str:^6}")

# --- 5. Stability & Descriptor Feature Analysis ---
print("\n" + "-" * 50)
print("INTER-MODEL STABILITY & STATISTICAL PROFILE COEFFICIENTS")
print("-" * 50)
print(f"XGBoost Classifier Feature Selection : {final_feature_names}")
print(f"XGBoost Classifier Tree Node Weights Vector : {Importan}")
print(f"Vectorized Feature Selection Stability Index : {var_stab}")

print("\n[XGBoost Hyperparameter Tuning Engine Configuration]")
print(f"  n_estimators: {best_params['n_estimators']}  | max_depth: {best_params['max_depth']}")
print(f"  learning_rate: {best_params['learning_rate']} | gamma: {best_params['gamma']} | min_child_weight: {best_params['min_child_weight']}")

print(f"\n30-Fold Jackknife Profile Bias Estimation (Mean)  : {mean_bias:.6f}")
print(f"30-Fold Jackknife Profile Bias Estimation (Median): {median_bias:.6f}")

print(f"\nGoodness-of-Fit Chi-Square Test (Train Set)  : Statistic={CHI_TR.statistic:.4f}, p-value={CHI_TR.pvalue:.4e}")
print(f"Goodness-of-Fit Chi-Square Test (Test 1 Set) : Statistic={CHI_TEST.statistic:.4f}, p-value={CHI_TEST.pvalue:.4e}")
print(f"Goodness-of-Fit Chi-Square Test (Test 2 Set) : Statistic={CHI_TEST_2.statistic:.4f}, p-value={CHI_TEST_2.pvalue:.4e}")
print(f"Goodness-of-Fit Chi-Square Test (CV OOF Set)  : Statistic={CHI_CV.statistic:.4f}, p-value={CHI_CV.pvalue:.4e}")

print("\n" + "="*80)
print("REPORT COMPLETE")
print("="*80)


