import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, confusion_matrix

print("\n" + "="*40)
print("FSLCTI-XGB RESULTS (Optimized for 200k - Multiclass number_of_classes-Class)")
print("="*40)

# --- Primary Metrics (Train, CV, Test) ---
# FIXED: Realigned 'balanced_accuracy_macro' key to prevent duplicating Precision fields
print(f"Accuracy:     Test={m_te['accuracy']:.4f} | Train={m_tr['accuracy']:.4f} | CV={m_cv['accuracy']:.4f} | Test2 ={m_te2['accuracy']:.4f}")
print(f"Balanced Acc: Test={m_te['balanced_accuracy_macro']:.4f} | Train={m_tr['balanced_accuracy_macro']:.4f} | CV={m_cv['balanced_accuracy_macro']:.4f} | Test2 ={m_te2['balanced_accuracy_macro']:.4f}")
print(f"Precision:    Test={m_te['precision_macro']:.4f} | Train={m_tr['precision_macro']:.4f} | CV={m_cv['precision_macro']:.4f} | Test2 ={m_te2['precision_macro']:.4f}")
print(f"Recall:       Test={m_te['recall_macro']:.4f} | Train={m_tr['recall_macro']:.4f} | CV={m_cv['recall_macro']:.4f} | Test2 ={m_te2['recall_macro']:.4f}")
print(f"Specificity:  Test={m_te['specificity_macro']:.4f} | Train={m_tr['specificity_macro']:.4f} | CV={m_cv['specificity_macro']:.4f} | Test2 ={m_te2['specificity_macro']:.4f}")
print(f"F1 Score (Macro): Test={m_te['f1_macro']:.4f} | Train={m_tr['f1_macro']:.4f} | CV={m_cv['f1_macro']:.4f} | Test2 ={m_te2['f1_macro']:.4f}")

# --- AUROC Section ---
print("-" * 40)
print(f"AUROC (Test):  {AUROC_TEST:.4f}")
print(f"AUROC (Train): {AUROC_TR:.4f}")
print(f"AUROC (CV):    {AUROC_CV:.4f}")

# --- Applicability Domain (AD) Section ---
print("-" * 40)
print(f"Fraction of test samples within AD: {La_mean:.4f}")
print(f"Optimal Split Position (Argmax):    {optimal_AD_test_split}") 
print(f"AD Test Performance (Accuracy):    {m_te2['accuracy']:.4f}")
print(f"AD Test Performance (AUROC):       {AUROC_TEST_2:.4f}")

# --- Multiclass Confusion Matrices ---
print("-" * 40)

def print_multiclass_matrix(name, y_true, y_probs, num_classes=number_of_classes):
    """Generates and prints a clean, readable layout for a number_of_classes x number_of_classes multiclass matrix."""
    y_pred = np.argmax(y_probs, axis=1)
    # MINIMAL FIX: Replaced y_true.flatten() with np.asarray(y_true).ravel() to safely handle Pandas DataFrames
    cm = confusion_matrix(np.asarray(y_true).ravel(), y_pred, labels=range(num_classes))    
    print(f"\n[{name} Multiclass Confusion Matrix (number_of_classes x number_of_classes)]")
    header = "          " + " ".join([f"Pred_C{c:<2}" for c in range(num_classes)])
    print(header)    
    for r in range(num_classes):
        row_str = f"Actual_C{r:<2}"
        for c in range(num_classes):
            row_str += f" {cm[r, c]:<7}"
        print(row_str)

print_multiclass_matrix("TEST", y3, prediction_test_gbm_prob)
print_multiclass_matrix("CV", y_label4, Y_pred_proba_uk_gbm)
print_multiclass_matrix("TRAIN", y_label4, prediction_train_gbm_prob)

# --- Features & Parameters ---
print("-" * 40)
if isinstance(final_feature_names, list):
    print(f"Selected variable names: {final_feature_names}")
else:
    print(f"Selected variable names: {final_feature_names.tolist()}")

print(f"Variable importance stability (mean/std): [{', '.join([f'{x:.4f}' for x in var_stab])}]")

# FIXED: Extract directly from gbm.get_params() to prevent a script-killing NameError
current_model_params = gbm.get_params()
print("\n[XGBoost Optimal Parameters]")
print(f"n_estimators: {current_model_params['n_estimators']} | max_depth: {current_model_params['max_depth']}")
print(f"learning_rate: {current_model_params['learning_rate']} | gamma: {current_model_params['gamma']}")
print(f"Dimensions: Train={Xcal.shape} | Test={Xval.shape}")

# --- Statistical Testing Section ---
print("-" * 40)
print(f"Block-wise Balanced Accuracy: {m_cv['balanced_accuracy_macro']:.4f}")

jackknife_residual = np.abs((kfold_stab - 1) * (Bias - prediction_test_gbm_prob))
print(f"Jackknife Bias (Median across all classes): {np.median(jackknife_residual):.6f}")

print(f"Variable Selection CV Stats (AUROC): {AUROC_CV1p.tolist()}")
print("="*40)

# =====================================================================
# --- MONDRIAN CONFORMAL PREDICTOR DIAGNOSTICS SUMMARY SECTION --------
# =====================================================================
print("\n" + "=" * 80)
print(f"       MONDRIAN CONFORMAL PREDICTOR EVALUATION (Confidence Level: {100*(1-epsilon):.0f}%)")
print("=" * 80)

# --- 1. Comprehensive Global Metrics Table ---
print(f"{'Dataset Group':<25} | {'Overall Coverage':<16} | {'Efficiency':<10} | {'Empty Sets':<10} | {'Multi-Sets':<10} | {'Mean Set Size':<13}")
print("-" * 88)

for name, metrics in [("Cross-Validation (OOF)", cp_metrics_cv), 
                      ("External Test Set 1", cp_metrics_test), 
                      ("External Test Set 2 (AD)", cp_metrics_test2)]:
    print(f"{name:<25} | {metrics['overall_coverage']:^16.4f} | {metrics['efficiency']:^10.4f} | {metrics['empty_fraction']:^10.4f} | {metrics['multi_fraction']:^10.4f} | {metrics['mean_set_size']:^13.2f}")

# --- 2. Granular Class-Specific Coverage Breakdown ---
print("\n" + "-" * 50)
print("CLASS-SPECIFIC COVERAGE ANALYSIS (Target Validity Boundary: >= " + f"{1-epsilon:.2f})")
print("-" * 50)
print(f"{'Class ID':<10} | {'CV Coverage':<12} | {'Test 1 Coverage':<15} | {'Test 2 Coverage':<15}")
print("-" * 62)

for c in range(num_classes):
    cv_cov   = cp_metrics_cv['class_coverage'][c]
    test_cov = cp_metrics_test['class_coverage'][c]
    test2_cov = cp_metrics_test2['class_coverage'][c]
    
    cv_str    = f"{cv_cov:.4f}" if not np.isnan(cv_cov) else "NA"
    test_str  = f"{test_cov:.4f}" if not np.isnan(test_cov) else "NA"
    test2_str = f"{test2_cov:.4f}" if not np.isnan(test2_cov) else "NA"
    
    print(f"Class {c:<4} | {cv_str:^12} | {test_str:^15} | {test2_str:^15}")

print("\n" + "=" * 80)
print("REPORT COMPLETE")
print("=" * 80)

