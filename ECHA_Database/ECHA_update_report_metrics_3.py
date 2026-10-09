import re
import sys
import numpy as np

def parse_and_compute_metrics(cm_lines):
    """Parses the confusion matrix and calculates standard, applicable, 
    and balanced metrics dynamically adapting to 5-class or 6-class setups.
    """
    header_found = False
    col_headers = []
    matrix_data = []
    row_labels = []
    
    for line in cm_lines:
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if not parts:
            continue
            
        # Discover column layout headers
        if not header_found and any(p.startswith("Pred_C") for p in parts):
            col_headers = [p.replace("Pred_", "") for p in parts]
            header_found = True
            continue
            
        # Discover row labels and integer count data arrays
        if header_found and parts[0].startswith("Actual_C"):
            row_labels.append(parts[0].replace("Actual_", ""))
            matrix_data.append([int(x) for x in parts[1:]])
            
    if not matrix_data or not col_headers:
        return None
        
    cm = np.array(matrix_data)
    total_n = int(np.sum(cm))
    if total_n == 0:
        return None
        
    num_classes = len(col_headers)
    
    # DYNAMIC CONFIGURATION ENGINE: Setup ranks based on class topology
    if num_classes == 5:
        # 5-class system: C0=n.a.(0), C1=B(2), C2=C(3), C3=D(4), C4=E(5)
        # Class A (rank 1) does not exist. Distance between C1 and C0 is |2 - 0| = 2 (Miss)
        GLOBAL_RANKS = {"C0": 0, "C1": 2, "C2": 3, "C3": 4, "C4": 5}
        c0_label = "C0"
        miss_trigger_class = "C1" # In 5-class, C1 is B, so C1 -> C0 is a miss anyway due to distance
    elif num_classes == 6:
        # 6-class system: C0=n.a.(0), C1=A(1), C2=B(2), C3=C(3), C4=D(4), C5=E(5)
        GLOBAL_RANKS = {f"C{i}": i for i in range(6)}
        c0_label = "C0"
        miss_trigger_class = "C1" # In 6-class, C1 is A, so C1 -> C0 needs an explicit penalty in Applicable track
    else:
        # Fallback to standard sequential mapping for non-hazard setups
        GLOBAL_RANKS = {ch: idx for idx, ch in enumerate(col_headers)}
        c0_label = None
        miss_trigger_class = None
    
    # Accumulators for Universal strategy
    total_univ_hits = 0
    overall_row_recalls = []
    
    # Accumulators for Applicable strategy
    total_app_samples = 0
    total_app_hits = 0
    applicable_row_recalls = []
    
    for r_idx, true_label in enumerate(row_labels):
        if true_label not in GLOBAL_RANKS:
            continue
        true_rank = GLOBAL_RANKS[true_label]
        row_sum = int(np.sum(cm[r_idx, :]))
        if row_sum == 0:
            continue
            
        # ----------------------------------------------------
        # 1. UNIVERSAL STRATEGY (Continuous Linearity based on defined ranks)
        # ----------------------------------------------------
        univ_row_hits = 0
        for c_idx, pred_label in enumerate(col_headers):
            if pred_label not in GLOBAL_RANKS:
                continue
            pred_rank = GLOBAL_RANKS[pred_label]
            
            # Universal check: Distance <= 1
            if abs(true_rank - pred_rank) <= 1:
                univ_row_hits += cm[r_idx, c_idx]
                
        total_univ_hits += univ_row_hits
        overall_row_recalls.append(univ_row_hits / row_sum)
        
        # ----------------------------------------------------
        # 2. APPLICABLE STRATEGY
        # Rule: True n.a. (C0) is completely dropped from stats.
        # Rule: True A (C1 in 6-class) to Predicted n.a. (C0) is strictly a miss.
        # ----------------------------------------------------
        if c0_label and true_label == c0_label:
            continue  # Drop true n.a. entirely from the applicable track
            
        app_row_hits = 0
        for c_idx, pred_label in enumerate(col_headers):
            if pred_label not in GLOBAL_RANKS:
                continue
            
            # Specific 6-class rule: True A (C1) predicting n.a. (C0) is an explicit miss
            # (In 5-class, true B (C1) to n.a. (C0) is already missed by rank distance)
            if num_classes == 6 and true_label == miss_trigger_class and pred_label == c0_label:
                continue
                
            pred_rank = GLOBAL_RANKS[pred_label]
            if abs(true_rank - pred_rank) <= 1:
                app_row_hits += cm[r_idx, c_idx]
                
        total_app_samples += row_sum
        total_app_hits += app_row_hits
        applicable_row_recalls.append(app_row_hits / row_sum)
            
    # Calculate ultimate metric values
    within_1_band_accuracy = total_univ_hits / total_n
    within_1_balanced_accuracy = np.mean(overall_row_recalls) if overall_row_recalls else 0.0
    
    metrics = {
        "w1": within_1_band_accuracy,
        "w1_bal": within_1_balanced_accuracy,
        "w1_app": float("nan"),
        "w1_bal_app": float("nan"),
        "has_na": (c0_label is not None)
    }
    
    if c0_label:
        metrics["w1_app"] = (total_app_hits / total_app_samples if total_app_samples > 0 else float("nan"))
        metrics["w1_bal_app"] = (np.mean(applicable_row_recalls) if applicable_row_recalls else float("nan"))
        
    return metrics

def process_report(input_path, output_path):
    with open(input_path, "r", encoding="utf-8") as f: 
        content = f.read()
        
    splits_config = [
        {"name": "TRAINING SET", "pattern": r"(\[TRAIN Multiclass Confusion Matrix.*?\]\n)(.*?)(?=\n-{{2,}}|\n={{2,}}|\n\[|$)"},
        {"name": "CROSS-VALIDATION (OOF)", "pattern": r"(\[CV Multiclass Confusion Matrix.*?\]\n)(.*?)(?=\n-{{2,}}|\n={{2,}}|\n\[|$)"},
        {"name": "EXTERNAL TEST SET", "pattern": r"(\[TEST Multiclass Confusion Matrix.*?\]\n)(.*?)(?=\n-{{2,}}|\n={{2,}}|\n\[|$)"}
    ]
    
    for target in splits_config:
        match = re.search(target["pattern"], content, re.DOTALL)
        if match:
            header_part = match.group(1)
            cm_body_part = match.group(2)
            
            # Cleanly strip out legacy calculated blocks to avoid doubling strings during reruns
            clean_cm_body = re.sub(r"\nwithin_1_band_accuracy:.*?(?=\n|$)", "", cm_body_part, flags=re.DOTALL)
            clean_cm_body = re.sub(r"\nwithin_1_balanced_accuracy:.*?(?=\n|$)", "", clean_cm_body, flags=re.DOTALL)
            
            cm_text_lines = clean_cm_body.strip().split("\n")
            res = parse_and_compute_metrics(cm_text_lines)
            if res is None:
                continue
                
            if res["has_na"]:
                metrics_string = (
                    f"\nwithin_1_band_accuracy: {res['w1']:.6f} | "
                    f"within_1_band_accuracy_applicable: {res['w1_app']:.6f}\n"
                    f"within_1_balanced_accuracy: {res['w1_bal']:.6f} | "
                    f"within_1_balanced_accuracy_applicable: {res['w1_bal_app']:.6f}\n"
                )
            else:
                metrics_string = (
                    f"\nwithin_1_band_accuracy: {res['w1']:.6f}\n"
                    f"within_1_balanced_accuracy: {res['w1_bal']:.6f}\n"
                )
            
            old_block = header_part + cm_body_part
            new_block = header_part + clean_cm_body.rstrip() + "\n" + metrics_string
            content = content.replace(old_block, new_block)
                
    with open(output_path, "w", encoding="utf-8") as f: 
        f.write(content)
    print(f"Successfully generated updated metrics inside file layout: {output_path}")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python update_report_metrics.py <input_file> <output_file>")
    else:
        process_report(sys.argv[1], sys.argv[2])


