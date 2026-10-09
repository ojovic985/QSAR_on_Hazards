import sys
import re
import ast
import json
import numpy as np

def compute_four_metrics(classes, matrix_data):
    """Calculates all 4 within-1 metrics dynamically based on the 
    detected class structure (5-class or 6-class).
    """
    cm = np.array(matrix_data)
    total_n = int(np.sum(cm))
    if total_n == 0:
        return 0, 0, 0, 0
        
    num_classes = len(classes)
    
    # DYNAMIC CONFIGURATION ENGINE: Setup ranks based on class layout names
    if num_classes == 5 and "A" not in classes:
        # 5-class system: n.a.(0), B(2), C(3), D(4), E(5) -> Distance |B - n.a.| = 2 (Miss)
        GLOBAL_RANKS = {"n.a.": 0, "B": 2, "C": 3, "D": 4, "E": 5}
        na_label = "n.a."
        miss_trigger_class = "B" # Distance ensures this is a miss universally
    else:
        # 6-class system default: n.a.(0), A(1), B(2), C(3), D(4), E(5)
        GLOBAL_RANKS = {"n.a.": 0, "A": 1, "B": 2, "C": 3, "D": 4, "E": 5}
        na_label = "n.a."
        miss_trigger_class = "A" # Explicit penalty needed for Applicable track
        
    # Accumulators for Universal strategy
    total_univ_hits = 0
    universal_row_recalls = []
    
    # Accumulators for Applicable strategy
    total_app_samples = 0
    total_app_hits = 0
    applicable_row_recalls = []
    
    for r_idx, true_label in enumerate(classes):
        if true_label not in GLOBAL_RANKS:
            continue
        true_rank = GLOBAL_RANKS[true_label]
        row_sum = int(np.sum(cm[r_idx, :]))
        if row_sum == 0:
            continue
            
        # ----------------------------------------------------
        # 1. UNIVERSAL STRATEGY (Continuous Linearity based on ranks)
        # ----------------------------------------------------
        univ_row_hits = 0
        for c_idx, pred_label in enumerate(classes):
            if pred_label not in GLOBAL_RANKS:
                continue
            pred_rank = GLOBAL_RANKS[pred_label]
            
            if abs(true_rank - pred_rank) <= 1:
                univ_row_hits += cm[r_idx, c_idx]
                
        total_univ_hits += univ_row_hits
        universal_row_recalls.append(univ_row_hits / row_sum)
        
        # ----------------------------------------------------
        # 2. APPLICABLE STRATEGY
        # Rule: True n.a. is completely dropped from stats.
        # Rule: True A (in 6-class) to Predicted n.a. is strictly a miss.
        # ----------------------------------------------------
        if true_label == na_label:
            continue  # Drop true n.a. entirely from the applicable track
            
        app_row_hits = 0
        for c_idx, pred_label in enumerate(classes):
            if pred_label not in GLOBAL_RANKS:
                continue
                
            # Specific 6-class rule: True A predicting n.a. is an explicit miss
            if num_classes == 6 and true_label == miss_trigger_class and pred_label == na_label:
                continue
                
            pred_rank = GLOBAL_RANKS[pred_label]
            if abs(true_rank - pred_rank) <= 1:
                app_row_hits += cm[r_idx, c_idx]
                
        total_app_samples += row_sum
        total_app_hits += app_row_hits
        applicable_row_recalls.append(app_row_hits / row_sum)
        
    w1_acc = total_univ_hits / total_n
    w1_bal = np.mean(universal_row_recalls) if universal_row_recalls else 0.0
    w1_acc_app = total_app_hits / total_app_samples if total_app_samples > 0 else 0.0
    w1_bal_app = np.mean(applicable_row_recalls) if applicable_row_recalls else 0.0
    
    return w1_acc, w1_acc_app, w1_bal, w1_bal_app

def process_log_report(input_file, output_file):
    with open(input_file, "r", encoding="utf-8") as f:
        content = f.read()

    # Locate each distinct dataset block partition inside the report layout
    sections = ["TRAINING SET", "VALIDATION SET", "EXTERNAL TEST SET"]
    
    for sect in sections:
        # Pattern captures the entire header region up to the next structural divider segment
        pattern = r"(### GCN - " + sect + r" ###\nResults:\n)(\{.*?\}\n)(.*?)(?=\n-{2,}|\n={2,}|\n###|$)"
        match = re.search(pattern, content, re.DOTALL)
        
        if match:
            prefix = match.group(1)
            results_dict_str = match.group(2).strip()
            matrix_block_str = match.group(3)
            
            # --- Parse and clean out pre-existing parameters if present to safeguard reruns ---
            try:
                metrics_dict = ast.literal_eval(results_dict_str)
            except Exception:
                continue
                
            keys_to_clean = [
                'within_1_band_accuracy', 'within_1_band_accuracy_applicable',
                'within_1_balanced_accuracy', 'within_1_balanced_accuracy_applicable'
            ]
            for key in keys_to_clean:
                metrics_dict.pop(key, None)
                
            # --- Extract Confusion Matrix Structure ---
            matrix_lines = matrix_block_str.strip().split("\n")
            classes = []
            matrix_data = []
            
            header_found = False
            for line in matrix_lines:
                line = line.strip()
                if not line or "Confusion Matrix" in line:
                    continue
                parts = line.split()
                
                # First data-filled non-empty line without numbers establishes our target columns
                if not header_found and not parts[0].replace('.', '', 1).isdigit():
                    classes = parts
                    header_found = True
                    continue
                    
                if header_found and len(parts) > 1:
                    # Collect numerical matrix counts discarding row text markers
                    matrix_data.append([int(x) for x in parts[1:]])
                    
            if not classes or not matrix_data:
                continue
                
            # Run metric calculations
            w1, w1_app, w1_bal, w1_bal_app = compute_four_metrics(classes, matrix_data)
            
            # Append parameters back into dictionaries natively
            metrics_dict['within_1_band_accuracy'] = w1
            metrics_dict['within_1_band_accuracy_applicable'] = w1_app
            metrics_dict['within_1_balanced_accuracy'] = w1_bal
            metrics_dict['within_1_balanced_accuracy_applicable'] = w1_bal_app
            
            # FIXED: Forces numpy numeric objects into standard floats and structures decimals cleanly
            formatted_items = []
            for k, v in metrics_dict.items():
                if isinstance(v, (float, np.floating)):
                    formatted_items.append(f"{repr(k)}: {float(v):.6f}")
                else:
                    formatted_items.append(f"{repr(k)}: {repr(v)}")
            new_dict_str = "{" + ", ".join(formatted_items) + "}\n"
            
            # Apply content substitution swap cleanly
            old_full_block = match.group(0)
            new_full_block = prefix + new_dict_str + matrix_block_str
            content = content.replace(old_full_block, new_full_block)

    with open(output_file, "w", encoding="utf-8") as f:
        f.write(content)
        
    print(f"Successfully processed all dataset partitions. Updated report saved to: {output_file}")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python update_txt_results.py <input_report.txt> <output_report.txt>")
    else:
        process_log_report(sys.argv[1], sys.argv[2])

