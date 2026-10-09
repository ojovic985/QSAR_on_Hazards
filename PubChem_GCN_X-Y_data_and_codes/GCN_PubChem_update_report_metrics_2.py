import re
import sys
import json
import numpy as np

# Absolute ordinal ranking rules (independent of matrix presentation layout)
GLOBAL_RANKS = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}

def parse_and_compute_metrics(cm_lines):
    """Dynamically parses the confusion matrix and calculates standard, 
    within-1, and within-1 balanced metrics.
    """
    header_found = False
    col_headers = []
    matrix_data = []
    row_labels = []
    
    for line in cm_lines:
        line = line.strip()
        if not line or "Predicted" in line:
            continue
        parts = line.split()
        if not parts:
            continue
            
        # Discover column layout headers
        if not header_found and "n.a." in parts and any(c in parts for c in ["A", "B", "C", "D", "E"]):
            col_headers = parts
            header_found = True
            continue
            
        if header_found:
            row_labels.append(parts[0])
            matrix_data.append([int(x) for x in parts[1:]])
            
    if not matrix_data or not col_headers:
        return 0.0, 0.0, 0.0, 0.0
        
    cm = np.array(matrix_data)
    total_n = int(np.sum(cm))
    if total_n == 0:
        return 0.0, 0.0, 0.0, 0.0
        
    within_1_count = 0
    na_row_sum = 0
    na_match_val = 0
    
    overall_row_recalls = []
    applicable_row_recalls = []
    
    for r_idx, true_label in enumerate(row_labels):
        row_sum = int(np.sum(cm[r_idx, :]))
        if row_sum == 0:
            continue
            
        is_true_na = (true_label == "n.a.")
        if is_true_na:
            na_row_sum = row_sum
            
        row_within_1_count = 0
        for c_idx, pred_label in enumerate(col_headers):
            is_pred_na = (pred_label == "n.a.")
            
            if is_true_na and is_pred_na:
                row_within_1_count += cm[r_idx, c_idx]
                na_match_val = cm[r_idx, c_idx]
            elif not is_true_na and not is_pred_na:
                if abs(GLOBAL_RANKS[true_label] - GLOBAL_RANKS[pred_label]) <= 1:
                    row_within_1_count += cm[r_idx, c_idx]
                    
        within_1_count += row_within_1_count
        row_recall = row_within_1_count / row_sum
        overall_row_recalls.append(row_recall)
        
        if not is_true_na:
            applicable_row_recalls.append(row_recall)
            
    within_1_band_accuracy = within_1_count / total_n
    
    applicable_n = total_n - na_row_sum
    applicable_within_1_count = within_1_count - na_match_val
    within_1_band_accuracy_applicable = (
        applicable_within_1_count / applicable_n if applicable_n > 0 else float("nan")
    )
    
    within_1_balanced_accuracy = np.mean(overall_row_recalls) if overall_row_recalls else 0.0
    within_1_balanced_accuracy_applicable = np.mean(applicable_row_recalls) if applicable_row_recalls else float("nan")
    
    return (
        within_1_band_accuracy, 
        within_1_band_accuracy_applicable, 
        within_1_balanced_accuracy, 
        within_1_balanced_accuracy_applicable
    )

def process_report(input_path, output_path):
    with open(input_path, "r", encoding="utf-8") as f: 
        content = f.read()
        
    splits = ["GCN - TRAINING SET", "GCN - VALIDATION SET", "GCN - EXTERNAL TEST SET"]
    metrics_map = {}
    
    # Step 1: Isolate splits and compute values
    for split in splits:
        pattern = rf"### {re.escape(split)} ###.*?Confusion Matrix \(Rows=True, Columns=Predicted\):\n(.*?)(?=\n-{{2,}}|\n={{2,}}|$)"
        match = re.search(pattern, content, re.DOTALL)
        if match:
            cm_text = match.group(1).strip().split("\n")
            w1, w1_app, w1_bal, w1_bal_app = parse_and_compute_metrics(cm_text)
            metrics_map[split] = (w1, w1_app, w1_bal, w1_bal_app)
        else: 
            metrics_map[split] = (0.0, 0.0, 0.0, 0.0)
            
    # Step 2: Update the summary performance text table columns
    table_pattern = r"(### GCN PERFORMANCE SUMMARY ###\n\s*)(Dataset.*?)(?=\n-{{2,}})"
    table_match = re.search(table_pattern, content, re.DOTALL)
    if table_match:
        lines = table_match.group(2).split("\n")
        header_line = lines[0]
        new_header = header_line.rstrip() + "  within_1_band_accuracy  within_1_band_accuracy_applicable  within_1_balanced_accuracy  within_1_balanced_accuracy_applicable"
        new_rows = []
        for row in lines[1:]:
            if not row.strip(): continue
            matched_split = next((s for s in splits if s in row), None)
            if matched_split:
                w1, w1_app, w1_bal, w1_bal_app = metrics_map[matched_split]
                new_rows.append(row.rstrip() + f"                 {w1:.6f}                           {w1_app:.6f}                     {w1_bal:.6f}                              {w1_bal_app:.6f}")
            else: 
                new_rows.append(row)
        content = content.replace(table_match.group(2), new_header + "\n" + "\n".join(new_rows))
        
    # Step 3: Inject values into the inline dict maps
    for split in splits:
        w1, w1_app, w1_bal, w1_bal_app = metrics_map[split]
        dict_pattern = rf"### {re.escape(split)} ###\nResults:\n(\{{.*?\}})"
        dict_match = re.search(dict_pattern, content)
        if dict_match:
            d_str = dict_match.group(1).replace("'", '"')
            try:
                d = json.loads(d_str)
                d["within_1_band_accuracy"] = w1
                d["within_1_band_accuracy_applicable"] = w1_app
                d["within_1_balanced_accuracy"] = w1_bal
                d["within_1_balanced_accuracy_applicable"] = w1_bal_app
                new_d = "{" + ", ".join([f"'{k}': {repr(v)}" if isinstance(v, str) else f"'{k}': {v}" for k, v in d.items()]) + "}"
                content = content.replace(dict_match.group(1), new_d)
            except: 
                pass
                
    with open(output_path, "w", encoding="utf-8") as f: 
        f.write(content)
    print(f"Successfully generated updated report file at: {output_path}")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python update_report_metrics.py <input_file> <output_file>")
    else:
        process_report(sys.argv[1], sys.argv[2])
