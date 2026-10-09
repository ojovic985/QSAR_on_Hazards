import re
import sys
import json
import numpy as np

def determine_classes_and_ranks(num_cols):
    """Dynamically sets up class labels and exact ordinal coordinate values 
    based on confusion matrix dimensions.
    """
    if num_cols == 4:
        classes = ["B", "C", "D", "E"]
        ranks = {"B": 1, "C": 2, "D": 3, "E": 4}
    elif num_cols == 5:
        # 5-class system: n.a.(0), B(2), C(3), D(4), E(5) -> Rank 1 is skipped.
        # Universal distance rule naturally handles |B - n.a.| = 2 as a miss!
        classes = ["n.a.", "B", "C", "D", "E"]
        ranks = {"n.a.": 0, "B": 2, "C": 3, "D": 4, "E": 5}
    elif num_cols == 6:
        # 6-class system: n.a.(0), A(1), B(2), C(3), D(4), E(5)
        classes = ["n.a.", "A", "B", "C", "D", "E"]
        ranks = {"n.a.": 0, "A": 1, "B": 2, "C": 3, "D": 4, "E": 5}
    else:
        raise ValueError(f"Unsupported confusion matrix structure: {num_cols} elements.")
    return classes, ranks

def parse_nested_matrix(matrix_text):
    """Cleans and loads the multi-line bracketed array text block into a numpy array."""
    cleaned = matrix_text.strip().replace('\n', '').replace(' ', '')
    cleaned = re.sub(r',+', ',', cleaned)
    cleaned = cleaned.replace('[,', '[').replace(',]', ']')
    
    if '][' not in cleaned and ',' not in cleaned:
        cleaned = re.sub(r'(?<=\d)\s+(?=\d)', ',', matrix_text.strip())
        cleaned = cleaned.replace('\n', '').replace(' ', '')
    
    try:
        matrix_data = json.loads(cleaned)
        return np.array(matrix_data)
    except Exception:
        rows = re.findall(r'\[([^[\]]+)\]', matrix_text)
        matrix_data = []
        for r in rows:
            if r.strip():
                matrix_data.append([int(x) for x in r.split()])
        return np.array(matrix_data)

def calculate_all_metrics(cm):
    """Calculates all 4 target metrics dynamically using shape-deduced ranking logic."""
    num_rows, num_cols = cm.shape
    if num_rows != num_cols:
        return 0.0, 0.0, 0.0, 0.0
        
    classes, GLOBAL_RANKS = determine_classes_and_ranks(num_cols)
    total_n = int(np.sum(cm))
    if total_n == 0:
        return 0.0, 0.0, 0.0, 0.0
        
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
        # Rule: True A (in 6-class system) to Predicted n.a. is strictly a miss.
        # ----------------------------------------------------
        if true_label == "n.a.":
            continue  # Drop true n.a. rows entirely from the applicable tracking universe
            
        app_row_hits = 0
        for c_idx, pred_label in enumerate(classes):
            if pred_label not in GLOBAL_RANKS:
                continue
                
            # Specific 6-class rule: True A predicting n.a. is explicitly a miss (No)
            if num_cols == 6 and true_label == "A" and pred_label == "n.a.":
                continue
                
            pred_rank = GLOBAL_RANKS[pred_label]
            if abs(true_rank - pred_rank) <= 1:
                app_row_hits += cm[r_idx, c_idx]
                
        total_app_samples += row_sum
        total_app_hits += app_row_hits
        applicable_row_recalls.append(app_row_hits / row_sum)
        
    w1 = total_univ_hits / total_n
    w1_bal = np.mean(universal_row_recalls) if universal_row_recalls else 0.0
    
    w1_app = (total_app_hits / total_app_samples) if total_app_samples > 0 else float('nan')
    w1_bal_app = np.mean(applicable_row_recalls) if applicable_row_recalls else float('nan')
    
    return w1, w1_app, w1_bal, w1_bal_app

def process_report(input_path, output_path):
    with open(input_path, "r", encoding="utf-8") as f:
        content = f.read()
        
    splits = ["GCN - TRAINING SET", "GCN - VALIDATION SET", "GCN - EXTERNAL TEST SET"]
    metrics_map = {}
    
    # Step 1: Find bracketed confusion matrices and compute metrics
    for split in splits:
        pattern = rf"### {re.escape(split)} ###.*?Confusion Matrix:\n(\[\[.*?\]\])"
        match = re.search(pattern, content, re.DOTALL)
        if match:
            cm = parse_nested_matrix(match.group(1))
            w1, w1_app, w1_bal, w1_bal_app = calculate_all_metrics(cm)
            metrics_map[split] = (w1, w1_app, w1_bal, w1_bal_app)
        else:
            metrics_map[split] = (0.0, 0.0, 0.0, 0.0)
            
    # Step 2: Inject values into the text summary table block
    table_pattern = r"(### GCN PERFORMANCE SUMMARY ###\n\s*)(Dataset.*?)(?=\n-{{2,}})"
    table_match = re.search(table_pattern, content, re.DOTALL)
    if table_match:
        lines = table_match.group(2).split("\n")
        header_line = lines[0]
        
        # Wipe clean legacy appended columns during updates to prevent long appended text lines
        clean_header = re.sub(r"\s+within_1_.*$", "", header_line)
        new_header = clean_header.rstrip() + "  within_1_band_accuracy  within_1_band_accuracy_applicable  within_1_balanced_accuracy  within_1_balanced_accuracy_applicable"
        
        new_rows = []
        for row in lines[1:]:
            if not row.strip(): 
                continue
            # Strip previous trailing manual metric prints if running multiple times on the same data
            clean_row = re.sub(r"(\s+\d+\.\d{6}){4}\s*$", "", row)
            matched_split = next((s for s in splits if s in clean_row), None)
            
            if matched_split:
                w1, w1_app, w1_bal, w1_bal_app = metrics_map[matched_split]
                new_rows.append(clean_row.rstrip() + f"                 {w1:.6f}                           {w1_app:.6f}                     {w1_bal:.6f}                              {w1_bal_app:.6f}")
            else:
                new_rows.append(clean_row)
        content = content.replace(table_match.group(2), new_header + "\n" + "\n".join(new_rows))
        
    # Step 3: Inject values into inline dictionary results blocks
    for split in splits:
        w1, w1_app, w1_bal, w1_bal_app = metrics_map[split]
        dict_pattern = rf"### {re.escape(split)} ###\nResults:\n(\{{.*?\}})"
        dict_match = re.search(dict_pattern, content)
        if dict_match:
            try:
                # Use a resilient regex key wiper instead of raw json.loads to protect dictionary formatting types
                d_str = dict_match.group(1)
                
                # Strip out old properties cleanly to prevent trailing duplication fields
                keys_to_clean = [
                    'within_1_band_accuracy', 'within_1_band_accuracy_applicable',
                    'within_1_balanced_accuracy', 'within_1_balanced_accuracy_applicable'
                ]
                for key in keys_to_clean:
                    d_str = re.sub(rf",\s*{repr(key)}:\s*[^,}}]+", "", d_str)
                    d_str = re.sub(rf"{repr(key)}:\s*[^,}}]+,\s*", "", d_str)
                
                # Append updated numbers cast explicitly as native floats to bypass numpy type wrapping formats
                items_to_append = [
                    f"'within_1_band_accuracy': {float(w1):.6f}",
                    f"'within_1_band_accuracy_applicable': {float(w1_app):.6f}",
                    f"'within_1_balanced_accuracy': {float(w1_bal):.6f}",
                    f"'within_1_balanced_accuracy_applicable': {float(w1_bal_app):.6f}"
                ]
                
                new_d = d_str.rstrip("}") + ", " + ", ".join(items_to_append) + "}"
                content = content.replace(dict_match.group(1), new_d)
            except Exception:
                pass
                
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"Successfully modified the report structure. Clean file saved at: {output_path}")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python update_nested_report_metrics.py <input_file> <output_file>")
    else:
        process_report(sys.argv[1], sys.argv[2])


