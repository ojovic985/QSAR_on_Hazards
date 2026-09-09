import sys
import pandas as pd
import numpy as np

# Global structural coordinate tracking
GLOBAL_RANKS = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}
CLASSES = ["n.a.", "A", "B", "C", "D", "E"]

def compute_balanced_metrics(sub_df):
    """Calculates row-level within-1 recalls and averages them into macro balances."""
    overall_row_recalls = []
    applicable_row_recalls = []
    
    for _, row in sub_df.iterrows():
        true_label = str(row["True Class"]).strip()
        row_sum = sum(int(row[c]) for c in CLASSES if c in row)
        
        if row_sum == 0:
            continue  # Avoid division by zero for unrepresented rows
            
        is_true_na = (true_label == "n.a.")
        row_within_1_count = 0
        
        for pred_label in CLASSES:
            if pred_label not in row:
                continue
            val = int(row[pred_label])
            is_pred_na = (pred_label == "n.a.")
            
            # Application of distance validation logic
            if is_true_na and is_pred_na:
                row_within_1_count += val
            elif not is_true_na and not is_pred_na:
                if abs(GLOBAL_RANKS[true_label] - GLOBAL_RANKS[pred_label]) <= 1:
                    row_within_1_count += val
                    
        row_recall = row_within_1_count / row_sum
        overall_row_recalls.append(row_recall)
        
        if not is_true_na:
            applicable_row_recalls.append(row_recall)
            
    w1_bal = np.mean(overall_row_recalls) if overall_row_recalls else 0.0
    w1_bal_app = np.mean(applicable_row_recalls) if applicable_row_recalls else float('nan')
    return w1_bal, w1_bal_app

def main():
    if len(sys.argv) < 4:
        print("Usage: python update_metrics_csv.py <matrix_csv> <summary_csv> <output_csv>")
        sys.exit(1)
        
    matrix_path = sys.argv[1]
    summary_path = sys.argv[2]
    output_path = sys.argv[3]
    
    # 1. Read input configuration datasets
    # Checks for Tab-separated values vs standard Comma-separated files
    sep_mat = ',' if matrix_path.endswith('.csv') else '\t'
    sep_sum = ',' if summary_path.endswith('.csv') else '\t'
    sep_out = ',' if output_path.endswith('.csv') else '\t'
    
    matrix_df = pd.read_csv(matrix_path, sep=sep_mat)
    summary_df = pd.read_csv(summary_path, sep=sep_sum)
    
    # Clean string variations inside keys
    matrix_df["Split"] = matrix_df["Split"].str.strip()
    summary_df["Dataset"] = summary_df["Dataset"].str.strip()
    
    # 2. Extract specific values for each data split partition
    bal_results = {}
    splits_map = {
        "Train": ["Train", "GCN - TRAINING SET"],
        "Validation": ["Validation", "GCN - VALIDATION SET"],
        "External Test": ["External Test", "GCN - EXTERNAL TEST SET"]
    }
    
    for split_key, valid_names in splits_map.items():
        sub_matrix = matrix_df[matrix_df["Split"].isin(valid_names)]
        if sub_matrix.empty:
            # Try checking loose substring parameters if exact match misses
            sub_matrix = matrix_df[matrix_df["Split"].str.contains(split_key, case=False, na=False)]
            
        if not sub_matrix.empty:
            w1_bal, w1_bal_app = compute_balanced_metrics(sub_matrix)
            bal_results[split_key] = (w1_bal, w1_bal_app)
        else:
            bal_results[split_key] = (0.0, 0.0)
            
    # 3. Dynamic injection of fields into targeted column ranks
    w1_bal_col = []
    w1_bal_app_col = []
    
    for _, row in summary_df.iterrows():
        dataset_name = str(row["Dataset"])
        matched_split = "Train"
        if "val" in dataset_name.lower():
            matched_split = "Validation"
        elif "test" in dataset_name.lower() or "external" in dataset_name.lower():
            matched_split = "External Test"
            
        w1_bal, w1_bal_app = bal_results[matched_split]
        w1_bal_col.append(w1_bal)
        w1_bal_app_col.append(w1_bal_app)
        
    # Find exact insertion index behind existing metrics
    insert_idx = summary_df.columns.get_loc("Within_1_Band_Accuracy_Applicable") + 1
    
    summary_df.insert(insert_idx, "Within_1_Band_Balanced_Accuracy_Applicable", w1_bal_app_col)
    summary_df.insert(insert_idx, "Within_1_Band_Balanced_Accuracy", w1_bal_col)
    
    # Save target report back to disk layout cleanly
    summary_df.to_csv(output_path, sep=sep_out, index=False)
    print(f"Successfully compiled execution parameters into layout profile at: {output_path}")

if __name__ == "__main__":
    main()



