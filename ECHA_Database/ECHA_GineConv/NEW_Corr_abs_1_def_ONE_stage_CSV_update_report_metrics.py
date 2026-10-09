import sys
import pandas as pd
import numpy as np

# Global structural coordinate tracking updated for purely ordinal 6-tier spectrum
GLOBAL_RANKS = {"n.a.": 0, "A": 1, "B": 2, "C": 3, "D": 4, "E": 5}
CLASSES = ["n.a.", "A", "B", "C", "D", "E"]

def compute_all_metrics(sub_df):
    """Calculates both unweighted (global) and macro-balanced within-1 metrics
    for both the Universal and Applicable tracking strategies.
    """
    # Matrix accumulators for global unweighted statistics
    total_univ_samples = 0
    total_univ_hits = 0
    
    total_app_samples = 0
    total_app_hits = 0
    
    # Array accumulators for macro-balanced recalls
    universal_row_recalls = []
    applicable_row_recalls = []
    
    for _, row in sub_df.iterrows():
        true_label = str(row["True Class"]).strip()
        if true_label not in GLOBAL_RANKS:
            continue
            
        true_rank = GLOBAL_RANKS[true_label]
        row_sum = sum(int(row[c]) for c in CLASSES if c in row)
        
        if row_sum == 0:
            continue  # Avoid division by zero for unrepresented rows
            
        # ----------------------------------------------------
        # 1. UNIVERSAL STRATEGY (n.a. = 0, A = 1, etc.)
        # ----------------------------------------------------
        univ_within_1_count = 0
        for pred_label in CLASSES:
            if pred_label not in row:
                continue
            val = int(row[pred_label])
            pred_rank = GLOBAL_RANKS[pred_label]
            
            if abs(true_rank - pred_rank) <= 1:
                univ_within_1_count += val
                
        # Accumulate for standard unweighted accuracy
        total_univ_samples += row_sum
        total_univ_hits += univ_within_1_count
        
        # Accumulate row recall for macro-balanced calculation
        row_recall_univ = univ_within_1_count / row_sum
        universal_row_recalls.append(row_recall_univ)
        
        # ----------------------------------------------------
        # 2. APPLICABLE STRATEGY
        # Rule: True n.a. is completely dropped from statistics.
        # Rule: True A to Predicted n.a. is strictly NOT within +-1 (No).
        # ----------------------------------------------------
        if true_label == "n.a.":
            continue  # Disregards all true n.a. samples completely
            
        app_within_1_count = 0
        for pred_label in CLASSES:
            if pred_label not in row:
                continue
            val = int(row[pred_label])
            
            # If true class is A, a prediction of n.a. is explicitly a miss (NO)
            if true_label == "A" and pred_label == "n.a.":
                continue  
                
            pred_rank = GLOBAL_RANKS[pred_label]
            if abs(true_rank - pred_rank) <= 1:
                app_within_1_count += val
                
        # Accumulate for unweighted applicable accuracy
        total_app_samples += row_sum
        total_app_hits += app_within_1_count
        
        # Accumulate row recall for macro-balanced applicable accuracy
        row_recall_app = app_within_1_count / row_sum
        applicable_row_recalls.append(row_recall_app)
        
    # Calculate final global unweighted fractions
    acc_univ = (total_univ_hits / total_univ_samples) if total_univ_samples > 0 else 0.0
    acc_app = (total_app_hits / total_app_samples) if total_app_samples > 0 else 0.0
    
    # Calculate macro-balanced averages
    bal_univ = np.mean(universal_row_recalls) if universal_row_recalls else 0.0
    bal_app = np.mean(applicable_row_recalls) if applicable_row_recalls else 0.0
    
    return acc_univ, bal_univ, acc_app, bal_app

def main():
    if len(sys.argv) < 4:
        print("Usage: python CSV_update_report_metrics.py <matrix_csv> <summary_csv> <output_csv>")
        sys.exit(1)
        
    matrix_path = sys.argv[1]
    summary_path = sys.argv[2]
    output_path = sys.argv[3]
    
    sep_mat = ',' if matrix_path.endswith('.csv') else '\t'
    sep_sum = ',' if summary_path.endswith('.csv') else '\t'
    sep_out = ',' if output_path.endswith('.csv') else '\t'
    
    matrix_df = pd.read_csv(matrix_path, sep=sep_mat)
    summary_df = pd.read_csv(summary_path, sep=sep_sum)
    
    matrix_df["Split"] = matrix_df["Split"].str.strip()
    summary_df["Dataset"] = summary_df["Dataset"].str.strip()
    
    # Dictionaries to capture all four metric tracking structures
    results_acc_univ = {}
    results_bal_univ = {}
    results_acc_app = {}
    results_bal_app = {}
    
    splits_map = {
        "Train": ["Train", "GCN - TRAINING SET"],
        "Validation": ["Validation", "GCN - VALIDATION SET"],
        "External Test": ["External Test", "GCN - EXTERNAL TEST SET"]
    }
    
    for split_key, valid_names in splits_map.items():
        sub_matrix = matrix_df[matrix_df["Split"].isin(valid_names)]
        if sub_matrix.empty:
            sub_matrix = matrix_df[matrix_df["Split"].str.contains(split_key, case=False, na=False)]
            
        if not sub_matrix.empty:
            acc_u, bal_u, acc_a, bal_a = compute_all_metrics(sub_matrix)
            results_acc_univ[split_key] = acc_u
            results_bal_univ[split_key] = bal_u
            results_acc_app[split_key] = acc_a
            results_bal_app[split_key] = bal_a
        else:
            results_acc_univ[split_key] = 0.0
            results_bal_univ[split_key] = 0.0
            results_acc_app[split_key] = 0.0
            results_bal_app[split_key] = 0.0
            
    # Value lists to build the summary columns
    col_acc_univ = []
    col_bal_univ = []
    col_acc_app = []
    col_bal_app = []
    
    for _, row in summary_df.iterrows():
        dataset_name = str(row["Dataset"])
        matched_split = "Train"
        if "val" in dataset_name.lower():
            matched_split = "Validation"
        elif "test" in dataset_name.lower() or "external" in dataset_name.lower():
            matched_split = "External Test"
            
        col_acc_univ.append(results_acc_univ[matched_split])
        col_bal_univ.append(results_bal_univ[matched_split])
        col_acc_app.append(results_acc_app[matched_split])
        col_bal_app.append(results_bal_app[matched_split])
        
    # Standardize column injection point directly behind the existing column footprints
    if "Within_1_Band_Accuracy" in summary_df.columns:
        # Overwrite or drop standard unweighted column to avoid confusion, then inject cleanly
        summary_df.drop(columns=["Within_1_Band_Accuracy"], inplace=True)
        insert_idx = summary_df.columns.get_loc("Accuracy") + 1 # Inject right after basic Accuracy
    else:
        insert_idx = len(summary_df.columns)
        
    # Inject all four parameters side by side sequentially
    summary_df.insert(insert_idx, "Within_1_Band_Accuracy", col_acc_univ)
    summary_df.insert(insert_idx + 1, "Within_1_Band_Balanced_Accuracy", col_bal_univ)
    summary_df.insert(insert_idx + 2, "Within_1_Band_Accuracy_Applicable", col_acc_app)
    summary_df.insert(insert_idx + 3, "Within_1_Band_Balanced_Applicable_Accuracy", col_bal_app)
    
    # Final cleanup of legacy naming patterns to keep metrics perfectly clean
    legacy_cols = ["Within_1_Band_Accuracy_Applicable_Old", "Within_1_Band_Balanced_Accuracy_Applicable"]
    for c in legacy_cols:
        if c in summary_df.columns:
            summary_df.drop(columns=[c], inplace=True)
            
    summary_df.to_csv(output_path, sep=sep_out, index=False)
    print(f"Successfully compiled all four metrics into layout profile at: {output_path}")

if __name__ == "__main__":
    main()


