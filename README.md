# QSAR_on_Hazards
This Repository contains code and datasets for predicting Hazard Classes and Hazard Banding

At the moment, the Repository contains two folders, each related to GCN codes on X data (standardized SMILES) and Y data (Hazard Bands) in two separate CSV files. The Python code calls them accordingly. Each Python script represents a separate attempt/design/architecture/loss function for the corresponding dataset. The results for all these codes have already been obtained. The question currently is whether a new proposed code is possible to increase predictive performance.

See GCN_current_documented_QSAR_predictive_performances_Table_08_09_2026.docx to view current results on GCN.

Update 09/092026 at 16:25, to include +/- 1 ordinal band category accuracy 7 bal. acc., 
for Two-stage script, run: python3 Two_stage_GCN_PubChem_update_report_metrics.py Confusion_matrices.csv Two_stage_GCN_summary.csv final_updated_summary.csv for
for other PubChem scripts, run: python3 GCN_PubChem_update_report_metrics_2.py PubChem_gcn_evaluation_report_Model_IIf_v6_b256_47_feat_for_skin_local_with_weights.txt output_report_with_metrics_2.txt
