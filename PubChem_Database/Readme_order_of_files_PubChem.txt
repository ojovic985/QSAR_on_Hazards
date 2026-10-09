Order of files :

1. code_3_28_03.py that should be run AFTER downloading Hazard Classes and Categories CSV file (more than 500 MB file) from PubChem. See also file fingerprint_and_descriptor_code_generation.py to produce independent dataset, and especially later step 7 related to that.
2. Code_2_for_GHS_Classes_extraction.py and later COrrected_Code_for_GHS_Classes_extraction_to_include_H350i_H360_1_df.py #This produced "GHS_Codes_CORR_27082026.csv" for PubChem.
3. 26_08_2026_A_correction_to_Hazard_Categorizations.py this produced 17454_Skin_Corrosion_Irritation_categories_1B_and_1C_from_PubChem_in_April_2026.csv
4. Obtaining_Hazard_bands_for_PubChem_3.py # This creates multiclass file 27082026_Extracted_Hazard_bands.csv from which easily on- 213801_Yuk_vals_from_27082026_Extracted_Hazard_bands
5. Code_for_GHS_Class_Binarization_after_extraction.py # this creates dummies for GHS Class classification.
6. PubChem_Unique_rule-equivalent_H-statement_groups.py 
7. FSLCorTI_XGB_classification_dataset_preparation_2.py # This should be run BUT VERY carefully as it only describes the way how independent FOUR (I-IV) descriptor-fingerprints datasets of independent variables were prepared from the all-merged descriptors & fingerprint dataset PRIOR to any further later binary- or multi- classification runs !!!  

8. FSLCorTI_XGB_classification_code_allclassautomatic_autorun_2.py # PubChem Hazard classes four cycles of predictions  with similar Model and EXP renaming as above - please neglect Conf. prediction
FSLCorTI_XGB_classification_code_allclassautomatic_autorun_3_with_merging.py # PubChem Hazard classes last cycle of predictions 

9. Multiclass_PubChem_input_FSLCorTI_XGB_classification_code_new_2_four_haz_band_automatic_run.py # DIRECT APPROACH in predicting hazard bands
FSLCorTI_XGB_classification_code_allclassautomatic_autorun_4_hazard_bands_with_merging.py - # DIRECT APPROACH in predicting hazard bands, last cycle of predictions one has to carefully name all four links t

10. Automatic_FSLCorTI_XGB_classification_code_PubChem_Hazard_rules_autorun_updated_28_08_26.py # INDIRECT APPROACH: PubChem Hazard band rules binaries four endpoint predictions with the same independent variable input as forEXP
FSLCorTI_XGB_classification_code_allclassautomatic_autorun_for_PubChem_Hazard_H_rules_with_merging.py # INDIRECT APPROACH: PubChem Hazard band rules binaries last cycle of predictions

11. CorrecteD_Multiclass_PubChem_input_FSLCorTI_XGB_classification_code_new_2_eye_B-E_band_automatic_run_cuda_attempt_newscipypls_CLASS_WEIGHTS.py ## DIRECT APPROACH - The same as point 9 but with class weights
FSLCorTI_XGB_classification_code_allclassautomatic_autorun_eyeB-E_with_merging_newscipypls_CLASS_WEIGHTS.py ## DIRECT APPROACH last cycle the same as point 9 but with class weights

Related to these points: 8, 9, 10, and 11:

# One has to run 
all four EXPs, EXP_1, EXP_2, EXP3 and EXP4, but each of the at one time (NOT all three at once) to produce three separate results that are differently named

df = pd.read_csv("213801_rows_All_Indep_vars_with_CID_Charge.csv") # as Model_I_213801
#df = pd.read_csv("EXP_2_CID_charge_NonNa_Padel_Indep_vars_213801_rows_plus_MACCS_Ext_EState_Fingerprinter.csv") # As Model_II_213801 
#df = pd.read_csv("EXP_3_CID_charge_NonNa_Padel_Indep_vars_213801_rows_plus_AtomPairs_Graph_Substructure.csv") # As Model_III_213801 
df = pd.read_csv("EXP_4_CID_charge_NonNa_Padel_Indep_vars_212801_rows_plus_Pubchem.csv") # As Model_IV_213801 

By changing output files and directories name funct:

    funct=f"RESULTS_PubChem_Model_IV_213801_five_class_{Name_def}" #####!!!! Crucial to INPUT before running!!!! # New Directory with all codes, inputs and results
    funct2=f"RESULTS_PubChem_Model_IV_213801_five_class_{Name_def}_Pubchem" #####!!!! Crucial to INPUT before running!!!! # Result statistics part of the file
    funct_pkl = f"PubChem_Model_IV_213801_five_class_{Name_def}.pkl" #####!!!! Crucial to INPUT before running!!!! # Saved model in this case it is Model_IV as EXP_4 will be run, but one has to run all three plus prior EXP_1 runs!

12. PubChem_Merge_predicted_H_statements_from_results_AND_Predicting_Hazard_bands_code.py
13. PubChem_final_Producing_statistics_of_hazard_bands_predicted_from_Hazard_groupstatements_prediction.py
14. plot_heatmaps_for_one_stage_ordinal_loss.py
15. Obtaining_XGB_within_1_abs_statistics_report_metrics_3.py
