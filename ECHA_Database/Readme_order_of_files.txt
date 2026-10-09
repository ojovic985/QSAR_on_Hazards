Order of files :

1. Code_to_resolve_Harmonised_List
2. Extract_cids_smiles.py 
2B. Extract_cids_smiles_2.py
3. Curation_Step_2_code_3_28_03.py
4. Obtaining_Hazard_bands_for_ECHA.py # Obtaining_Hazard_bands_for_ECHA_3.py is only an improved code that is not necessary as in this case it obtained exactly the same data as code Obtaining_Hazard_bands_for_ECHA.py, but could be useful in the future because it is later and more precise. 
5. Code_for_GHS_Class_Binarization_after_extraction_adapt.py # Code_for_GHS_Class_Binarization_after_extraction_adapt_3.py is only an improved code that is not necessary as in this case it obtained exactly the same output as code Code_for_GHS_Class_Binarization_after_extraction_adapt.py, but could be useful in the future because it is later and more precise. 

6. Codes: Toward_multiclass_FSLCorTI_XGB_classification_code_new_2.py,
Toward_multiclass_FSLCorTI_XGB_classification_code_new_2_band_inhal.py,
Toward_multiclass_FSLCorTI_XGB_classification_code_new_2_band_skin_local.py,
Toward_multiclass_FSLCorTI_XGB_classification_code_new_2_band_skin_sys.py.

7. ECHA_Hazard_rules_FSLCorTI_XGB_classification_dataset_preparation.py

8. Multiclass_PubChem_input_FSLCorTI_XGB_classification_code_new_2_ECHA_band_eye_automatic_run.py and
Multiclass_PubChem_input_FSLCorTI_XGB_classification_code_new_2_ECHA_three_haz_band_automatic_run.py # One has to run 
all three EXP_2, EXP3 and EXP4, but each of the at one time (NOT all three at once) to produce three separate results that are differently named:

#df = pd.read_csv("EXP_2_CID_charge_NonNa_Padel_Indep_vars_2801_rows_plus_MACCS_Ext_EState_Fingerprinter.csv")
#df = pd.read_csv("EXP_3_CID_charge_NonNa_Padel_Indep_vars_2801_rows_plus_AtomPairs_Graph_Substructure.csv")
df = pd.read_csv("EXP_4_CID_charge_NonNa_Padel_Indep_vars_2801_rows_plus_Pubchem.csv")

By changing output files and directories name funct:

    funct=f"RESULTS_ECHA_Model_IV_2801_five_class_{Name_def}" #####!!!! Crucial to INPUT before running!!!! # New Directory with all codes, inputs and results
    funct2=f"RESULTS_ECHA_Model_IV_2801_five_class_{Name_def}_Pubchem" #####!!!! Crucial to INPUT before running!!!! # Result statistics part of the file
    funct_pkl = f"ECHA_Model_IV_2801_five_class_{Name_def}.pkl" #####!!!! Crucial to INPUT before running!!!! # Saved model in this case it is Model_IV as EXP_4 will be run, but one has to run all three plus prior EXP_1 runs!


9. Multiclass_PubChem_input_FSLCorTI_XGB_classification_code_new_2_ECHA_band_eye_automatic_run_with_merging.py
Multiclass_PubChem_input_FSLCorTI_XGB_classification_code_new_2_ECHA_three_haz_band_automatic_run_with_merging.py - one has to carefully name all four links t

Codes 6-9: Direct hazard band prediction using XGBoost unweighted.

10. Automatic_FSLCorTI_XGB_classification_code_ECHA_autorun_2_updated_17_08_26.py # ECHA Hazard classes four cycles of predictions  with similar Model and EXP renaming as above
FSLCorTI_XGB_classification_code_allclassautomatic_autorun_for_ECHA_Hazard_Classes_with_merging.py # ECHA Hazard classes last cycle of predictions

11. Automatic_FSLCorTI_XGB_classification_code_ECHA_Hazard_rules_autorun_updated_28_08_26.py # # ECHA Hazard band rules binaries, i.e. INDIRECT hazard band prediction, four cycles of predictions with similar Model and EXP renaming as above
FSLCorTI_XGB_classification_code_allclassautomatic_autorun_for_ECHA_Hazard_H_rules_with_merging.py # # ECHA Hazard band rules, i.e. INDIRECT hazard band prediction, binaries last cycle of predictions

12. Merge_predicted_H_statements_from_results_AND_Predicting_Hazard_bands_code.py
13. ECHA_final_Producing_statistics_of_hazard_bands_predicted_from_Hazard_groupstatements_prediction.py

14. Multiclass_PubChem_input_FSLCorTI_XGB_classification_code_new_2_ECHA_band_eye_automatic_run_with_CLASS_WEIGHTS.py
Multiclass_PubChem_input_FSLCorTI_XGB_classification_code_new_2_ECHA_band_eye_automatic_run_with_merging_CLASS_WEIGHTS.py

Multiclass_PubChem_input_FSLCorTI_XGB_classification_code_new_2_ECHA_three_haz_band_automatic_run_with_CLASS_WEIGHTS.py
Multiclass_PubChem_input_FSLCorTI_XGB_classification_code_new_2_ECHA_three_haz_band_automatic_run_with_merging_CLASS_WEIGHTS.py

Codes 14: Direct hazard band prediction using XGBoost weighted.

15. Obtaining_XGB_within_1_abs_statistics_report_metrics_3.py





