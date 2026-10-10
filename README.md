# QSAR_on_Hazards
This Repository contains code and datasets for predicting Hazard Classes and Hazard Banding

The Repository contains data, results, and code for two databases (ECHA and PubChem) on the prediction of hazard classes (GHS), unique H-code statements for hazard banding, and hazard bands for four endpoints (eye, inhalation, skin local, and skin systemic). The codes for each database regard database curation, obtaining input (entries and variables) for machine learning (ML) and deep learning (DL), and ML and DL algorithms. For ECHA, all input data are already here, while for PubChem the input file has to be downloaded from PubChem (GHS data, as it has more than 500 MB, and descriptor&fingerprint generation would result in a more than 5 GB file). So the code for obtaining independent and target variables has to be carefully followed according to the codes, at least for XGBoost codes of PubChem databases. For deep learning codes, a subfolder (GineConv) contain full inputs (with standardized smiles) even for PubChem. 

These codes reproduce results in the Word file "Current_documented_QSAR_predictive_performances_Table_09_10_2026.docx", for the study "Complementary machine-learning approaches for screening-oriented prediction of chemical hazard bands." Each important result in the Word file is labeled with the corresponding code that reproduces it.

The full study can be reproduced by following both folders (i.e., Databases), in sequential order of codes (1-15) in each folder's README files. Please start studying this repository by reading the README files in each folder. 

All rights reserved.
