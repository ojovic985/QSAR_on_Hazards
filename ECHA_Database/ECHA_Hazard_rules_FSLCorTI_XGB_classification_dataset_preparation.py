from __future__ import division
import torch
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore") #suppress warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import csv
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV,GridSearchCV
import math
import xgboost as xgb
from scipy.stats.stats import pearsonr
from sklearn.metrics import auc
from sklearn.metrics import roc_auc_score
from scipy.stats import chisquare

###### Repeated this #PASUS# below for the next three cases below!!!

df = pd.read_csv("ECHA_unique_rule-equivalent_H-statement_groups.csv") # That did not affect anything!!!! Very Good!

df = df.drop_duplicates(subset=['CID'], keep='first')

cols_to_drop = ['CAS.number', 'SMILES', 'Substance.name', 'EC.number', 'Index.number', 'Hazard.class..category.and.statement.code.s.', 'ATP', 'From', 'To', 'standard_smiles_1', 'hazard_info', 'hlist', 'H300_cat1', 'H310_cat1', 'H330_cat1', 'E_SDS_required', 'H_codes'] # keep CID and standard_smiles at the moment for soon merging with fingerprints

Hazard_band_cols = ['band_eye', 'band_inhal', 'band_skin_local', 'band_skin_sys'] # For regression

GHS_Classes_binaries_cols = ['Explosives', 'Desensitized Explosives', 'Flammable_Gases', 'Aerosols', 'Flammable_Liquids', 'Flammable_Solids', 'Self_Reactive_Organic_Peroxide', 'Pyrophoric_Liquids', 'Pyrophoric_Solids', 'Self_Heating', 'Water_Reactive', 'Oxidizing_Gases', 'Oxidizing_Liquids_and_Solids', 'Gases_Under_Pressure', 'Chemicals_Under_Pressure', 'Corrosive_to_Metals', 'Acute_Toxicity_Oral', 'Aspiration_Hazard', 'Acute_Toxicity_Dermal', 'Skin_Corrosion_Irritation', 'Skin_Sensitization', 'Serious_Eye_Damage_Irritation', 'Acute_Toxicity_Inhalation', 'Respiratory_Sensitization', 'Germ_Cell_Mutagenicity', 'Carcinogenicity', 'Reproductive_Toxicity', 'Reproductive_Toxicity_Lactation_Eff.', 'STOT_SE', 'STOT_RE', 'Aquatic_Acute', 'Aquatic_Chronic', 'Ozone_Hazard', 'Global_Warming']

cols_to_keep_for_regr = ['frag_flag', 'frag_count']

df.drop(columns=cols_to_drop, inplace=True)

df.drop(columns=GHS_Classes_binaries_cols, inplace=True)
df.drop(columns=Hazard_band_cols, inplace=True)

#cols_to_drop2 = df.loc[:, 'FP_0':'FP_2047'].columns # VERY IMPORTANT: kept for EXP1 as they are MorganFingerprinter, but for EXP2-4 they must be removed
# df = df.drop(columns=cols_to_drop2) # VERY IMPORTANT: kept for EXP1 as they are MorganFingerprinter, but for EXP2-4 they must be removed

df['CID'] = df['CID'].astype(int)

inp1=df

from rdkit import Chem
def calculate_total_charge(smiles: str) -> int:
    """
    Calculates the total formal charge of a molecule from its SMILES string.
    
    Parameters:
    smiles (str): A standardized SMILES string.
    
    Returns:
    int: The total net formal charge of the molecule.
    Returns None if the SMILES string is invalid.
    """
    # Parse the SMILES string into an RDKit molecule object
    mol = Chem.MolFromSmiles(smiles)    
    # Check if the SMILES string was valid
    if mol is None:
        print(f"Error: Invalid SMILES string provided: '{smiles}'")
        return None
    # Sum the formal charge of each atom in the molecule
    total_charge = sum(atom.GetFormalCharge() for atom in mol.GetAtoms())
    return total_charge

inp1['Charge'] = inp1['standard_smiles'].apply(calculate_total_charge)

# inp1.drop(columns='standard_smiles', inplace=True) # kept for Hazard rules exp.

Yuk = inp1[['H300', 'H301', 'H302', 'H303', 'H304_305', 'H310', 'H311', 'H312', 'H313', 'H315', 'H316', 'H317', 'H318', 'H319_320', 'H330', 'H331', 'H332', 'H333', 'H334', 'H335', 'H336', 'H340_350', 'H341_351', 'H350i', 'H360df_comb_H372', 'H361df_comb_H362_370_373', 'H371', 'Eviron_Phys-Chem_Hazar', 'H314_is_1BC', 'H314_not_1BC']]

inp = inp1.drop(columns = {'H300', 'H301', 'H302', 'H303', 'H304_305', 'H310', 'H311', 'H312', 'H313', 'H315', 'H316', 'H317', 'H318', 'H319_320', 'H330', 'H331', 'H332', 'H333', 'H334', 'H335', 'H336', 'H340_350', 'H341_351', 'H350i', 'H360df_comb_H372', 'H361df_comb_H362_370_373', 'H371', 'Eviron_Phys-Chem_Hazar', 'H314_is_1BC', 'H314_not_1BC'})

###### Repeated this #PASUS# above for the next three cases below!!!

Yuk.to_csv('2801_ECHA_Rule-equivalent_H-statement_groups_CID_stand_smiles_aligned.csv', index=False)
Yuk2= pd.concat([inp['CID'],Yuk],axis=1)
Yuk2.to_csv('2801_CID_ECHA_Rule-equivalent_H-statement_groups_CID_stand_smiles_aligned.csv',index=False)
inp.to_csv('EXP_1_ECHA_Rule-equivalent_H-statement_groups_MorganFingerPrinter_with_CID_stand_smiles.csv',index=False)

##################### EXP 2 ##################################################

inp3A = pd.read_csv("ECHA_produced_Padel_fingerprints_Model_I_2801s/ECHA_MACCSFingerprinter_for_Hazard_Bands.csv")
inp3B = pd.read_csv("ECHA_produced_Padel_fingerprints_Model_I_2801s/ECHA_ExtendedFingerprinter_for_Hazard_Bands.csv")
inp3C = pd.read_csv("ECHA_produced_Padel_fingerprints_Model_I_2801s/ECHA_EStateFingerprinter_for_Hazard_Bands.csv")
inp3D = pd.read_csv("ECHA_produced_Padel_fingerprints_Model_I_2801s/ECHA_Fingerprinter_for_Hazard_Bands.csv")

inp3A = inp3A.rename(columns = {'Name': 'CID'}); inp3B = inp3B.rename(columns = {'Name': 'CID'}); inp3C = inp3C.rename(columns = {'Name': 'CID'}); inp3D = inp3D.rename(columns = {'Name': 'CID'})
inp3A = inp3A.drop_duplicates(subset=['CID'], keep='first'); inp3B = inp3B.drop_duplicates(subset=['CID'], keep='first'); inp3C = inp3C.drop_duplicates(subset=['CID'], keep='first'); inp3D = inp3D.drop_duplicates(subset=['CID'], keep='first') 

inp3_1 = inp3A.merge(inp3B,on="CID",how='left')
del inp3A
del inp3B
inp3_2 = inp3_1.merge(inp3C,on="CID",how='inner')
del inp3C
inp3_3 = inp3_2.merge(inp3D,on="CID",how='left')
del inp3D


inp3 = inp1.merge(inp3_3,on="CID",how='inner')

Yuk = inp3[Hazard_band_cols]

inp3.drop(columns=Hazard_band_cols, inplace=True)
#inp3.drop(columns='CID', inplace=True) Keep CIDs as sometimes you never know when you might need them!


X = inp3
YU=X.loc[:,X.apply(pd.Series.nunique) != 1]
Fe44=YU.T.drop_duplicates().T

Fe44.replace([np.inf, -np.inf], np.nan, inplace=True)
Fe44 = Fe44.dropna(axis=1)

inp3 = Fe44

inp3.to_csv("EXP_2_CID_charge_NonNa_Padel_Indep_vars_2801_rows_plus_MACCS_Ext_EState_Fingerprinter.csv",index=False)

#################### EXP 3 ####################

# Repeat #PASUS# to obtain mergeable inp1

inp3E = pd.read_csv("ECHA_produced_Padel_fingerprints_Model_I_2801s/ECHA_AtomPairs2DFingerprinter_for_Hazard_Bands.csv")
inp3F = pd.read_csv("ECHA_produced_Padel_fingerprints_Model_I_2801s/ECHA_GraphOnlyFingerprinter_for_Hazard_Bands.csv")
inp3G = pd.read_csv("ECHA_produced_Padel_fingerprints_Model_I_2801s/ECHA_SubstructureFingerprinter_for_Hazard_Bands.csv")

inp3E = inp3E.rename(columns = {'Name': 'CID'}); inp3F = inp3F.rename(columns = {'Name': 'CID'}); inp3G = inp3G.rename(columns = {'Name': 'CID'});
inp3E = inp3E.drop_duplicates(subset=['CID'], keep='first'); inp3F = inp3F.drop_duplicates(subset=['CID'], keep='first'); inp3G = inp3G.drop_duplicates(subset=['CID'], keep='first') 

inp3_1 = inp3E.merge(inp3F,on="CID",how='left')
del inp3E
del inp3F
inp3_2 = inp3_1.merge(inp3G,on="CID",how='left')
del inp3G

inp3 = inp1.merge(inp3_2,on="CID",how='inner')

Yuk = inp3[Hazard_band_cols]

inp3.drop(columns=Hazard_band_cols, inplace=True)

X = inp3
YU=X.loc[:,X.apply(pd.Series.nunique) != 1]
Fe44=YU.T.drop_duplicates().T

Fe44.replace([np.inf, -np.inf], np.nan, inplace=True)
Fe44 = Fe44.dropna(axis=1)

inp3 = Fe44

Yuk.to_csv('Yuk_2801_CID_sorted_Hazard_bands.csv',index=False)

inp3.to_csv("EXP_3_CID_charge_NonNa_Padel_Indep_vars_2801_rows_plus_AtomPairs_Graph_Substructure.csv",index=False)

################################## EXP 4 ##################################

# Repeat #PASUS# to obtain mergeable inp1

inp3H = pd.read_csv("ECHA_produced_Padel_fingerprints_Model_I_2801s/ECHA_PubchemFingerprinter_for_Hazard_Bands.csv")
inp3I = pd.read_csv("ECHA_produced_Padel_fingerprints_Model_I_2801s/ECHA_KlekotaRothFingerprinter_for_Hazard_Bands.csv")

inp3H = inp3H.rename(columns = {'Name': 'CID'}); inp3I = inp3I.rename(columns = {'Name': 'CID'}) 
inp3H = inp3H.drop_duplicates(subset=['CID'], keep='first'); inp3I = inp3I.drop_duplicates(subset=['CID'], keep='first')

inp3_1 = inp3H.merge(inp3I,on="CID",how='left')
del inp3H
del inp3I

inp3 = inp1.merge(inp3_1,on="CID",how='inner')

Yuk = inp3[Hazard_band_cols]

inp3.drop(columns=Hazard_band_cols, inplace=True)

X = inp3
YU=X.loc[:,X.apply(pd.Series.nunique) != 1]
Fe44=YU.T.drop_duplicates().T
Fe44.replace([np.inf, -np.inf], np.nan, inplace=True)
Fe44 = Fe44.dropna(axis=1)

inp3 = Fe44

inp3.to_csv("EXP_4_CID_charge_NonNa_Padel_Indep_vars_2801_rows_plus_Pubchem.csv",index=False)

>>> krfp_cols = [col for col in inp3.columns if 'KRFP' in col]
>>> krfp_cols
[]
>>> 

So NO KlekotaRoth Fingerprinters iwere selected 




## PASUS2 for GHS_Classes_binaries_cols# below

df = pd.read_csv("With_Also_GHS_Classes_Sol_Phase_4_ready_for_II_regression_After_Curation_step_4_on_14_08_2026.csv")

df = df.drop_duplicates(subset=['CID'], keep='first')

cols_to_drop = ['CAS.number', 'SMILES', 'Substance.name', 'EC.number', 'Index.number', 'Hazard.class..category.and.statement.code.s.', 'ATP', 'From', 'To', 'standard_smiles_1', 'hazard_info', 'hlist', 'H300_cat1', 'H310_cat1', 'H330_cat1', 'E_SDS_required', 'H_codes'] # keep CID and standard_smiles at the moment for soon merging with fingerprints

Hazard_band_cols = ['band_eye', 'band_inhal', 'band_skin_local', 'band_skin_sys'] # For regression

GHS_Classes_binaries_cols = ['Explosives', 'Desensitized Explosives', 'Flammable_Gases', 'Aerosols', 'Flammable_Liquids', 'Flammable_Solids', 'Self_Reactive_Organic_Peroxide', 'Pyrophoric_Liquids', 'Pyrophoric_Solids', 'Self_Heating', 'Water_Reactive', 'Oxidizing_Gases', 'Oxidizing_Liquids_and_Solids', 'Gases_Under_Pressure', 'Chemicals_Under_Pressure', 'Corrosive_to_Metals', 'Acute_Toxicity_Oral', 'Aspiration_Hazard', 'Acute_Toxicity_Dermal', 'Skin_Corrosion_Irritation', 'Skin_Sensitization', 'Serious_Eye_Damage_Irritation', 'Acute_Toxicity_Inhalation', 'Respiratory_Sensitization', 'Germ_Cell_Mutagenicity', 'Carcinogenicity', 'Reproductive_Toxicity', 'Reproductive_Toxicity_Lactation_Eff.', 'STOT_SE', 'STOT_RE', 'Aquatic_Acute', 'Aquatic_Chronic', 'Ozone_Hazard', 'Global_Warming']

cols_to_keep_for_regr = ['frag_flag', 'frag_count']

df.drop(columns=cols_to_drop, inplace=True)

Y_df = df[GHS_Classes_binaries_cols]
Y_df.to_csv("Yuk_2801_CID_sorted_Hazard_Classes.csv",index=False)
