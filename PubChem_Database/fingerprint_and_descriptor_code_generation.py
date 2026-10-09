
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit import RDLogger
from padelpy import padeldescriptor
from rdkit.Chem import Descriptors
from rdkit.Chem import AllChem
import pandas as pd
import numpy as np

normalizer = rdMolStandardize.Normalizer()
largest_fragment_chooser = rdMolStandardize.LargestFragmentChooser()
uncharger = rdMolStandardize.Uncharger()
tautomer_enumerator = rdMolStandardize.TautomerEnumerator()

#df_CMR = pd.read_excel('Supplemental Excel data.xlsx', sheet_name='CMR_ExtendedFingerprint')

df_CMR = pd.read_csv('GHS_262k_smiles_cid_charge_frags.csv')

df_CMR["CID"] = df_CMR["CID"].astype(int)

smi = pd.DataFrame({
    "SMILES": df_CMR["SMILES"],
    "CID": df_CMR["CID"].astype(str)
})

smi.to_csv("Raw_smiles_GHS_262k_smiles_cid.smi", sep=" ", index=False, header=False)

X = pd.read_csv("Raw_smiles_GHS_262k_smiles_cid.smi", header=None)

for i in range(0, ((len(X) // 5000)+1)):
   ran1=i*5000
   if (i*5000 +5000 < len(X)):
      ran2=i*5000 +5000
   else:
      ran2=len(X)
   X_chunk=X[ran1:ran2]
   pd.DataFrame(X_chunk).reset_index(drop=True).to_csv(f"Split_Smiles/PubChem_GHS_Classes_Slice_{i+1}.smi",index=False,header=False)

for i in range(1, ((len(X) // 5000)+2)):
    try:
        padeldescriptor(
            mol_dir=f"Split_Smiles/PubChem_GHS_Classes_Slice_{i}.smi",
            d_file=f"Gen_Padel_from_22_05/2DPad_darom_resalt_stnitro_True_stTau_False_for_262k_GHS_Classes_Slice_{i}.csv",  # ExtFP ir MACCS
            #descriptortypes='Fingerprints/SubstructureFingerprinter.xml',  # CRITICAL ExtendedFingerprinter.xml or MACCSFingerprinter.xml or Fingerprinter.xml
            detectaromaticity=True,   # RDKit already did unless Can't kekulize mol. message appears - so nevertheless TRUE for both fingerprints and descriptors 
            removesalt=True,          # RDKit already did but nevertheless TRUE for both fingerprints and descriptors 
            standardizenitro=True,    # RDKit did it for descriptors so it was false for them, however opposite to descriptors which were rdkit treated - here are raw smiles for fingerprints - so it has to be TRUE
            standardizetautomers=False, ####### FOR SIMILARITY: TRUE, FOR QSAR: FALSE
            fingerprints=False,
            d_2d=True,
            d_3d=False,
            retainorder=True,
            maxruntime=30000) ## Higher than 30000 have no effect
    except Exception as e:
        print(f"Error occurred during processing slice {i}: {str(e)}")
        continue


Xuk=[]
for i in range(1, ((len(X) // 5000)+2)):
    G = pd.read_csv(f"Gen_Finger/2DPad_darom_resalt_stnitro_True_stTau_False_for_262k_GHS_Classes_Slice_{i}.csv")
    if i==1:
        Xuk = G
    else:
        Xuk = pd.concat([Xuk,G],axis=0)


Xuk = Xuk.rename(columns = {'Name':'CID'})
Xuk = Xuk.replace("#NAME?", np.nan)
Xuk.replace([np.inf, -np.inf], np.nan, inplace=True)
Xuk = Xuk.fillna(0)

Xuk = Xuk.astype(float)




Xuk.to_csv('2DPad_darom_resalt_stnitro_True_stTau_False_for_262k_GHS_Classes.csv',index=False)


Xuk.to_csv('SubstructureFingerprinter_for_GHS_Classes.csv',index=False)


Xuk.to_csv('KlekotaRothFingerprinter_for_GHS_Classes.csv',index=False)
Xuk.to_csv('GraphOnlyFingerprinter_for_GHS_Classes.csv',index=False)
Xuk.to_csv('AtomPairs2DFingerprinter_for_GHS_Classes.csv',index=False)
Xuk.to_csv('Fingerprinter_for_GHS_Classes.csv',index=False)
Xuk.to_csv('EStateFingerprinter_for_GHS_Classes.csv',index=False)
Xuk.to_csv('ExtendedFingerprinter_for_GHS_Classes.csv',index=False)
Xuk.to_csv('MACCSFingerprinter_for_GHS_Classes.csv',index=False)
Xuk.to_csv('PubchemFingerprinter_for_GHS_Classes.csv',index=False)

df_PBT_MACCS = pd.read_excel('Supplemental Excel data.xlsx', sheet_name='PBT_MACCS')

smi = pd.DataFrame({
    "SMILES": df_PBT_MACCS["SMILES"],
    "ID": df_PBT_MACCS["ID"].astype(str)
})

smi.to_csv("Raw_smiles_PBT.smi", sep=" ", index=False, header=False)





padeldescriptor(
    mol_dir='Raw_smiles_PBT.smi',
    d_file='Padel_MACCS_PBT_Raw_allTrue_plus_Tau_Fin.csv',  # ExtFP ir MACCS
    descriptortypes='../Fingerprints/MACCSFingerprinter.xml',  # CRITICAL ExtendedFingerprinter.xml or MACCSFingerprinter.xml or Fingerprinter.xml
    detectaromaticity=True,   # RDKit already did unless Can't kekulize mol. message appears only then True
    removesalt=True,          # RDKit already did 
    standardizenitro=True,    # RDKit already did
    standardizetautomers=True, ####### ADDED as case 8 (before for former Padel cases this was absent!!! ##########
    fingerprints=True,
    d_2d=False,
    d_3d=False,
    retainorder=True,
    maxruntime=30000
)


padeldescriptor(
    mol_dir='Raw_smiles_CMR.smi',
    d_file='Padel_ExtFP_CMR_Raw_allTrue_plus_Tau_Fin.csv',  # ExtFP ir MACCS
    descriptortypes='ExtendedFingerprinter.xml',  # CRITICAL ExtendedFingerprinter.xml or MACCSFingerprinter.xml or Fingerprinter.xml
    detectaromaticity=True,   # RDKit already did unless Can't kekulize mol. message appears only then True
    removesalt=True,          # RDKit already did 
    standardizenitro=True,    # RDKit already did
    standardizetautomers=True, ####### ADDED as case 8 (before for former Padel cases this was absent!!! ##########
    fingerprints=True,
    d_2d=False,
    d_3d=False,
    retainorder=True,
    maxruntime=30000
)

df_ED = pd.read_excel('Supplemental Excel data.xlsx', sheet_name='ED_FCFP4')

smi = pd.DataFrame({
    "SMILES": df_ED["SMILES"],
    "ID": df_ED["ID"].astype(str)
})

smi.to_csv("Raw_smiles_ED.smi", sep=" ", index=False, header=False)

padeldescriptor(
    mol_dir='Raw_smiles_ED.smi',
    d_file='Padel_MACCS_ED_Raw_allTrue_plus_Tau_Fin.csv',  # ExtFP ir MACCS
    descriptortypes='MACCSFingerprinter.xml',  # CRITICAL ExtendedFingerprinter.xml or MACCSFingerprinter.xml or Fingerprinter.xml
    detectaromaticity=True,   # RDKit already did unless Can't kekulize mol. message appears only then True
    removesalt=True,          # RDKit already did 
    standardizenitro=True,    # RDKit already did
    standardizetautomers=True, ####### ADDED as case 8 (before for former Padel cases this was absent!!! ##########
    fingerprints=True,
    d_2d=False,
    d_3d=False,
    retainorder=True,
    maxruntime=30000
)


df_Negative_FCFP4 = pd.read_excel('Supplemental Excel data.xlsx', sheet_name='Dataset')
df_Negative_FCFP4.columns = df_Negative_FCFP4.iloc[0,:]
df_Negative_FCFP4 = df_Negative_FCFP4.iloc[1:].reset_index(drop=True)

target_cols = df_Negative_FCFP4.iloc[:, 3:12]
mask_keep = target_cols.notna().all(axis=1) & target_cols.eq(0).all(axis=1)
df_Negative_FCFP4_2 = df_Negative_FCFP4[mask_keep].reset_index(drop=True)

smi = pd.DataFrame({
    "SMILES": df_Negative_FCFP4_2["SMILES"],
    "ID": df_Negative_FCFP4_2["ID"].astype(str)
})

smi.to_csv("Raw_smiles_Negative_set.smi", sep=" ", index=False, header=False)




padeldescriptor(
    mol_dir='Raw_smiles_Negative_set.smi',
    d_file='Padel_MACCS_Negative_set_Raw_allTrue_plus_Tau_Fin.csv',  # ExtFP ir MACCS
    descriptortypes='MACCSFingerprinter.xml',  # CRITICAL ExtendedFingerprinter.xml or MACCSFingerprinter.xml or Fingerprinter.xml
    detectaromaticity=True,   # RDKit already did unless Can't kekulize mol. message appears only then True
    removesalt=True,          # RDKit already did 
    standardizenitro=True,    # RDKit already did
    standardizetautomers=True, ####### ADDED as case 8 (before for former Padel cases this was absent!!! ##########
    fingerprints=True,
    d_2d=False,
    d_3d=False,
    retainorder=True,
    maxruntime=30000
)


padeldescriptor(
    mol_dir='Raw_smiles_Negative_set.smi',
    d_file='Padel_ExtFP_Negative_set_Raw_allTrue_plus_Tau_Fin.csv',  # ExtFP ir MACCS
    descriptortypes='ExtendedFingerprinter.xml',  # CRITICAL ExtendedFingerprinter.xml or MACCSFingerprinter.xml or Fingerprinter.xml
    detectaromaticity=True,   # RDKit already did unless Can't kekulize mol. message appears only then True
    removesalt=True,          # RDKit already did 
    standardizenitro=True,    # RDKit already did
    standardizetautomers=True, ####### ADDED as case 8 (before for former Padel cases this was absent!!! ##########
    fingerprints=True,
    d_2d=False,
    d_3d=False,
    retainorder=True,
    maxruntime=30000
)


padeldescriptor(
    mol_dir='Raw_smiles_CMR.smi',
    d_file='Padel_MACCS_CMR_Raw_allTrue_plus_Tau_Fin.csv',  # ExtFP ir MACCS
    descriptortypes='MACCSFingerprinter.xml',  # CRITICAL ExtendedFingerprinter.xml or MACCSFingerprinter.xml or Fingerprinter.xml
    detectaromaticity=True,   # RDKit already did unless Can't kekulize mol. message appears only then True
    removesalt=True,          # RDKit already did 
    standardizenitro=True,    # RDKit already did
    standardizetautomers=True, ####### ADDED as case 8 (before for former Padel cases this was absent!!! ##########
    fingerprints=True,
    d_2d=False,
    d_3d=False,
    retainorder=True,
    maxruntime=30000
)



df_ED_FCFP4 = pd.read_excel('Supplemental Excel data.xlsx', sheet_name='ED_FCFP4')


from __future__ import print_function
from rdkit import Chem
from rdkit.Chem import AllChem
import csv
import os

### Set working directory
#os.chdir(“C:/...)

### Import .sdf file
#suppl = Chem.SDMolSupplier("C:/….sdf")

### Check SMILES

df = df_ED_FCFP4
df = df_Negative_FCFP4_2


############### FCFP4 code generation in Python ##############

m = [Chem.MolFromSmiles(s) for s in df["SMILES"] if s is not None]

ID = df["ID"]

#m = [x for x in suppl if x is not None]

### Calculate FCFP4 fingerprint
# Create the Feature-based invariants generator (this makes it FCFP)
inv_gen = AllChem.GetMorganFeatureAtomInvGen()

# Pass it to the Morgan Generator
gen = AllChem.GetMorganGenerator(radius=2, fpSize=1024, atomInvariantsGenerator=inv_gen)

# Generate fingerprints
Fingerprint_FCFP4 = [gen.GetFingerprintAsNumPy(x) for x in m]

# Create column names: ['SMILES', 'FP0', 'FP1', ..., 'FP1023'] # "Bit_" Changed to "FP" on 7th May 10:00 Irish time
headers = ['ID'] + [f'FP{i}' for i in range(1024)] # "Bit_" Changed to "FP" on 7th May 10:00 Irish time

# Combine SMILES and fingerprint data
# Assuming 'smiles' is your list of SMILES strings from earlier
data = []
for s, fp in zip(ID, Fingerprint_FCFP4):
    data.append([s] + list(fp))

# Create DataFrame and Export
df_output = pd.DataFrame(data, columns=headers)
df_output.to_csv('FCFP4_fp_Negative.csv', index=False) ### Added to fin on 7th May at 10:26

df_output.to_csv('FCFP4_fp_ED.csv', index=False) ### Added to fin on 7th May at 10:26





