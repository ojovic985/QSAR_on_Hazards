import requests
from neo4j import GraphDatabase
import re
import time
import json
import pandas as pd


def load_reach_compounds(filename):
    with open(filename, "r") as f:
        compounds = json.load(f)
    return compounds



#compounds = load_reach_compounds("PubChem_compound_CID__8LdWVstRru2ZwybapKJv_Z92xBaxeBzXZvIHm33jFZp9-ik.json")
#df_3 = pd.read_csv("PubChem_compound_CID__0Jd1oM3IqHSfWiBDojtpZJEHHGdbq8Equw_aZqAeyGegB_Q.csv")
#df_4=df_3[["Compound_CID","Name","Molecular_Formula","SMILES","InChIKey","Charge"]]
#rows = []

#for compound in compounds:
#    row = {
#        "CID": compound.get("cid"),
#        "Name": compound.get("cmpdname"),
#        "Formula": compound.get("mf"),
#        "SMILES": compound.get("smiles"),
#        "InChIKey": compound.get("inchikey"),
#        "charge": compound.get("charge")
#    }
#    rows.append(row)

#df = pd.DataFrame(rows)

#df = df[["CID", "Name", "Formula", "SMILES", "InChIKey", "MolecularWeight"]]

#df=df_4

#>>> df.shape
#(249567, 6)
#>>> df_3.shape
#(249567, 38)


from padelpy import padeldescriptor
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit import RDLogger
import pandas as pd
from rdkit.Chem import Descriptors
from rdkit.Chem import AllChem

# optional: suppress RDKit warnings
RDLogger.DisableLog('rdApp.*')

# initialize standardization tools once (faster)
normalizer = rdMolStandardize.Normalizer()
largest_fragment_chooser = rdMolStandardize.LargestFragmentChooser()
uncharger = rdMolStandardize.Uncharger()


def fragmentation_flag(smiles):
    """
    Returns:
        0 -> single fragment molecule
        1 -> multi-fragment molecule (salts, complexes, mixtures)
        None -> invalid SMILES
    """
    if smiles is None:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        if mol is None:
            return None
        # count fragments BEFORE any standardization
        frags = Chem.GetMolFrags(mol)
        return 1 if len(frags) > 1 else 0
    except:
        return None


def fragment_count(smiles):
    if smiles is None:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        if mol is None:
            return None
        return len(Chem.GetMolFrags(mol))
    except:
        return None


def LabuteASA(smiles):
    if smiles is None:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        if mol is None:
            return None
        # count fragments BEFORE any standardization
        frags = Chem.GetMolFrags(mol)
        return Descriptors.LabuteASA(mol)
    except:
        return None


def BalabanJ(smiles):
    if smiles is None:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        if mol is None:
            return None
        # count fragments BEFORE any standardization
        frags = Chem.GetMolFrags(mol)
        return Descriptors.BalabanJ(mol)
    except:
        return None


def BertzCT(smiles):
    if smiles is None:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        if mol is None:
            return None
        # count fragments BEFORE any standardization
        frags = Chem.GetMolFrags(mol)
        return Descriptors.BertzCT(mol)
    except:
        return None





def standardize_smiles1(smiles):
    """
    Standardize a SMILES string using the RDKit/ChEMBL pipeline.
    Steps:
        1. parse safely
        2. normalize functional groups
        3. keep largest fragment (remove salts)
        4. neutralize charges
        5. return canonical SMILES
    """
    if smiles is None:
        return None
    try:
        # safe parsing
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        if mol is None:
            return None
        # sanitize molecule
        Chem.SanitizeMol(mol, catchErrors=True)
        # normalize functional groups
        mol = normalizer.normalize(mol)
        # keep largest fragment
        #mol = largest_fragment_chooser.choose(mol) At this first step this is not yet performed
        # neutralize charges
        mol = uncharger.uncharge(mol)
        # canonical SMILES
        return Chem.MolToSmiles(mol)
    except:
        return None


A = pd.read_csv("Curated_merged_step_1_Harmonised_List.csv")

A["standard_smiles_1"] = A["SMILES"].apply(standardize_smiles1)

A = A.dropna(subset=['standard_smiles_1']).drop_duplicates(subset=['standard_smiles_1'])

A["frag_flag"] = A["SMILES"].apply(fragmentation_flag) ######################## NEW 27_03
A["frag_count"] = A["SMILES"].apply(fragment_count) ######################## NEW 27_03

A1 = A.iloc[:,1:]

A1.to_csv("Curated_step_2_based_on_unique_stand_smiles_1_Harmonised_List.csv",index=False)

A1.shape
#(4073, 13)



############
#######################################################
#################### End of Step 2 ####################
#######################################################
############ 


A = pd.read_csv("Curated_step_2_based_on_unique_stand_smiles_1_Harmonised_List.csv")

from rdkit import Chem

def valid_smiles(smiles):
    if pd.isna(smiles):
        return False
    try:
        return Chem.MolFromSmiles(smiles) is not None
    except:
        return False

A["smiles_valid"] = A["SMILES"].apply(valid_smiles)


from rdkit import Chem

def sanitize_ok(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        if mol is None:
            return False
        Chem.SanitizeMol(mol)
        return True
    except:
        return False

A["sanitize_ok"] = A["SMILES"].apply(sanitize_ok)


def canonical(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
        return Chem.MolToSmiles(mol)
    except:
        return None

A["canonical_smiles"] = A["SMILES"].apply(canonical)


A = A[A['smiles_valid'] & A['sanitize_ok'] & A['canonical_smiles'].notna()]

A = A.iloc[:, :-3]

A.to_csv("Curated_step_3_validsmiles_sanitize_can_smi_Harmonised_List.csv",index=False)

A1 = A[["SMILES","Substance.name"]]

A1.to_csv("Curation_step_4_Name_vs_Smiles_test.csv")

############
#######################################################
#################### End of Step 3 ####################
#######################################################
############ Proceed to step 4 by checking names vs smiles (before going down)! This is what we have done - we produced the file "Sol_After_Curation_step_4_on_14_08_2026.csv". You only have to follow the code below. 



from padelpy import padeldescriptor
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit import RDLogger
import pandas as pd
from rdkit.Chem import Descriptors
from rdkit.Chem import AllChem


def standardize_smiles2(smiles):
    """
    Standardize a SMILES string using the RDKit/ChEMBL pipeline.
    Steps:
        1. parse safely
        2. normalize functional groups
        3. keep largest fragment (remove salts)
        4. neutralize charges
        5. return canonical SMILES
    """
    if smiles is None:
        return None
    try:
        # safe parsing
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        if mol is None:
            return None
        # sanitize molecule
        Chem.SanitizeMol(mol, catchErrors=True)
        # normalize functional groups
        mol = normalizer.normalize(mol)
        # keep largest fragment
        mol = largest_fragment_chooser.choose(mol)
        # neutralize charges
        mol = uncharger.uncharge(mol)
        # canonical SMILES
        return Chem.MolToSmiles(mol)
    except:
        return None

# optional: suppress RDKit warnings
RDLogger.DisableLog('rdApp.*')

# initialize standardization tools once (faster)
normalizer = rdMolStandardize.Normalizer()
largest_fragment_chooser = rdMolStandardize.LargestFragmentChooser()
uncharger = rdMolStandardize.Uncharger()

A = pd.read_csv("Sol_After_Curation_step_4_on_14_08_2026.csv")

A["standard_smiles"] = A["standard_smiles_1"].apply(standardize_smiles2)

B = A.dropna(subset=['standard_smiles']).drop_duplicates(subset=['standard_smiles'])


df = B












df["LabuteASA"] = df["standard_smiles"].apply(LabuteASA) ######################## NEW 28_03
df["BalabanJ"] = df["standard_smiles"].apply(BalabanJ) ######################## NEW 28_03
df["BertzCT"] = df["standard_smiles"].apply(BertzCT) ######################## NEW 28_03

missing_smiles_df = df[df["standard_smiles"].isna()]

#>>> missing_smiles_df.shape
#(0, 29) 

smi = pd.DataFrame({
    "SMILES": df["standard_smiles"],
    "ID": df["CID"].astype(str)
})

smi.to_csv("Standardized_smiles.smi", sep=" ", index=False, header=False)

padeldescriptor(
    mol_dir='Standardized_smiles.smi',
    d_file='Padel_descriptors_for_Standardized_smiles.csv',
    d_2d=True,
    d_3d=False,
    detectaromaticity=True,
    removesalt=True,
    retainorder=True,
    maxruntime=30000
)

df.to_csv("Sol_Phase_2_After_Curation_step_4_on_14_08_2026.csv")


############### Do ovdje smo stali 07/04/2026 jer veći kompjuter vrti račune

inp = pd.read_csv("Sol_Phase_2_After_Curation_step_4_on_14_08_2026.csv")
from rdkit import Chem
from rdkit.DataStructs import BulkTanimotoSimilarity

ids=inp["CID"]
smiles = inp["standard_smiles"]

# convert SMILES → RDKit molecules
mols = [Chem.MolFromSmiles(s) for s in smiles]

# compute Morgan fingerprints (ECFP4)
from rdkit.Chem import rdFingerprintGenerator

fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
valid_indices = [i for i, m in enumerate(mols) if m is not None]
fps = [fpgen.GetFingerprint(mols[i]) for i in valid_indices]

from rdkit import DataStructs
import numpy as np

X = []
for fp in fps:
    arr = np.zeros((2048,), dtype=int)
    DataStructs.ConvertToNumpyArray(fp, arr)
    X.append(arr)


df_fp = pd.DataFrame(X, columns=[f'FP_{i}' for i in range(2048)])

inp8=[df,df_fp]
inp9=pd.concat(inp8,axis=1)

inp9 = inp9.dropna(subset=['standard_smiles'])

inp9.to_csv("Sol_Phase_3_all_ready_to_be_merged_with_Padel_After_Curation_step_4_on_14_08_2026.csv",index=False)

A = pd.read_csv("Padel_descriptors_for_Standardized_smiles.csv")


inp_Pad = A.rename(columns={'Name': 'CID'})

inp9["CID"] = inp9["CID"].astype(int)
inp_Pad["CID"] = inp_Pad["CID"].astype(int)



#### Remove all regression unnecessary columns: ####

# 1. List your explicitly named core columns
core_cols = ['CID', 'band_eye', 'band_inhal', 'band_skin_local', 'band_skin_sys', 'LabuteASA', 'BalabanJ', 'BertzCT']

# 2. Dynamically generate the FP column names from FP_0 to FP_2047
fp_cols = [f'FP_{i}' for i in range(2048)]

# 3. Combine both lists
keep_cols = core_cols + fp_cols

# 4. Filter the dataframe to keep only these columns
inp9 = inp9[keep_cols]

inp_h=pd.merge(inp9, inp_Pad, on='CID')

inp_h = inp_h.drop_duplicates(subset=['CID'], keep='first')

inp_h.to_csv("Sol_Phase_4_ready_for_regression_After_Curation_step_4_on_14_08_2026.csv")


### Go to Toward_multiclass_FSLCorTI_XGB_classification_code_new_2.py

band_to_int = {
    "n.a.": 0,
    "A": 1,
    "B": 2,
    "C": 3,
    "D": 4,
    "E": 5
}

y = df["band_eye"].map(band_to_int)






### REG_II: (more vars):

inp9 = pd.read_csv("Sol_Phase_3_all_ready_to_be_merged_with_Padel_After_Curation_step_4_on_14_08_2026.csv")

A = pd.read_csv("Padel_descriptors_for_Standardized_smiles.csv")

inp_Pad = A.rename(columns={'Name': 'CID'})

inp9["CID"] = inp9["CID"].astype(int)
inp_Pad["CID"] = inp_Pad["CID"].astype(int)

core_cols = ['CID', 'frag_flag', 'frag_count', 'standard_smiles', 'band_eye', 'band_inhal', 'band_skin_local', 'band_skin_sys', 'LabuteASA', 'BalabanJ', 'BertzCT'] #added: 'frag_flag', 'frag_count', 'standard_smiles'

# 2. Dynamically generate the FP column names from FP_0 to FP_2047
fp_cols = [f'FP_{i}' for i in range(2048)]

# 3. Combine both lists
keep_cols = core_cols + fp_cols

# 4. Filter the dataframe to keep only these columns
inp9 = inp9[keep_cols]

inp_h=pd.merge(inp9, inp_Pad, on='CID')

inp_h = inp_h.drop_duplicates(subset=['CID'], keep='first')

inp_h.to_csv("Sol_Phase_4_ready_for_II_regression_After_Curation_step_4_on_14_08_2026.csv",index=False)



from padelpy import padeldescriptor
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit import RDLogger
import pandas as pd
from rdkit.Chem import Descriptors
from rdkit.Chem import AllChem

# optional: suppress RDKit warnings
RDLogger.DisableLog('rdApp.*')

# initialize standardization tools once (faster)
normalizer = rdMolStandardize.Normalizer()
largest_fragment_chooser = rdMolStandardize.LargestFragmentChooser()
uncharger = rdMolStandardize.Uncharger()


padeldescriptor(
    mol_dir='Standardized_smiles.smi',
    d_file='ECHA_ExtendedFingerprinter_for_Hazard_Bands.csv',
    descriptortypes='../Similarity/Fingerprints/ExtendedFingerprinter.xml', # Critical
    detectaromaticity=True,
    removesalt=True,
    standardizenitro=True,
    standardizetautomers=True,
    fingerprints=True,
    d_2d=False,
    d_3d=False,
    retainorder=True,
    maxruntime=30000
)


padeldescriptor(
    mol_dir='Standardized_smiles.smi',
    d_file='ECHA_AtomPairs2DFingerprinter_for_Hazard_Bands.csv',
    descriptortypes='../Similarity/Fingerprints/AtomPairs2DFingerprinter.xml', # Critical
    detectaromaticity=True,
    removesalt=True,
    standardizenitro=True,
    standardizetautomers=True,
    fingerprints=True,
    d_2d=False,
    d_3d=False,
    retainorder=True,
    maxruntime=30000
)


padeldescriptor(
    mol_dir='Standardized_smiles.smi',
    d_file='ECHA_EStateFingerprinter_for_Hazard_Bands.csv',
    descriptortypes='../Similarity/Fingerprints/EStateFingerprinter.xml', # Critical
    detectaromaticity=True,
    removesalt=True,
    standardizenitro=True,
    standardizetautomers=True,
    fingerprints=True,
    d_2d=False,
    d_3d=False,
    retainorder=True,
    maxruntime=30000
)



padeldescriptor(
    mol_dir='Standardized_smiles.smi',
    d_file='ECHA_Fingerprinter_for_Hazard_Bands.csv',
    descriptortypes='../Similarity/Fingerprints/Fingerprinter.xml', # Critical
    detectaromaticity=True,
    removesalt=True,
    standardizenitro=True,
    standardizetautomers=True,
    fingerprints=True,
    d_2d=False,
    d_3d=False,
    retainorder=True,
    maxruntime=30000
)


padeldescriptor(
    mol_dir='Standardized_smiles.smi',
    d_file='ECHA_GraphOnlyFingerprinter_for_Hazard_Bands.csv',
    descriptortypes='../Similarity/Fingerprints/GraphOnlyFingerprinter.xml', # Critical
    detectaromaticity=True,
    removesalt=True,
    standardizenitro=True,
    standardizetautomers=True,
    fingerprints=True,
    d_2d=False,
    d_3d=False,
    retainorder=True,
    maxruntime=30000
)


padeldescriptor(
    mol_dir='Standardized_smiles.smi',
    d_file='ECHA_KlekotaRothFingerprinter_for_Hazard_Bands.csv',
    descriptortypes='../Similarity/Fingerprints/KlekotaRothFingerprinter.xml', # Critical
    detectaromaticity=True,
    removesalt=True,
    standardizenitro=True,
    standardizetautomers=True,
    fingerprints=True,
    d_2d=False,
    d_3d=False,
    retainorder=True,
    maxruntime=30000
)



padeldescriptor(
    mol_dir='Standardized_smiles.smi',
    d_file='ECHA_MACCSFingerprinter_for_Hazard_Bands.csv',
    descriptortypes='../Similarity/Fingerprints/MACCSFingerprinter.xml', # Critical
    detectaromaticity=True,
    removesalt=True,
    standardizenitro=True,
    standardizetautomers=True,
    fingerprints=True,
    d_2d=False,
    d_3d=False,
    retainorder=True,
    maxruntime=30000
)

padeldescriptor(
    mol_dir='Standardized_smiles.smi',
    d_file='ECHA_PubchemFingerprinter_for_Hazard_Bands.csv',
    descriptortypes='../Similarity/Fingerprints/PubchemFingerprinter.xml', # Critical
    detectaromaticity=True,
    removesalt=True,
    standardizenitro=True,
    standardizetautomers=True,
    fingerprints=True,
    d_2d=False,
    d_3d=False,
    retainorder=True,
    maxruntime=30000
)



padeldescriptor(
    mol_dir='Standardized_smiles.smi',
    d_file='ECHA_SubstructureFingerprinter_for_Hazard_Bands.csv',
    descriptortypes='../Similarity/Fingerprints/SubstructureFingerprinter.xml', # Critical
    detectaromaticity=True,
    removesalt=True,
    standardizenitro=True,
    standardizetautomers=True,
    fingerprints=True,
    d_2d=False,
    d_3d=False,
    retainorder=True,
    maxruntime=30000
)



