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



compounds = load_reach_compounds("PubChem_compound_CID__8LdWVstRru2ZwybapKJv_Z92xBaxeBzXZvIHm33jFZp9-ik.json")

df_3 = pd.read_csv("PubChem_compound_CID__0Jd1oM3IqHSfWiBDojtpZJEHHGdbq8Equw_aZqAeyGegB_Q.csv")

df_4=df_3[["Compound_CID","Name","Molecular_Formula","SMILES","InChIKey","Charge"]]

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

df=df_4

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

def standardize_smiles(smiles):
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











df["standard_smiles"] = df["SMILES"].apply(standardize_smiles)

df["frag_flag"] = df["SMILES"].apply(fragmentation_flag) ######################## NEW 27_03
df["frag_count"] = df["SMILES"].apply(fragment_count) ######################## NEW 27_03

df["LabuteASA"] = df["standard_smiles"].apply(LabuteASA) ######################## NEW 28_03
df["BalabanJ"] = df["standard_smiles"].apply(BalabanJ) ######################## NEW 28_03
df["BertzCT"] = df["standard_smiles"].apply(BertzCT) ######################## NEW 28_03

df=df.rename(columns={"Compound_CID": "CID", "Molecular_Formula": "Formula", "Charge": "charge"})

inp4 = df[["standard_smiles","CID"]].dropna()



#>>> inp4.shape
#(249543, 2) - so 24 compounds have standard smiles as Na

#>>> inp4 = df[["CID"]].dropna()
#>>> inp4.shape
#(249567, 1)

missing_smiles_df = df[df["standard_smiles"].isna()]

missing_smiles_df.to_csv("24_comps_whose_standard_smiles_produced_NA.csv",index=False) ####Important



inp5=inp4[["CID"]]

inp6=pd.merge(inp5, df, on='CID')


smi = pd.DataFrame({
    "SMILES": inp6["standard_smiles"],
    "ID": inp6["CID"].astype(str)
})

inp6.to_csv("Temp_save_before_Padel_descriptors_with_smiles.csv")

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

############### Do ovdje smo stali 07/04/2026 jer veći kompjuter vrti račune

inp = pd.read_csv("Temp_save_before_Padel_descriptors_with_smiles.csv")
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

#>>> len(valid_indices)
#249391


from rdkit import DataStructs
import numpy as np


X = []
for fp in fps:
    arr = np.zeros((2048,), dtype=int)
    DataStructs.ConvertToNumpyArray(fp, arr)
    X.append(arr)


inp_filtered = inp.iloc[valid_indices].reset_index(drop=True)
del inp

for i in range(4, 50):
   ran1=i*5000
   if (i*5000 +5000 < len(X)):
      ran2=i*5000 +5000
   else:
      ran2=len(X)
   X_chunk2=X[ran1:ran2]
   df_chunk2 = pd.DataFrame(X_chunk2, columns=[f'FP_{j}' for j in range(2048)])
   df_chunk2 = df_chunk2.reset_index(drop=True)
   INP2 = inp_filtered.iloc[ran1 : ran2].reset_index(drop=True)
   OUT2=pd.concat([INP2,df_chunk2],axis=1)
   OUT2.to_csv(f"Indep_vars_Morgan_and_rest_without_Padel_slice_{i-1}.csv",index=False)
   del df_chunk2, INP2, OUT2


import pandas as pd

X=[]

for i in range(1, 49):
   inp=pd.read_csv(f"Indep_vars_Morgan_and_rest_without_Padel_slice_{i}.csv")
   if i==1:
      X = inp
      del inp
   else:
      X = pd.concat([X,inp],axis=0)
      del inp



inp["CID"] = inp["CID"].astype(int)
inp_Pad["CID"] = inp_Pad["CID"].astype(int)
inp_Pad = pd.read_csv("Padel_descriptors_for_Standardized_smiles.csv")

inp_Pad = inp_Pad.rename(columns={'Name': 'CID'})

inp7=pd.merge(inp, inp_Pad, on='CID')

inp7.to_csv("Output.csv", index=False)

inp7 = pd.read_csv("Output.csv")

cids = inp7["CID"].tolist()



###################### Code for hazard extraction 01/04/2026 ################################

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

def pubchem_session():
    s = requests.Session()
    retries = Retry(
        total=8,
        backoff_factor=1.5,
        status_forcelist=[429,500,502,503,504],
        allowed_methods=["GET"]
    )
    s.mount("https://", HTTPAdapter(max_retries=retries))
    s.headers.update({
        "User-Agent": "QSAR hazard research (contact: ozren_jovic@yahoo.com)"
    })
    return s

session = pubchem_session()


def get_hazard_section(cid, session):
    url = (
        f"https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/{cid}/JSON"
        "?heading=Hazard%20Classes%20and%20Categories"
    )
    r = session.get(url, timeout=20)
    if r.status_code != 200:
        return None
    return r.json()


def extract_hazards(data):
    hazards = []
    def walk(obj):
        if isinstance(obj, dict):
            if obj.get("TOCHeading") == "Hazard Classes and Categories":
                for info in obj.get("Information", []):
                    for s in info.get("Value", {}).get("StringWithMarkup", []):
                        hazards.append(s["String"])
            for v in obj.values():
                walk(v)
        elif isinstance(obj, list):
            for item in obj:
                walk(item)
    walk(data)
    return hazards



results = []

for i, cid in enumerate(cids):
    data = get_hazard_section(cid, session)
    hazards = extract_hazards(data) if data else []
    results.append({
        "CID": cid,
        "Hazard_Classes": "; ".join(hazards)
    })
    if i % 200 == 0:
        print(i)


hazards_df = pd.DataFrame(results)

hazards_df.to_csv("Rest_of_output.csv", index=False)

###################### Code for hazard extraction 01/04/2026 ################################



####### Creating fingerprints - alternatively, already generated PubChem descriptors are in directory "Gen_Finger" ######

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
    d_file='PubChem_ExtendedFingerprinter_for_Hazard_Bands.csv',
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
    d_file='PubChem_AtomPairs2DFingerprinter_for_Hazard_Bands.csv',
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
    d_file='PubChem_EStateFingerprinter_for_Hazard_Bands.csv',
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
    d_file='PubChem_Fingerprinter_for_Hazard_Bands.csv',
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
    d_file='PubChem_GraphOnlyFingerprinter_for_Hazard_Bands.csv',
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
    d_file='PubChem_MACCSFingerprinter_for_Hazard_Bands.csv',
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
    d_file='PubChem_PubchemFingerprinter_for_Hazard_Bands.csv',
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
    d_file='PubChem_SubstructureFingerprinter_for_Hazard_Bands.csv',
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




