
import pandas as pd
import re

#df = pd.read_csv("GHS_codes_of_cids_6_from_Padel_of_Hazard_Classes.csv")

import ast
import pandas as pd

A = pd.read_csv("Curated_step_3_Hazard_Bands_3.csv")

def transform_to_legacy_string(item):
    # Convert string representation of list back to actual Python list if needed
    if isinstance(item, str):
        try:
            item = ast.literal_eval(item)
        except (ValueError, SyntaxError):
            return item
            
    if isinstance(item, list):
        return "; ".join(item)
    return str(item)

# Convert your 'hlist' column to the 'H_codes' format expected by your original script
df["H_codes"] = df["hlist"].apply(transform_to_legacy_string)



#df = pd.read_csv("Curated_GHS_codes_of_All_Hazard_cids_not_in_GHS_cids.csv")

# Drop rows where PubChem had no GHS page (HTTP 404)
df = df[~df["H_codes"].astype(str).str.contains("HTTP 404", na=False)].copy()

def has_hcode(hlist, pattern):
    return any(re.match(pattern, h) for h in hlist)

def split_hcodes(s):
    return re.findall(r'H\d{3}', str(s))

hazard_map = {
    "Explosives": r"H200|H201|H202|H203|H204|H205|H209|H210|H211",
    "Desensitized Explosives": r"H206|H207|H208",
    "Flammable_Gases": r"H220|H221|H230|H231|H232",
    "Aerosols": r"H222|H223|H229",
    "Flammable_Liquids": r"H224|H225|H226|H227",
    "Flammable_Solids": r"H228",
    "Self_Reactive_Organic_Peroxide": r"H240|H241|H242",
    "Pyrophoric_Liquids": r"H250",
    "Pyrophoric_Solids": r"H250",
    "Self_Heating": r"H251|H252",
    "Water_Reactive": r"H260|H261",
    "Oxidizing_Gases": r"H270",
    "Oxidizing_Liquids_and_Solids": r"H271|H272",
    "Gases_Under_Pressure": r"H280|H281",
    "Chemicals_Under_Pressure": r"H282|H283|H284",
    "Corrosive_to_Metals": r"H290",
    "Acute_Toxicity_Oral": r"H300|H301|H302|H303",
    "Aspiration_Hazard": r"H304|H305",
    "Acute_Toxicity_Dermal": r"H310|H311|H312|H313",
    "Skin_Corrosion_Irritation": r"H314|H315|H316",
    "Skin_Sensitization": r"H317",
    "Serious_Eye_Damage_Irritation":  r"H318|H319|H320",
    "Acute_Toxicity_Inhalation": r"H330|H331|H332|H333",
    "Respiratory_Sensitization": r"H334",
    "Germ_Cell_Mutagenicity": r"H340|H341",
    "Carcinogenicity": r"H350|H351|H351i",
    "Reproductive_Toxicity": r"H360|H360F|H360D|H360FD|H360Fd|H360Df|H361|H361f|H361d|H361fd",
    "Reproductive_Toxicity_Lactation_Eff.": r"H362",
    "STOT_SE": r"H370|H371|H335|H336",
    "STOT_RE":  r"H372|H373",
    "Aquatic_Acute": r"H400|H401|H402",
    "Aquatic_Chronic": r"H410|H411|H412|H413",
    "Ozone_Hazard": r"H420",
    "Global_Warming": r"H421"
}

for hazard, pattern in hazard_map.items():
    df[hazard] = df["H_codes"].apply(
        lambda x: int(has_hcode(split_hcodes(x), pattern))
    )

# df.to_csv("GHS_Classes_Binaries_of_cids_6_from_Padel_of_Hazard_Classes.csv",index=False)

df.to_csv("GHS_Classes_Binaries_of_Curated_step_3_Hazard_Bands_3.csv",index=False)

df = pd.read_csv("GHS_Classes_Binaries_of_Curated_step_3_Hazard_Bands_3.csv")

df2= pd.read_csv("Sol_Phase_4_ready_for_II_regression_After_Curation_step_4_on_14_08_2026.csv")

df["CID"] = df["CID"].astype(int)
df2["CID"] = df2["CID"].astype(int)

cols_to_drop = [col for col in df.columns if col in df2.columns and col != 'CID']

df.drop(columns=cols_to_drop, inplace=True)

merged_df = pd.merge(df, df2, on='CID', how='inner')

all_columns = merged_df.columns.tolist()

print(all_columns)

merged_df.to_csv("With_Also_GHS_Classes_Sol_Phase_4_ready_for_II_regression_After_Curation_step_4_on_27_08_2026_3.csv",index=False)






### In the future:

import pandas as pd

df = pd.read_csv("With_Also_GHS_Classes_Sol_Phase_4_ready_for_II_regression_After_Curation_step_4_on_14_08_2026.csv")

cols_to_drop = ['CAS.number', 'CID', 'SMILES', 'Substance.name', 'EC.number', 'Index.number', 'Hazard.class..category.and.statement.code.s.', 'ATP', 'From', 'To', 'standard_smiles_1', 'hazard_info', 'hlist', 'H300_cat1', 'H310_cat1', 'H330_cat1', 'E_SDS_required', 'H_codes', 'standard_smiles']

Hazard_band_cols = ['band_eye', 'band_inhal', 'band_skin_local', 'band_skin_sys'] # For regression

GHS_Classes_binaries_cols = ['Explosives', 'Desensitized Explosives', 'Flammable_Gases', 'Aerosols', 'Flammable_Liquids', 'Flammable_Solids', 'Self_Reactive_Organic_Peroxide', 'Pyrophoric_Liquids', 'Pyrophoric_Solids', 'Self_Heating', 'Water_Reactive', 'Oxidizing_Gases', 'Oxidizing_Liquids_and_Solids', 'Gases_Under_Pressure', 'Chemicals_Under_Pressure', 'Corrosive_to_Metals', 'Acute_Toxicity_Oral', 'Aspiration_Hazard', 'Acute_Toxicity_Dermal', 'Skin_Corrosion_Irritation', 'Skin_Sensitization', 'Serious_Eye_Damage_Irritation', 'Acute_Toxicity_Inhalation', 'Respiratory_Sensitization', 'Germ_Cell_Mutagenicity', 'Carcinogenicity', 'Reproductive_Toxicity', 'Reproductive_Toxicity_Lactation_Eff.', 'STOT_SE', 'STOT_RE', 'Aquatic_Acute', 'Aquatic_Chronic', 'Ozone_Hazard', 'Global_Warming']

cols_to_keep_for_regr = ['frag_flag', 'frag_count']

df.drop(columns=cols_to_drop, inplace=True)


# For GHS_Classes regression:

Y = df['Explosives'] 

df.drop(columns=GHS_Classes_binaries_cols, inplace=True)
df.drop(columns=Hazard_band_cols, inplace=True)


# For Hazard_bands:

band_to_int = {
    "n.a.": 0,
    "A": 1,
    "B": 2,
    "C": 3,
    "D": 4,
    "E": 5
}

Y = df["band_eye"].map(band_to_int)

df.drop(columns=GHS_Classes_binaries_cols, inplace=True)
df.drop(columns=Hazard_band_cols, inplace=True)

#>>> counts = np.bincount(Y)
#>>> for value, count in enumerate(counts):
#...     print(f"Number of {value}: {count}")

# And follow Toward_multiclass_FSLCorTI_XGB_classification_code_new_2.py !

