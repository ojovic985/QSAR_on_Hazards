
import pandas as pd
import re

#df = pd.read_csv("GHS_codes_of_cids_6_from_Padel_of_Hazard_Classes.csv")

#df = pd.read_csv("Curated_GHS_codes_of_All_Hazard_cids_not_in_GHS_cids.csv")

df = pd.read_csv("GHS_Codes_CORR_27082026.csv")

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

df.to_csv("GHS_Classes_Binaries_CORR_27082026.csv",index=False)

h_dummies = df['H_codes'].str.get_dummies(sep='; ').astype(int)

Final_X = pd.concat([df['CID'], h_dummies], axis=1)

Final_X.to_csv("GHS_261377_H_codes_Binaries_for_CORR_27082026.csv",index=False)


