GHS_CLASSES = {

    # ---------------- HEALTH HAZARDS ----------------
    "Acute_Toxicity_Oral": {
        "categories": ["1", "2", "3", "4", "5"],
        "aliases": [
            "Acute toxicity (Oral)",
            "Acute Tox. Oral",
        ],
    },
    "Acute_Toxicity_Dermal": {
        "categories": ["1", "2", "3", "4", "5"],
        "aliases": [
            "Acute toxicity (Dermal)",
            "Acute Tox. Dermal",
        ],
    },
    "Acute_Toxicity_Inhalation": {
        "categories": ["1", "2", "3", "4"],
        "aliases": [
            "Acute toxicity (Inhalation)",
            "Acute Tox. Inh",
            "Acute toxicity (Inhalation: Dusts and mists)", # ADDED
            "Acute toxicity (inhalation) - category", # ADDED
        ],
    },
    "Skin_Corrosion_Irritation": {
        "categories": ["1", "1A", "1B", "1C", "2"],
        "aliases": [
            "Skin corrosion/irritation",
            "Skin Corr./Irrit.",
            "Skin Corr.", # ADDED and before, without this ENTIRELY DIFFERENT LEVEL OF INFORMATION/I.E. MISINFORMATION was obtained!
            "Skin Irrit.", # ADDED and before, without this ENTIRELY DIFFERENT LEVEL OF INFORMATION/I.E. MISINFORMATION was obtained!
        ],
    },
    "Serious_Eye_Damage_Irritation": {
        "categories": ["1", "2A", "2B"],
        "aliases": [
            "Serious eye damage/eye irritation",
            "Eye Dam./Irrit.",
        ],
    },
    "Skin_Sensitization": {
        "categories": ["1", "1A", "1B"],
        "aliases": [
            "Skin sensitization",
            "Skin Sens.",
        ],
    },
    "Respiratory_Sensitization": {
        "categories": ["1", "1A", "1B"],
        "aliases": [
            "Respiratory sensitization",
            "Resp. Sens.",
        ],
    },
    "Germ_Cell_Mutagenicity": {
        "categories": ["1A", "1B", "2"],
        "aliases": [
            "Germ cell mutagenicity",
            "Muta.",
            "Mutagenicity",
        ],
    },
    "Carcinogenicity": {
        "categories": ["1A", "1B", "2"],
        "aliases": [
            "Carcinogenicity",
            "Carc.",
        ],
    },
    "Reproductive_Toxicity": {
        "categories": ["1A", "1B", "2"],
        "aliases": [
            "Reproductive toxicity",
            "Repr.",
        ],
    },
    "STOT_SE": {
        "categories": ["1", "2", "3"],
        "aliases": [
            "Specific target organ toxicity - Single exposure",
            "STOT SE",
        ],
    },
    "STOT_RE": {
        "categories": ["1", "2"],
        "aliases": [
            "Specific target organ toxicity - Repeated exposure",
            "STOT RE",
        ],
    },
    "Aspiration_Hazard": {
        "categories": ["1"],
        "aliases": [
            "Aspiration hazard",
            "Asp. Tox.",
        ],
    },
    # ---------------- ENVIRONMENTAL ----------------
    "Aquatic_Acute": {
        "categories": ["1"],
        "aliases": [
            "Hazardous to the aquatic environment (Acute)",
            "Aquatic Acute",
        ],
    },
    "Aquatic_Chronic": {
        "categories": ["1", "2", "3", "4"],
        "aliases": [
            "Hazardous to the aquatic environment (Long-term)",
            "Aquatic Chronic",
        ],
    },
    # ---------------- PHYSICAL HAZARDS ----------------
    "Flammable_Gases": {
        "categories": ["1", "2"],
        "aliases": [
            "Flammable gases",
            "Flam. Gas",
        ],
    },
    "Gases_Under_Pressure": {
        "categories": [
            "Compressed",
            "Liquefied",
            "Refrigerated liquefied",
            "Dissolved",
            "Low pressure liquefied gas",
        ],
        "aliases": [
            "Gases under pressure",
            "Press. Gas",
        ],
    },
    "Flammable_Liquids": {
        "categories": ["1", "2", "3", "4"],
        "aliases": [
            "Flammable liquids",
            "Flam. Liq.",
        ],
    },
    "Flammable_Solids": {
        "categories": ["1", "2"],
        "aliases": [
            "Flammable solids",
            "Flam. Sol.",
        ],
    },
}


CAT_REGEX = r'(1A|1B|1C|2A|2B|[1-5]|Compressed|Liquefied|Refrigerated liquefied|Dissolved|Low pressure liquefied gas)'



import re

def build_patterns(ghs_dict):
    patterns = {}
    for cls, info in ghs_dict.items():
        alias_pattern = "|".join([re.escape(a) for a in info["aliases"]])
        pat = rf'({alias_pattern}).*?(?:Category\s*)?{CAT_REGEX}'
        patterns[cls] = re.compile(pat, re.IGNORECASE)
    return patterns

PATTERNS = build_patterns(GHS_CLASSES)


def parse_ghs(text):
    # ---- normalize to string ----
    if isinstance(text, list):
        text = " ; ".join(text)        
    if not isinstance(text, str):
        return {cls: None for cls in GHS_CLASSES}
    result = {cls: None for cls in GHS_CLASSES}    
    for cls, pat in PATTERNS.items():
        m = pat.search(text)
        if m:
            cat = re.search(CAT_REGEX, m.group(0), re.IGNORECASE)
            if cat:
                result[cls] = cat.group(0)
    return result

import pandas as pd

df_1 = pd.read_csv("pubchem_hazard_classes.csv")

df_2 = pd.read_csv("Rest_1_of_hazards_of_Hazard_Classes_and_Categories.csv")

df_3 = pd.read_csv("Rest_2_of_hazards_of_Hazard_Classes_and_Categories.csv")

df_4 = pd.read_csv("Hazard_classes_for_GHS_All_cids_not_in_Hazard_Classes_04_06_2026.csv") # Added

df= pd.concat([df_1,df_2,df_3,df_4],axis=0)

inp4 = df[["CID","Hazard_Classes"]].dropna()

inp4_only_na = df[df["Hazard_Classes"].isna()] ################ important

inp4_only_na.to_csv("Only_CIDs_of_Hazard_Classes_with_NA.csv",index=False)

df=inp4

df_ghs = df["Hazard_Classes"].apply(parse_ghs).apply(pd.Series)

df1=pd.concat([df,df_ghs],axis=1)

df1=df1.drop(["Hazard_Classes"], axis=1)

df.to_csv("All_String_Hazard_classes.csv",index=False)

df1.to_csv("Classes_of_All_Hazard_classes.csv",index=False)

df1["Acute_Toxicity_Oral"].notna().sum()


subset = (df1.loc[df1["Acute_Toxicity_Oral"].notna(), ["CID", "Acute_Toxicity_Oral"]].copy())
subset.to_csv("Acute_Toxicity_Oral_Hazards.csv",index=False)

subset = (df1.loc[df1["Acute_Toxicity_Dermal"].notna(), ["CID", "Acute_Toxicity_Dermal"]].copy())
subset.to_csv("Acute_Toxicity_Dermal_Hazards.csv",index=False)

subset = (df1.loc[df1["Acute_Toxicity_Inhalation"].notna(), ["CID", "Acute_Toxicity_Inhalation"]].copy())
subset.to_csv("Acute_Toxicity_Inhalation.csv",index=False)

subset = (df1.loc[df1["Skin_Corrosion_Irritation"].notna(), ["CID", "Skin_Corrosion_Irritation"]].copy())
subset.to_csv("Skin_Corrosion_Irritation.csv",index=False)

subset = (df1.loc[df1["Serious_Eye_Damage_Irritation"].notna(), ["CID", "Serious_Eye_Damage_Irritation"]].copy())
subset.to_csv("Serious_Eye_Damage_Irritation.csv",index=False)

subset = (df1.loc[df1["Skin_Sensitization"].notna(), ["CID", "Skin_Sensitization"]].copy())
subset.to_csv("Skin_Sensitization.csv",index=False)

subset = (df1.loc[df1["Germ_Cell_Mutagenicity"].notna(), ["CID", "Germ_Cell_Mutagenicity"]].copy())
subset.to_csv("Germ_Cell_Mutagenicity.csv",index=False)

subset = (df1.loc[df1["Carcinogenicity"].notna(), ["CID", "Carcinogenicity"]].copy())
subset.to_csv("Carcinogenicity.csv",index=False)

subset = (df1.loc[df1["Reproductive_Toxicity"].notna(), ["CID", "Reproductive_Toxicity"]].copy())
subset.to_csv("Reproductive_Toxicity.csv",index=False)

subset = (df1.loc[df1["Respiratory_Sensitization"].notna(), ["CID", "Respiratory_Sensitization"]].copy())
subset.to_csv("Respiratory_Sensitization.csv",index=False)

subset = (df1.loc[df1["STOT_SE"].notna(), ["CID", "STOT_SE"]].copy())
subset.to_csv("STOT_SE.csv",index=False)

subset = (df1.loc[df1["STOT_RE"].notna(), ["CID", "STOT_RE"]].copy())
subset.to_csv("STOT_RE.csv",index=False)

subset = (df1.loc[df1["Aspiration_Hazard"].notna(), ["CID", "Aspiration_Hazard"]].copy())
subset.to_csv("Aspiration_Hazard.csv",index=False)

subset = (df1.loc[df1["Aquatic_Acute"].notna(), ["CID", "Aquatic_Acute"]].copy())
subset.to_csv("Aquatic_Acute.csv",index=False)

subset = (df1.loc[df1["Aquatic_Chronic"].notna(), ["CID", "Aquatic_Chronic"]].copy())
subset.to_csv("Aquatic_Chronic.csv",index=False)

subset = (df1.loc[df1["Flammable_Gases"].notna(), ["CID", "Flammable_Gases"]].copy())
subset.to_csv("Flammable_Gases.csv",index=False)

subset = (df1.loc[df1["Gases_Under_Pressure"].notna(), ["CID", "Gases_Under_Pressure"]].copy())
subset.to_csv("Gases_Under_Pressure.csv",index=False)

subset = (df1.loc[df1["Flammable_Liquids"].notna(), ["CID", "Flammable_Liquids"]].copy())
subset.to_csv("Flammable_Liquids.csv",index=False)

subset = (df1.loc[df1["Flammable_Solids"].notna(), ["CID", "Flammable_Solids"]].copy())
subset.to_csv("Flammable_Solids.csv",index=False)

#Results:

df1["Acute_Toxicity_Oral"].notna().sum()
#1604
df1['Acute_Toxicity_Oral'].value_counts()

Acute_Toxicity_Oral
4    872
3    406
5    149
2    149
1     28


df1['Acute_Toxicity_Dermal'].value_counts()
#805
Acute_Toxicity_Dermal
3    285
4    272
1     98
2     75
5     75

df1["Acute_Toxicity_Inhalation"].notna().sum()
#360

df1['Acute_Toxicity_Inhalation'].value_counts()
Acute_Toxicity_Inhalation
2    152
3     80
4     65
1     63



df1["Skin_Corrosion_Irritation"].notna().sum()
#1172

df1['Skin_Corrosion_Irritation'].value_counts()

Skin_Corrosion_Irritation
2     577
1     248
3     216
1A    115
1B     10
1C      6


df1["Serious_Eye_Damage_Irritation"].notna().sum()
#1590

df1['Serious_Eye_Damage_Irritation'].value_counts()
1     510
2A    455
2B    421
2     204

df1["Skin_Sensitization"].notna().sum()
#10891

df1['Skin_Sensitization'].value_counts()
1     9713
1B     862
1A     316


df1["Respiratory_Sensitization"].notna().sum()
#2821

df1['Respiratory_Sensitization'].value_counts()
1     2739
1B      42
1A      40


df1["Germ_Cell_Mutagenicity"].notna().sum()
#2143

df1['Germ_Cell_Mutagenicity'].value_counts()
2     1733
1B     393
1A      17

df1["Carcinogenicity"].notna().sum()
#4036


df1['Carcinogenicity'].value_counts()
2     2504
1B    1006
1A     522
1        4

df1["Reproductive_Toxicity"].notna().sum()
#5137

df1['Reproductive_Toxicity'].value_counts()
2     2818
1B    1719
1A     593
1        7


df1["STOT_SE"].notna().sum()
#177847

df1['STOT_SE'].value_counts()
3    176456
1       852
2       539


df1["STOT_RE"].notna().sum()
#5361

df1['STOT_RE'].value_counts()
STOT_RE
2    3044
1    2317


df1["Aspiration_Hazard"].notna().sum()
#697

df1['Aspiration_Hazard'].value_counts()
#1    660
#2     37


df1["Aquatic_Acute"].notna().sum()
#14310

df1['Aquatic_Acute'].value_counts()
Aquatic_Acute
1    13555
3      393
2      362

df1["Aquatic_Chronic"].notna().sum()
#26639

df1['Aquatic_Chronic'].value_counts()
Aquatic_Chronic
1    9605
4    9458
2    4005
3    3571


df1["Flammable_Gases"].notna().sum()
#173


df1["Gases_Under_Pressure"].notna().sum()
#290

df1['Gases_Under_Pressure'].value_counts()
Gases_Under_Pressure
1                             198
3                              25
2                              22
5                              21
4                              13
Low pressure liquefied gas      4
1B                              3
Liquefied                       2
1A                              2

df1["Flammable_Liquids"].notna().sum()
#12979

df1['Flammable_Liquids'].value_counts()
Flammable_Liquids
3    6553
4    3996
2    2332
1      98

df1["Flammable_Solids"].notna().sum()
#895

df1['Flammable_Solids'].value_counts()
Flammable_Solids
1    453
2    442


