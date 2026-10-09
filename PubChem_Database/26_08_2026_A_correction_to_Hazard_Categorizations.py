

import re
import pandas as pd


df_1 = pd.read_csv("pubchem_hazard_classes.csv") 
df_2 = pd.read_csv("Rest_1_of_hazards_of_Hazard_Classes_and_Categories.csv") 
df_3 = pd.read_csv("Rest_2_of_hazards_of_Hazard_Classes_and_Categories.csv") 
df_4 = pd.read_csv("Hazard_classes_for_GHS_All_cids_not_in_Hazard_Classes_04_06_2026.csv") # Added 
df= pd.concat([df_1,df_2,df_3,df_4],axis=0) 
inp4 = df[["CID", "Hazard_Classes"]].dropna().copy()


################## determined as valid approach


def extract_category(text, class_type):
    """
    Extract the GHS category for one specific hazard class.
    Returns:
        category string, or pd.NA if the class is not present.

    The extraction is performed entry-by-entry, so information
    from one hazard classification cannot leak into another.
    """
    if pd.isna(text):
        return pd.NA
    text = str(text)
    # --------------------------------------------------------
    # Split individual hazard classifications
    # --------------------------------------------------------
    entries = [
        x.strip()
        for x in re.split(r"\s*;\s*|\n+", text)
        if x.strip()
    ]
    # ========================================================
    # ACUTE TOXICITY — ORAL
    # ========================================================
    if class_type == "oral":
        categories = []
        for entry in entries:
            # Explicit PubChem/ECHA-style oral classification
            if re.search(
                r"Acute\s+toxicity\s*\(Oral\)",
                entry,
                re.IGNORECASE
            ):
                matches = re.findall(
                    r"Category\s*([1-5])",
                    entry,
                    re.IGNORECASE
                )
                categories.extend(matches)
        if categories:
            # Most severe category = lowest number
            return min(categories, key=int)
        return pd.NA
    # ========================================================
    # ACUTE TOXICITY — DERMAL
    # ========================================================
    if class_type == "dermal":
        categories = []
        for entry in entries:
            if re.search(
                r"Acute\s+toxicity\s*\(Dermal\)",
                entry,
                re.IGNORECASE
            ):
                matches = re.findall(
                    r"Category\s*([1-5])",
                    entry,
                    re.IGNORECASE
                )
                categories.extend(matches)
        if categories:
            return min(categories, key=int)
        return pd.NA
    # ========================================================
    # ACUTE TOXICITY — INHALATION
    # ========================================================
    if class_type == "inhalation":
        categories = []
        for entry in entries:
            if re.search(
                r"Acute\s+toxicity\s*\(Inhalation",
                entry,
                re.IGNORECASE
            ):
                matches = re.findall(
                    r"Category\s*([1-4])",
                    entry,
                    re.IGNORECASE
                )
                categories.extend(matches)
        if categories:
            return min(categories, key=int)
        return pd.NA
    # ========================================================
    # SKIN CORROSION / IRRITATION
    # ========================================================
    if class_type == "skin":
        categories = []
        for entry in entries:
            # Skin Corr.
            m = re.search(
                r"Skin\s+Corr\.\s*(1A|1B|1C|1|2)",
                entry,
                re.IGNORECASE
            )
            if m:
                categories.append(m.group(1))
                continue
            # Skin Irrit.
            m = re.search(
                r"Skin\s+Irrit\.\s*(1|2)",
                entry,
                re.IGNORECASE
            )
            if m:
                categories.append(m.group(1))
        if categories:
            # ------------------------------------------------
            # Preserve the specific corrosion categories.
            # For the generic "1", retain "1".
            # ------------------------------------------------
            priority = {
                "1A": 1,
                "1B": 2,
                "1C": 3,
                "1": 4,
                "2": 5
            }
            return min(
                categories,
                key=lambda x: priority[x]
            )
        return pd.NA
    raise ValueError(f"Unknown class_type: {class_type}")

inp4["Acute_Toxicity_Oral"] = inp4["Hazard_Classes"].apply(
    lambda x: extract_category(x, "oral"))

inp4["Acute_Toxicity_Dermal"] = inp4["Hazard_Classes"].apply(
    lambda x: extract_category(x, "dermal"))

inp4["Acute_Toxicity_Inhalation"] = inp4["Hazard_Classes"].apply(
    lambda x: extract_category(x, "inhalation"))

inp4["Skin_Corrosion_Irritation"] = inp4["Hazard_Classes"].apply(
    lambda x: extract_category(x, "skin"))

inp4[
    [   "CID",
        "Acute_Toxicity_Oral",
        "Acute_Toxicity_Dermal",
        "Acute_Toxicity_Inhalation",
        "Skin_Corrosion_Irritation"]].head(20)


print("\nORAL")
print(
    inp4["Acute_Toxicity_Oral"]
    .value_counts(dropna=False)
)

print("\nDERMAL")
print(
    inp4["Acute_Toxicity_Dermal"]
    .value_counts(dropna=False)
)

print("\nINHALATION")
print(
    inp4["Acute_Toxicity_Inhalation"]
    .value_counts(dropna=False)
)

print("\nSKIN")
print(
    inp4["Skin_Corrosion_Irritation"]
    .value_counts(dropna=False)
)


inp4.to_csv("26_08_2026_A_correction_to_Hazard_Categorizations_output_2.csv") # valid file - kept


ORAL
>>> print(
...     inp4["Acute_Toxicity_Oral"]
...     .value_counts(dropna=False)
... )
Acute_Toxicity_Oral
<NA>    249856
4          849
3          423
2          156
5          145
1           32
Name: count, dtype: int64
>>> 
>>> print("\nDERMAL")

DERMAL
>>> print(
...     inp4["Acute_Toxicity_Dermal"]
...     .value_counts(dropna=False)
... )
Acute_Toxicity_Dermal
<NA>    250655
3          305
4          233
1          110
2           87
5           71
Name: count, dtype: int64
>>> 
>>> print("\nINHALATION")

INHALATION
>>> print(
...     inp4["Acute_Toxicity_Inhalation"]
...     .value_counts(dropna=False)
... )
Acute_Toxicity_Inhalation
<NA>    250532
2          293
4          229
1          211
3          196
Name: count, dtype: int64
>>> 
>>> print("\nSKIN")

SKIN
>>> print(
...     inp4["Skin_Corrosion_Irritation"]
...     .value_counts(dropna=False)
... )
Skin_Corrosion_Irritation
2       176404
<NA>     56807
1B       16123
1C        1331
1A         585
1          211
Name: count, dtype: int64
>>> 

>>> inp4["Skin_Corrosion_Irritation"].notna().sum()
194654
>>> inp4["Acute_Toxicity_Inhalation"].notna().sum()
929
>>> inp4["Acute_Toxicity_Dermal"].notna().sum()
806
>>> inp4["Acute_Toxicity_Oral"].notna().sum()
1605




def collect_matching_entries(df, pattern):
    counter = {}
    for text in df["Hazard_Classes"].dropna():
        for entry in re.split(r"\s*;\s*|\n+", str(text)):
            entry = entry.strip()
            if re.search(pattern, entry, re.IGNORECASE):
                counter[entry] = counter.get(entry, 0) + 1
    return counter



oral_entries = collect_matching_entries(
    inp4,
    r"Acute\s+toxicity\s*\(Oral\)"
)

dermal_entries = collect_matching_entries(
    inp4,
    r"Acute\s+toxicity\s*\(Dermal\)"
)

inhal_entries = collect_matching_entries(
    inp4,
    r"Acute\s+toxicity\s*\(Inhalation"
)

skin_entries = collect_matching_entries(
    inp4,
    r"Skin\s+(?:Corr\.|Irrit\.)"
)



filtered_df = inp4[inp4["Skin_Corrosion_Irritation"].isin(["1B", "1C"])]

filtered_df.to_csv("17454_Skin_Corrosion_Irritation_categories_1B_and_1C_from_PubChem_in_April_2026.csv",index=False)


















