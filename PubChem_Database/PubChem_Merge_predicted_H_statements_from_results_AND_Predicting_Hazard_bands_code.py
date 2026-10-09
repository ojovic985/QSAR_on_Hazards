import pandas as pd

file_loaded = pd.read_csv('PubChem_Result_of_var_selection_for_List_of_Labels_for_Unique_rule-equivalent_H-statement_groups.csv')
funct=f"RESULTS_PubChem_Rule-equivalent_H-statement_groups_Model_I_H300"
CID_CVcal = pd.read_csv(f"{funct}/CID_Cal.csv")
CID_val = pd.read_csv(f"{funct}/CID_Val.csv")
#CID_AD_val = pd.read_csv(f"{funct}/CID_Val_2.csv") This AD part won't be further considered as for each different H-statement group different CIDs were selected within AD, which would heavily complicate merging instead of fixed and CID-aligned traoin-test split, otherwise how would the code look like if this might or could be included (not that simple as below)?
CID_CVcal = CID_CVcal.rename(columns={'0': 'CID'})

file_loaded

for jun in range(0,file_loaded.shape[0]):
    Name_def = file_loaded.iloc[jun,0]
    funct=f"RESULTS_PubChem_Rule-equivalent_H-statement_groups_Model_{file_loaded.iloc[jun,2]}_{Name_def}"
    print(jun)
    M_cal = pd.read_csv(f"{funct}/Pred_Cal_Y.csv")
    M_cal = M_cal.rename(columns={'0': Name_def})
    M_val = pd.read_csv(f"{funct}/Pred_Val_Y.csv")
    M_val = M_val.rename(columns={'0': Name_def})
    #M_AD_val = pd.read_csv(f"{funct}/Pred_AD_Adjusted_Val_Y.csv") 
    #M_AD_val = M_AD_val.rename(columns={'0': Name_def})
    M_CV = pd.read_csv(f"{funct}/CV_10fold_Cal_Y.csv").astype(int)
    M_CV = M_CV.rename(columns={'0': Name_def})
    if jun == 0:
        Mat_cal = pd.concat([CID_CVcal,M_cal],axis=1)
        Mat_val = pd.concat([CID_val,M_val],axis=1)
        #Mat_AD_val = pd.concat([CID_AD_val,M_AD_val],axis=1)
        Mat_CV = pd.concat([CID_CVcal,M_CV],axis=1)
    else:
        Mat_cal = pd.concat([Mat_cal,M_cal],axis=1)
        Mat_val = pd.concat([Mat_val,M_val],axis=1)
        #Mat_AD_val = pd.concat([Mat_AD_val,M_AD_val],axis=1)
        Mat_CV = pd.concat([Mat_CV,M_CV],axis=1)

Mat_cal

Mat_val

Mat_CV

Mat_cal.to_csv('Merged_predicted_binaries_results_for_H_statements_groups_for_PubChem_171041_cal_set.csv',index=False)
Mat_val.to_csv('Merged_predicted_binaries_results_for_H_statements_groups_for_PubChem_42760_val_set.csv',index=False)
Mat_CV.to_csv('Merged_predicted_binaries_results_for_H_statements_groups_for_PubChem_171041_CV_set.csv',index=False)



####################### Merged_predicted_binaries_results_for_H_statements_groups_for_ECHA To Predicted Hazard Bands



import pandas as pd


# ============================================================
# INPUT
# ============================================================
#INPUT_FILE = ("Merged_predicted_binaries_results_for_H_statements_groups_for_PubChem_171041_cal_set.csv")
#INPUT_FILE = ("Merged_predicted_binaries_results_for_H_statements_groups_for_PubChem_171041_CV_set.csv")
INPUT_FILE = ("Merged_predicted_binaries_results_for_H_statements_groups_for_PubChem_42760_val_set.csv")

df = pd.read_csv(INPUT_FILE)


# ============================================================
# EXPECTED PREDICTED HAZARD GROUPS
# ============================================================

prediction_columns = [
    "Eviron_Phys-Chem_Hazar",
    "H300",
    "H301",
    "H302",
    "H303",
    "H304_305",
    "H310",
    "H311",
    "H312",
    "H314_is_1BC",
    "H314_not_1BC",
    "H315",
    "H317",
    "H318",
    "H319_320",
    "H330",
    "H331",
    "H332",
    "H333",
    "H334",
    "H335",
    "H336",
    "H340_350",
    "H341_351",
    "H360df_comb_H372",
    "H361df_comb_H362_370_373",
    "H371"]


# ============================================================
# BASIC VALIDATION
# ============================================================

assert "CID" in df.columns, "CID column is missing."

missing_columns = [
    col for col in prediction_columns
    if col not in df.columns]

assert not missing_columns, (
    f"Missing prediction columns: {missing_columns}")

assert df["CID"].notna().all(), "Missing CID values."

assert not df["CID"].duplicated().any(), (
    "CID values are duplicated.")


# All prediction columns should be binary
for col in prediction_columns:
    unique_values = set(df[col].dropna().unique())
    assert unique_values.issubset({0, 1}), (
        f"{col} contains non-binary values: {unique_values}")


# ============================================================
# BAND ORDER
# ============================================================

band_order = {
    "n.a.": 0,
    "A": 1,
    "B": 2,
    "C": 3,
    "D": 4,
    "E": 5}

inv_band = {
    value: key
    for key, value in band_order.items()}


# ============================================================
# HAZARD-BAND LOOKUP
#
# Order:
# eye
# inhalation
# local skin damage
# skin uptake/systemic
# ============================================================

hazard_band_lookup = {
    # --------------------------------------------------------
    # Acute oral toxicity
    # --------------------------------------------------------
    "H300": {
        "eye": "B",
        "inhal": "D",
        "skin_local": "n.a.",
        "skin_sys": "D"
    },
    "H301": {
        "eye": "B",
        "inhal": "C",
        "skin_local": "n.a.",
        "skin_sys": "C"
    },
    "H302": {
        "eye": "B",
        "inhal": "B",
        "skin_local": "n.a.",
        "skin_sys": "B"
    },
    "H303": {
        "eye": "B",
        "inhal": "A",
        "skin_local": "n.a.",
        "skin_sys": "A"
    },
    # --------------------------------------------------------
    # Aspiration
    # --------------------------------------------------------
    "H304_305": {
        "eye": "B",
        "inhal": "A",
        "skin_local": "n.a.",
        "skin_sys": "n.a."
    },
    # --------------------------------------------------------
    # Acute dermal toxicity
    # --------------------------------------------------------
    "H310": {
        "eye": "B",
        "inhal": "n.a.",
        "skin_local": "n.a.",
        "skin_sys": "D"
    },
    "H311": {
        "eye": "B",
        "inhal": "n.a.",
        "skin_local": "n.a.",
        "skin_sys": "C"
    },
    "H312": {
        "eye": "B",
        "inhal": "n.a.",
        "skin_local": "n.a.",
        "skin_sys": "B"
    },
    # H313 was not available for ML in the ECHA dataset,
    # but remains part of the conceptual rule set.
    "H313": {
        "eye": "B",
        "inhal": "n.a.",
        "skin_local": "n.a.",
        "skin_sys": "A"
    },
    # --------------------------------------------------------
    # H314
    # --------------------------------------------------------
    "H314_not_1BC": {
        "eye": "D",
        "inhal": "D",
        "skin_local": "D",
        "skin_sys": "n.a."
    },
    "H314_is_1BC": {
        "eye": "D",
        "inhal": "C",
        "skin_local": "C",
        "skin_sys": "n.a."
    },
    # --------------------------------------------------------
    # Irritation / sensitisation / eye damage
    # --------------------------------------------------------
    "H315": {
        "eye": "C",
        "inhal": "B",
        "skin_local": "B",
        "skin_sys": "n.a."
    },
    "H316": {
        "eye": "C",
        "inhal": "A",
        "skin_local": "A",
        "skin_sys": "n.a."
    },
    "H317": {
        "eye": "B",
        "inhal": "C",
        "skin_local": "D",
        "skin_sys": "D"
    },
    "H318": {
        "eye": "D",
        "inhal": "C",
        "skin_local": "B",
        "skin_sys": "n.a."
    },
    "H319_320": {
        "eye": "C",
        "inhal": "B",
        "skin_local": "A",
        "skin_sys": "n.a."
    },
    # --------------------------------------------------------
    # Acute inhalation toxicity
    # --------------------------------------------------------
    "H330": {
        "eye": "B",
        "inhal": "D",
        "skin_local": "n.a.",
        "skin_sys": "n.a."
    },
    "H331": {
        "eye": "B",
        "inhal": "C",
        "skin_local": "n.a.",
        "skin_sys": "n.a."
    },
    "H332": {
        "eye": "B",
        "inhal": "B",
        "skin_local": "n.a.",
        "skin_sys": "n.a."
    },
    "H333": {
        "eye": "B",
        "inhal": "A",
        "skin_local": "n.a.",
        "skin_sys": "n.a."
    },
    # --------------------------------------------------------
    # Other respiratory / systemic hazards
    # --------------------------------------------------------
    "H334": {
        "eye": "B",
        "inhal": "D",
        "skin_local": "n.a.",
        "skin_sys": "C"
    },
    "H335": {
        "eye": "C",
        "inhal": "B",
        "skin_local": "A",
        "skin_sys": "n.a."
    },

    "H336": {
        "eye": "B",
        "inhal": "B",
        "skin_local": "n.a.",
        "skin_sys": "n.a."
    },
    # --------------------------------------------------------
    # CMR
    # --------------------------------------------------------
    "H340_350": {
        "eye": "E",
        "inhal": "E",
        "skin_local": "E",
        "skin_sys": "E"
    },
    "H341_351": {
        "eye": "B",
        "inhal": "D",
        "skin_local": "D",
        "skin_sys": "D"
    },
    "H350i": {
        "eye": "B",
        "inhal": "E",
        "skin_local": "n.a.",
        "skin_sys": "n.a."
    },
    "H360df_comb_H372": {
        # This is NOT actually homogeneous in the paper:
        # H360D/F = B,D,n.a.,D
        # H372     = B,D,n.a.,D
        # therefore the merged group has identical bands.
        "eye": "B",
        "inhal": "D",
        "skin_local": "n.a.",
        "skin_sys": "D"
    },
    "H361df_comb_H362_370_373": {
        # H361d/f, H362, H370 and H373 all have
        # B,C,n.a.,C in Table 1.
        "eye": "B",
        "inhal": "C",
        "skin_local": "n.a.",
        "skin_sys": "C"
    },
    # --------------------------------------------------------
    # H371
    # --------------------------------------------------------
    "H371": {
        "eye": "B",
        "inhal": "B",
        "skin_local": "n.a.",
        "skin_sys": "B"
    },
    # --------------------------------------------------------
    # Environmental / physico-chemical hazards
    # --------------------------------------------------------
    "Eviron_Phys-Chem_Hazar": {
        "eye": "B",
        "inhal": "n.a.",
        "skin_local": "n.a.",
        "skin_sys": "n.a."
    }
}


# ============================================================
# CONDITIONAL RULES FROM TABLE 1
#
# (a) Oral H300-H303 does NOT determine inhalation band if
#     H330-H333 is present.
#
# (b) Oral H300-H303 does NOT determine skin-systemic band if
#     H310-H313 is present.
# ============================================================

inhalation_override_groups = {
    "H330",
    "H331",
    "H332",
    "H333"}

dermal_override_groups = {
    "H310",
    "H311",
    "H312",
    "H313"}


# ============================================================
# CALCULATE ONE ROUTE
# ============================================================

def compute_route_band(row, route):
    max_band_value = 0
    # --------------------------------------------------------
    # Determine whether route-specific acute toxicity
    # overrides oral H300-H303
    # --------------------------------------------------------
    inhalation_override = any(
        row.get(h, 0) == 1
        for h in inhalation_override_groups)
    dermal_override = any(
        row.get(h, 0) == 1
        for h in dermal_override_groups)
    # --------------------------------------------------------
    # Evaluate every predicted hazard group
    # --------------------------------------------------------
    for hazard_group, bands in hazard_band_lookup.items():
        # Not predicted
        if row.get(hazard_group, 0) != 1:
            continue
        # ----------------------------------------------------
        # Table 1(a):
        # suppress oral H300-H303 inhalation band when
        # H330-H333 is present.
        # ----------------------------------------------------
        if (
            route == "inhal"
            and hazard_group in {"H300", "H301", "H302", "H303"}
            and inhalation_override
        ):
            continue
        # ----------------------------------------------------
        # Table 1(b):
        # suppress oral H300-H303 skin-systemic band when
        # H310-H313 is present.
        # ----------------------------------------------------
        if (
            route == "skin_sys"
            and hazard_group in {"H300", "H301", "H302", "H303"}
            and dermal_override
        ):
            continue
        # ----------------------------------------------------
        # Obtain band
        # ----------------------------------------------------
        band = bands[route]
        if band == "n.a.":
            continue
        max_band_value = max(
            max_band_value,
            band_order[band]
        )
    return inv_band[max_band_value]

# ============================================================
# PRODUCE FOUR HAZARD BANDS
# ============================================================

df["band_eye"] = df.apply(
    lambda row: compute_route_band(row, "eye"),
    axis=1)

df["band_inhal"] = df.apply(
    lambda row: compute_route_band(row, "inhal"),
    axis=1)

df["band_skin_local"] = df.apply(
    lambda row: compute_route_band(row, "skin_local"),
    axis=1)

df["band_skin_sys"] = df.apply(
    lambda row: compute_route_band(row, "skin_sys"),
    axis=1)

# ============================================================
# OPTIONAL: RECORD PREDICTED H-STATEMENTS
# ============================================================

def get_predicted_hazards(row):
    predicted = []
    for col in prediction_columns:
        if row[col] == 1:
            predicted.append(col)
    return "; ".join(predicted)

df["Predicted_H_statements"] = df.apply(
    get_predicted_hazards,
    axis=1)


# ============================================================
# RECORD THE TWO OVERRIDE CONDITIONS
# ============================================================

available_inhalation_overrides = [
    h for h in inhalation_override_groups
    if h in df.columns]

df["Inhalation_route_specific_override"] = (
    df[available_inhalation_overrides]
    .max(axis=1)
    .astype(int))

available_dermal_overrides = [
    h for h in dermal_override_groups
    if h in df.columns]

df["Dermal_route_specific_override"] = (
    df[available_dermal_overrides]
    .max(axis=1)
    .astype(int))

# ============================================================
# OUTPUT
# ============================================================

#OUTPUT_FILE = ("PubChem_171041_cal_predicted_H_statements_and_hazard_bands.csv")
#OUTPUT_FILE = ("PubChem_171041_CV_predicted_H_statements_and_hazard_bands.csv")
OUTPUT_FILE = ("PubChem_42760_val_predicted_H_statements_and_hazard_bands.csv")
df.to_csv(OUTPUT_FILE,index=False)


# ============================================================
# SUMMARY
# ============================================================

print("=" * 80)
print("PREDICTED H-STATEMENTS → HAZARD BANDS")
print("=" * 80)

print(f"Number of CIDs: {len(df):,}")

print("\nHazard-band distributions:")

for col in [
    "band_eye",
    "band_inhal",
    "band_skin_local",
    "band_skin_sys"
]:
    print(f"\n{col}")
    print(df[col].value_counts().sort_index())

print("\nOutput:")
print(OUTPUT_FILE)
