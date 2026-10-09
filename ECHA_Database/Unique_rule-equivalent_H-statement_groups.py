
unique rule-equivalent H-statement groups: pattern = r'H350|H360|H361'
Number. Label, Included H-codes -> Hazard bands
1. "Eviron_Phys-Chem_Hazar", Has H200-H299 OR H400-H499. (Physio-chemical hazards or Environmental hazards) -> B / n.a. / n.a. / n.a. # requires assigning a range!
2. "H300", H300 -> B / D(a) / n.a. / D(b) # Comment: Includes CONDITIONAL statements (a) and (b) (see below) - so it has to be unique.
3. "H301", H301 -> B / C(a) / n.a. / C(b)
4. "H302", H302 -> B / B(a) / n.a. / B(b)
5. "H303", H303 -> B / A(a) / n.a. / A(b)
6. "H304_305", H304 or H305 -> B / A / n.a. /n.a.
7. "H310", H310 -> B / n.a. / n.a. / D
8. "H311", H311 -> B / n.a. / n.a. / C
9. "H312", H312 -> B / n.a. / n.a. / B
10. "H313", H313 -> B / n.a. / n.a. / A
11. "H314_not_1BC", H314 other than cat. 1B/1C -> D / D / D / n.a.
12. "H314_1BC", H314 cat. 1B/1C -> D / C / C / n.a.
13. "H315", H315 -> C / B / B / n.a.
14. "H316", H316 -> C / A / A / n.a.
15. "H317", H317 -> B / C / D / D
16. "H318", H318 -> D / C / B / n.a.
17. "H319_320" H319 or H320 -> C / B / A / n.a.
18. "H330", H330 -> B / D / n.a. / n.a.
19. "H331", H331 -> B / C / n.a. / n.a.
20. "H332", H332 -> B / B / n.a. / n.a. That would share the same unique bands with H336, but due to condition (a) below, it has to be unique.
21. "H333", H333 -> B / A / n.a. /n.a. # That would share the same unique bands with H304/H305, but due to condition (a) below, it has to be unique.
22. "H334", H334 -> B / D / n.a. / C
23. "H335", H335 -> C / B / A / n.a.
24. "H336", H336 -> B / B / n.a. / n.a.
25. "H340_350", H340 or H350 -> E / E / E / E
26. "H341_351", H341 or H351 -> B / D / D / D
27. "H350i", H350i -> B / E / n.a. / n.a.
28. "H360df_comb_H372", H360D or H360F or H360Fd or H360FD or H360Df or H372 -> B / D / n.a. / D
29. "H361df_comb_H362_370_373", H361d or H361f or H361fd or H362 or H370 or H373 -> B / C / n.a. / C
30. "H371", H371 -> B / B / n.a. / B

Condition (a): Only applies if no H statements exist for the inhalation exposure (H330–H333).
Condition (b): Only applies if no H statements exist for the dermal exposure (H310–H313).

-> If compound does not belong to any of the stated groups then it belongs to -> n.a. / n.a. / n.a. / n.a.





# ============================================================
# 1. LOAD AND PREPARE ECHA DATA
# ============================================================

import pandas as pd
import ast
import re

df = pd.read_csv(
    "With_Also_GHS_Classes_Sol_Phase_4_ready_for_II_regression_After_Curation_step_4_on_27_08_2026_3.csv"
)
df = df.drop_duplicates(subset=["CID"], keep="first").copy()

HAZARD_COL = "Hazard.class..category.and.statement.code.s."

# ============================================================
# 2. CONVERT H-CODE LIST TO STRING
# ============================================================
def transform_to_legacy_string(item):
    if isinstance(item, str):
        try:
            item = ast.literal_eval(item)
        except (ValueError, SyntaxError):
            return item
    if isinstance(item, list):
        return "; ".join(item)
    return str(item)

df["H_codes"] = df["hlist"].apply(transform_to_legacy_string)

# Remove records for which the original hazard retrieval failed
df = df[
    ~df["H_codes"].astype(str).str.contains(
        "HTTP 404",
        na=False
    )
].copy()

# ============================================================
# 3. EXTRACT H-CODES
# ============================================================
def split_hcodes(s):
    """
    Extract H-codes including optional suffixes.
    Examples:
        H300
        H350
        H350i
        H360D
        H360F
        H360FD
        H360Fd
        H360Df
        H361d
        H361f
        H361fd
    """
    return re.findall(
        r"\bH\d{3}[A-Za-z]{0,3}\b",
        str(s)
    )

df["parsed_hcodes"] = df["H_codes"].apply(split_hcodes)

# ============================================================
# 4. H-CODE TESTING FUNCTIONS
# ============================================================
def has_exact_hcode(hlist, code):
    return int(any(h in codes for h in hlist))

def has_any_hcode(hlist, codes):
    return int(any(code in hlist for code in codes))

def has_hazard_range(hlist, start_num, end_num):
    """
    Detect H200-H299 or H400-H499.

    Only pure three-digit H-codes are considered here.
    Thus H250 is included, while a hypothetical suffixed
    code such as H250x would not be included in the range.
    """
    for h in hlist:
        m = re.fullmatch(r"H(\d{3})", h)
        if m:
            number = int(m.group(1))
            if start_num <= number <= end_num:
                return 1
    return 0

# ============================================================
# 5. UNIQUE HAZARD-BAND-EQUIVALENT GROUPS
# ============================================================
band_equiv_codes = {
    "H300": {"H300"},
    "H301": {"H301"},
    "H302": {"H302"},
    "H303": {"H303"},
    "H304_305": {"H304", "H305"},
    "H310": {"H310"},
    "H311": {"H311"},
    "H312": {"H312"},
    "H313": {"H313"},
    "H315": {"H315"},
    "H316": {"H316"},
    "H317": {"H317"},
    "H318": {"H318"},
    "H319_320": {"H319", "H320"},
    "H330": {"H330"},
    "H331": {"H331"},
    "H332": {"H332"},
    "H333": {"H333"},
    "H334": {"H334"},
    "H335": {"H335"},
    "H336": {"H336"},
    "H340_350": {"H340", "H350"},
    "H341_351": {"H341", "H351"},
    "H350i": {"H350i"},
    "H360df_comb_H372": {
        "H360D", "H360F", "H360FD", "H360Fd", "H360Df", "H372"
    },
    "H361df_comb_H362_370_373": {
        "H361d", "H361f", "H361fd", "H362", "H370", "H373"
    },
    "H371": {"H371"}
}

# ============================================================
# 6. CREATE BINARY VARIABLES FOR UNIQUE HAZARD GROUPS
# ============================================================
for hazard, codes in band_equiv_codes.items():
    df[hazard] = df["parsed_hcodes"].apply(
        lambda x: has_any_hcode(x, codes)
    )

# ============================================================
# 7. PHYSICO-CHEMICAL / ENVIRONMENTAL HAZARDS
# ============================================================
df["Eviron_Phys-Chem_Hazar"] = df["parsed_hcodes"].apply(
    lambda hlist: int(
        has_hazard_range(hlist, 200, 299)
        or
        has_hazard_range(hlist, 400, 499)
    )
)

# ============================================================
# 8. PARSE ECHA HAZARD CLASS / CATEGORY INFORMATION
# ============================================================
def parse_hazard_entries(text):
    """
    Convert ECHA CLP classification text into a list of:
        (hazard_class, category, H_code)
    Example:
        'Acute Tox. 3*, H331'
        ->
        ('Acute Tox.', '3', 'H331')

        'Skin Corr. 1B, H314'
        ->
        ('Skin Corr.', '1B', 'H314')
    """
    if pd.isna(text):
        return []
    text = str(text)
    entries = []
    for item in re.split(r"\n+", text):
        item = item.strip()
        if not item:
            continue
        m = re.search(
            r"\b(H\d{3}[A-Za-z]*)\b",
            item
        )
        if not m:
            continue
        hcode = m.group(1)
        before_h = (
            item[:m.start()]
            .strip()
            .rstrip(",")
        )
        cat_match = re.search(
            r"\b(\d+[A-Za-z]?)\b",
            before_h
        )
        category = (
            cat_match.group(1)
            if cat_match
            else None
        )
        if category:
            hazard_class = (
                before_h[:cat_match.start()]
                .strip()
                .rstrip(",")
            )
        else:
            hazard_class = before_h
        entries.append(
            (hazard_class, category, hcode)
        )
    return entries

def get_hazard_info(text):
    entries = parse_hazard_entries(text)
    info = {}
    for hazard_class, category, hcode in entries:
        info[hcode] = {
            "hazard_class": hazard_class,
            "category": category
        }
    return info

df["hazard_info"] = df[HAZARD_COL].apply(
    get_hazard_info
)

# ============================================================
# 9. H314 CATEGORY
# ============================================================
def get_h314_category(hazard_info):
    return hazard_info.get(
        "H314",
        {}
    ).get(
        "category"
    )

df["H314_category"] = df["hazard_info"].apply(
    get_h314_category
)

# ============================================================
# 10. H314 SUBGROUPS
# ============================================================
df["H314_is_1BC"] = (
    df["H314_category"].isin(
        ["1B", "1C"]
    )
).astype(int)

df["H314_not_1BC"] = (
    df["H314_category"].notna()
    &
    ~df["H314_category"].isin(
        ["1B", "1C"]
    )
).astype(int)

# ============================================================
# 11. REMOVE GENERIC H314 VARIABLE
# ============================================================
# H314 is no longer needed because it has been replaced by:
#     H314_is_1BC
#     H314_not_1BC

# No H314 column should be created in the first place.
# Therefore nothing needs to be dropped here.

# ============================================================
# 12. BASIC CONSISTENCY CHECKS
# ============================================================
assert "H314" not in df.columns
assert "H314_is_1BC" in df.columns
assert "H314_not_1BC" in df.columns
assert "Eviron_Phys-Chem_Hazar" in df.columns

# A compound cannot simultaneously be H314 1B/1C
# and H314 not 1B/1C.
assert not (
    (df["H314_is_1BC"] == 1)
    &
    (df["H314_not_1BC"] == 1)
).any()

print("\n" + "=" * 70)
print("UNIQUE HAZARD-BAND-EQUIVALENT H-STATEMENT GROUPS")
print("=" * 70)

group_columns = (
    ["Eviron_Phys-Chem_Hazar"]
    +
    list(band_equiv_map.keys())
    +
    ["H314_is_1BC", "H314_not_1BC"]
)

for col in group_columns:
    print(
        f"{col:40s}: "
        f"{int(df[col].sum()):8d}"
    )

print("\nH314 category distribution:")
print(
    df["H314_category"]
    .value_counts(dropna=False)
)

df2 = df.drop(columns={'H314_category','parsed_hcodes'})

# ============================================================
# 13. OPTIONAL SAVE
# ============================================================
df2.to_csv("ECHA_unique_rule-equivalent_H-statement_groups.csv",index=False)


