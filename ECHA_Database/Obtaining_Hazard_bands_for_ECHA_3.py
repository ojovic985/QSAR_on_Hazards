import pandas as pd
import re

# ============================================================
# INPUT
# ============================================================

df = pd.read_csv(
    "Curated_step_3_validsmiles_sanitize_can_smi_Harmonised_List.csv"
)

HAZARD_COL = "Hazard.class..category.and.statement.code.s."

# ============================================================
# BAND ORDER
# ============================================================

band_order = {
    "n.a.": 0,
    "A": 1,
    "B": 2,
    "C": 3,
    "D": 4,
    "E": 5
}

inv_band = {v: k for k, v in band_order.items()}


# ============================================================
# PARSE HAZARD CLASSIFICATION TEXT
# ============================================================

def parse_hazard_entries(text):
    """
    Convert ECHA CLP classification text into a list of
    (hazard_class, category, H_code) tuples.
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
    # Each classification is separated by newline in the ECHA file
    for item in re.split(r"\n+", text):
        item = item.strip()
        if not item:
            continue
        # H-code including optional suffix such as i, F, D, fd, etc.
        m = re.search(
            r"\b(H\d{3}[A-Za-z]*)\b",
            item
        )
        if not m:
            continue
        hcode = m.group(1)
        # Everything before comma/H-code
        before_h = item[:m.start()].strip().rstrip(",")
        # Try to extract the category immediately before H-code
        cat_match = re.search(
            r"\b(\d+[A-Za-z]?)\b",
            before_h
        )
        category = cat_match.group(1) if cat_match else None
        # Hazard class = text before category
        if category:
            hazard_class = before_h[:cat_match.start()].strip().rstrip(",")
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
    

df["hazard_info"] = df[HAZARD_COL].apply(get_hazard_info)


def get_h314_category(hazard_info):
    """
    Return the CLP skin-corrosion category associated with H314.
    The category is already parsed from the ECHA classification
    text and stored in hazard_info.
    """
    return hazard_info.get("H314", {}).get("category")


def band_from_H314(route, category):
    """
    Assign hazard bands for H314 according to the CLP
    skin-corrosion subcategory.
    Arnone et al.:
        H314 / Cat. 1A  -> D, D, D, n.a.
        H314 Cat. 1B/1C -> D, C, C, n.a.
    Routes:
        eye
        inhal
        skin_local
        skin_sys
    """
    if category is None:
        return None
    if route == "eye":
        return "D"
    if route == "inhal":
        return "C" if category in {"1B", "1C"} else "D"
    if route == "skin_local":
        return "C" if category in {"1B", "1C"} else "D"
    if route == "skin_sys":
        return "n.a."
    return None


def band_from_H300(hlist, route, category):
    if route == "eye":
        return "B"
    if route == "inhal":
        # Route-specific inhalation information overrides
        # oral information
        if has_inhal_tox(hlist):
            return None
        # Cat 1 could potentially be E, but SDS is required.
        if category == "1":
            return "D"
        return "D"
    if route == "skin_sys":
        # Route-specific dermal information overrides
        # oral information
        if has_dermal_tox(hlist):
            return None
        if category == "1":
            return "D"
        return "D"
    return None


def band_from_H310(route, category):
    if route == "eye":
        return "B"
    if route == "skin_sys":
        if category == "1":
            return "D"
        return "D"
    return None


def band_from_H330(route, category):
    if route == "eye":
        return "B"
    if route == "inhal":
        if category == "1":
            return "D"
        return "D"
    return None


def has_inhal_tox(hlist):
    """
    True if any route-specific inhalation acute-toxicity
    H-statement H330-H333 is present.
    """
    return any(h in {"H330", "H331", "H332", "H333"} for h in hlist)


def has_dermal_tox(hlist):
    """
    True if any route-specific dermal acute-toxicity
    H-statement H310-H313 is present.
    """
    return any(h in {"H310", "H311", "H312", "H313"} for h in hlist)


def band_from_oral_hazard(hlist, route, band):
    if route == "eye":
        return "B"
    if route == "inhal":
        if has_inhal_tox(hlist):
            return None
        return band
    if route == "skin_sys":
        if has_dermal_tox(hlist):
            return None
        return band
    return None

hazard_band_lookup = {}

hazard_band_lookup["H304"] = {"eye": "B", "inhal": "A", "skin_local": "n.a.", "skin_sys": "n.a."}
hazard_band_lookup["H305"] = {"eye": "B", "inhal": "A", "skin_local": "n.a.", "skin_sys": "n.a."}
hazard_band_lookup["H311"] = {"eye": "B", "inhal": "n.a.", "skin_local": "n.a.", "skin_sys": "C"}
hazard_band_lookup["H312"] = {"eye": "B", "inhal": "n.a.", "skin_local": "n.a.", "skin_sys": "B"}
hazard_band_lookup["H313"] = {"eye": "B", "inhal": "n.a.", "skin_local": "n.a.", "skin_sys": "A"}

hazard_band_lookup["H315"] = {"eye": "C", "inhal": "B", "skin_local": "B", "skin_sys": "n.a."}
hazard_band_lookup["H316"] = {"eye": "C", "inhal": "A", "skin_local": "A", "skin_sys": "n.a."}
hazard_band_lookup["H317"] = {"eye": "B", "inhal": "C", "skin_local": "D", "skin_sys": "D"}
hazard_band_lookup["H318"] = {"eye": "D", "inhal": "C", "skin_local": "B", "skin_sys": "n.a."}
hazard_band_lookup["H319"] = {"eye": "C", "inhal": "B", "skin_local": "A", "skin_sys": "n.a."}
hazard_band_lookup["H320"] = {"eye": "C", "inhal": "B", "skin_local": "A", "skin_sys": "n.a."}
hazard_band_lookup["H331"] = {"eye": "B", "inhal": "C", "skin_local": "n.a.", "skin_sys": "n.a."}
hazard_band_lookup["H332"] = {"eye": "B", "inhal": "B", "skin_local": "n.a.", "skin_sys": "n.a."}
hazard_band_lookup["H333"] = {"eye": "B", "inhal": "A", "skin_local": "n.a.", "skin_sys": "n.a."}
hazard_band_lookup["H334"] = {"eye": "B", "inhal": "D", "skin_local": "n.a.", "skin_sys": "C"}
hazard_band_lookup["H335"] = {"eye": "C", "inhal": "B", "skin_local": "A", "skin_sys": "n.a."}
hazard_band_lookup["H336"] = {"eye": "B", "inhal": "B", "skin_local": "n.a.", "skin_sys": "n.a."}
hazard_band_lookup["H340"] = {"eye": "E", "inhal": "E", "skin_local": "E", "skin_sys": "E"}
hazard_band_lookup["H341"] = {"eye": "B", "inhal": "D", "skin_local": "D", "skin_sys": "D"}
hazard_band_lookup["H350"] = {"eye": "E", "inhal": "E", "skin_local": "E", "skin_sys": "E"}
hazard_band_lookup["H350i"] = {"eye": "B", "inhal": "E", "skin_local": "n.a.", "skin_sys": "n.a."}
hazard_band_lookup["H351"] = {"eye": "B", "inhal": "D", "skin_local": "D", "skin_sys": "D"}
hazard_band_lookup["H360D"] = {"eye": "B", "inhal": "D", "skin_local": "n.a.", "skin_sys": "D"}
hazard_band_lookup["H360F"] = {"eye": "B", "inhal": "D", "skin_local": "n.a.", "skin_sys": "D"}
hazard_band_lookup["H360FD"] = {"eye": "B", "inhal": "D", "skin_local": "n.a.", "skin_sys": "D"}
hazard_band_lookup["H360Fd"] = {"eye": "B", "inhal": "D", "skin_local": "n.a.", "skin_sys": "D"}
hazard_band_lookup["H360Df"] = {"eye": "B", "inhal": "D", "skin_local": "n.a.", "skin_sys": "D"}
hazard_band_lookup["H361d"] = {"eye": "B", "inhal": "C", "skin_local": "n.a.", "skin_sys": "C"}
hazard_band_lookup["H361f"] = {"eye": "B", "inhal": "C", "skin_local": "n.a.", "skin_sys": "C"}
hazard_band_lookup["H361fd"] = {"eye": "B", "inhal": "C", "skin_local": "n.a.", "skin_sys": "C"}
hazard_band_lookup["H362"] = {"eye": "B", "inhal": "C", "skin_local": "n.a.", "skin_sys": "C"}
hazard_band_lookup["H370"] = {"eye": "B", "inhal": "C", "skin_local": "n.a.", "skin_sys": "C"}
hazard_band_lookup["H371"] = {"eye": "B", "inhal": "B", "skin_local": "n.a.", "skin_sys": "B"}
hazard_band_lookup["H372"] = {"eye": "B", "inhal": "D", "skin_local": "n.a.", "skin_sys": "D"}
hazard_band_lookup["H373"] = {"eye": "B", "inhal": "C", "skin_local": "n.a.", "skin_sys": "C"}


def assign_range(lookup, start, end, eye, inhal, skin_local, skin_sys):
    for n in range(start, end + 1):
        lookup[f"H{n}"] = {
            "eye": eye,
            "inhal": inhal,
            "skin_local": skin_local,
            "skin_sys": skin_sys
        }


assign_range(
    hazard_band_lookup,
    200, 299,
    "B", "n.a.", "n.a.", "n.a."
)

assign_range(
    hazard_band_lookup,
    400, 499,
    "B", "n.a.", "n.a.", "n.a."
)


df["hlist"] = df[HAZARD_COL].apply(
    lambda x: [
        item[2]
        for item in parse_hazard_entries(x)
    ]
)

df["hazard_info"] = df[HAZARD_COL].apply(
    get_hazard_info
)


def compute_route_band(hlist, hazard_info, route):
    max_band_val = 0
    for h in hlist:
        # -----------------------------------------
        # H300
        # -----------------------------------------
        if h == "H300":
            category = hazard_info.get(h, {}).get("category")
            band = band_from_H300(
                hlist,
                route,
                category
            )
        # -----------------------------------------
        # H301
        # -----------------------------------------
        elif h == "H301":
            band = band_from_oral_hazard(
                hlist,
                route,
                "C"
            )
        # -----------------------------------------
        # H302
        # -----------------------------------------
        elif h == "H302":
            band = band_from_oral_hazard(
                hlist,
                route,
                "B"
            )
        # -----------------------------------------
        # H303
        # -----------------------------------------
        elif h == "H303":
            band = band_from_oral_hazard(
                hlist,
                route,
                "A"
            )
        # -----------------------------------------
        # H310
        # -----------------------------------------
        elif h == "H310":
            category = hazard_info.get(h, {}).get("category")
            band = band_from_H310(
                route,
                category
            )
        # -----------------------------------------
        # H314
        # -----------------------------------------
        elif h == "H314":
            category = hazard_info.get(h, {}).get("category")
            band = band_from_H314(
                route,
                category
            )
        # -----------------------------------------
        # H330
        # -----------------------------------------
        elif h == "H330":
            category = hazard_info.get(h, {}).get("category")
            band = band_from_H330(
                route,
                category
            )
        # -----------------------------------------
        # Static lookup
        # -----------------------------------------
        elif h in hazard_band_lookup:
            band = hazard_band_lookup[h][route]
        else:
            continue
        if band is None:
            continue
        max_band_val = max(
            max_band_val,
            band_order[band]
        )
    return inv_band[max_band_val]



def is_cat1_acute(hazard_info, hcode):
    return (
        hcode in hazard_info
        and hazard_info[hcode]["category"] == "1"
    )
    


df["H300_cat1"] = df["hazard_info"].apply(
    lambda x: is_cat1_acute(x, "H300")
)

df["H310_cat1"] = df["hazard_info"].apply(
    lambda x: is_cat1_acute(x, "H310")
)

df["H330_cat1"] = df["hazard_info"].apply(
    lambda x: is_cat1_acute(x, "H330")
)


df["E_SDS_required"] = (
    df["H300_cat1"]
    | df["H310_cat1"]
    | df["H330_cat1"]
)


#### Producing hazard bands

df["band_eye"] = df.apply(
    lambda row: compute_route_band(
        row["hlist"],
        row["hazard_info"],
        "eye"
    ),
    axis=1
)

df["band_inhal"] = df.apply(
    lambda row: compute_route_band(
        row["hlist"],
        row["hazard_info"],
        "inhal"
    ),
    axis=1
)

df["band_skin_local"] = df.apply(
    lambda row: compute_route_band(
        row["hlist"],
        row["hazard_info"],
        "skin_local"
    ),
    axis=1
)

df["band_skin_sys"] = df.apply(
    lambda row: compute_route_band(
        row["hlist"],
        row["hazard_info"],
        "skin_sys"
    ),
    axis=1
)



## Export produce bands

df.to_csv(
    "Curated_step_3_Hazard_Bands_3.csv",
    index=False
)



#### Validation

df_h314 = df[
    df[HAZARD_COL].str.contains(
        r"Skin Corr\. 1[BC], H314",
        regex=True,
        na=False
    )
]

df_h314[
    [
        "CID",
        HAZARD_COL,
        "band_eye",
        "band_inhal",
        "band_skin_local",
        "band_skin_sys"
    ]
]

df_h314_1a = df[
    df[HAZARD_COL].str.contains(
        r"Skin Corr\. 1A, H314",
        regex=True,
        na=False
    )
]

