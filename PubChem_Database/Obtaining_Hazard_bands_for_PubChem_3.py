
import pandas as pd
import re
X = pd.read_csv("GHS_Classes_Binaries_CORR_27082026.csv")
band_order = {"n.a.": 0, "A": 1, "B": 2, "C": 3, "D": 4, "E": 5}
inv_band = {v: k for k, v in band_order.items()}

def expand_h_range(start, end):
    return [f"H{num}" for num in range(start, end + 1)]


def assign_range(lookup, hcodes, eye, inhal, skin_local, skin_sys):
    for h in hcodes:
        lookup[h] = {
            "eye": eye,
            "inhal": inhal,
            "skin_local": skin_local,
            "skin_sys": skin_sys}


hazard_band_lookup = {}

assign_range(
    hazard_band_lookup,
    expand_h_range(200, 299),
    eye="B", inhal="n.a.", skin_local="n.a.", skin_sys="n.a."
)

assign_range(
    hazard_band_lookup,
    expand_h_range(400, 499),
    eye="B", inhal="n.a.", skin_local="n.a.", skin_sys="n.a."
)



X1 = pd.read_csv("17454_Skin_Corrosion_Irritation_categories_1B_and_1C_from_PubChem_in_April_2026.csv") # Change 26 08 2026

h314_1B_1C_cids = set(X1["CID"].astype(int))

########### Change 26 08 2026: because no SDS is available for PubChem - all cids from H300, H310 and H330 are neglected in this analysis! ############

#X2 = pd.read_csv("H300_Category_1_CID_compounds.csv") 
#h300_1_cids = set(X2["CID"].astype(int))

#X3 = pd.read_csv("H310_Category_1_CID_compounds.csv")

#h310_1_cids = set(X3["CID"].astype(int))

#X4 = pd.read_csv("H330_Category_1_CID_compounds.csv")

#h330_1_cids = set(X4["CID"].astype(int))
##########################################################



def has_inhal_tox(hlist):
    return any(h in ["H330", "H331", "H332", "H333"] for h in hlist)

def has_dermal_tox(hlist):
    return any(h in ["H310", "H311", "H312", "H313"] for h in hlist)


def band_from_H301(hlist, route):
    if route == "eye":
        return "B"
    if route == "inhal":
        # Use H301 only if no inhal tox codes exist
        if not has_inhal_tox(hlist):
            return "C"
        else:
            return None  # ignore H300 for this route
    if route == "skin_sys":
        # Use H300 only if no dermal tox codes exist
        if not has_dermal_tox(hlist):
            return "C"
        else:
            return None
    return None


def band_from_H302(hlist, route):
    if route == "eye":
        return "B"
    if route == "inhal":
        # Use H301 only if no inhal tox codes exist
        if not has_inhal_tox(hlist):
            return "B"
        else:
            return None  # ignore H300 for this route
    if route == "skin_sys":
        # Use H300 only if no dermal tox codes exist
        if not has_dermal_tox(hlist):
            return "B"
        else:
            return None
    return None


def band_from_H303(hlist, route):
    if route == "eye":
        return "B"
    if route == "inhal":
        # Use H301 only if no inhal tox codes exist
        if not has_inhal_tox(hlist):
            return "A"
        else:
            return None  # ignore H300 for this route
    if route == "skin_sys":
        # Use H300 only if no dermal tox codes exist
        if not has_dermal_tox(hlist):
            return "A"
        else:
            return None
    return None



hazard_band_lookup["H304"] = {"eye": "B", "inhal": "A", "skin_local": "n.a.", "skin_sys": "n.a."}
hazard_band_lookup["H305"] = {"eye": "B", "inhal": "A", "skin_local": "n.a.", "skin_sys": "n.a."}
hazard_band_lookup["H311"] = {"eye": "B", "inhal": "n.a.", "skin_local": "n.a.", "skin_sys": "C"}
hazard_band_lookup["H312"] = {"eye": "B", "inhal": "n.a.", "skin_local": "n.a.", "skin_sys": "B"}
hazard_band_lookup["H313"] = {"eye": "B", "inhal": "n.a.", "skin_local": "n.a.", "skin_sys": "A"}

def band_from_H300(hcodes, route):
    if route == "eye":
        return "B"
    if route == "inhal":
        if has_inhal_tox(hcodes):
            return None
        return "D"
    if route == "skin_sys":
        if has_dermal_tox(hcodes):
            return None
        return "D"
    return None



def band_from_H310(route):
    if route == "eye":
        return "B"
    if route == "skin_sys":
        return "D"
    return None



def band_from_H314(route, cid):
    if route == "eye":
        return "D"
    if route in ["inhal", "skin_local"]:
        return "C" if cid in h314_1B_1C_cids else "D"
    return None


def band_from_H330(route):
    if route == "eye":
        return "B"
    if route == "inhal":
        return "D"
    return None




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
hazard_band_lookup["H360FD"] = {"eye": "B", "inhal": "D", "skin_local": "n.a.", "skin_sys": "D"} ## newly added - Third (3) change
hazard_band_lookup["H360Fd"] = {"eye": "B", "inhal": "D", "skin_local": "n.a.", "skin_sys": "D"} ## newly added - Third (3) change
hazard_band_lookup["H360Df"] = {"eye": "B", "inhal": "D", "skin_local": "n.a.", "skin_sys": "D"} ## newly added - Third (3) change
hazard_band_lookup["H361d"] = {"eye": "B", "inhal": "C", "skin_local": "n.a.", "skin_sys": "C"}
hazard_band_lookup["H361f"] = {"eye": "B", "inhal": "C", "skin_local": "n.a.", "skin_sys": "C"}
hazard_band_lookup["H361fd"] = {"eye": "B", "inhal": "C", "skin_local": "n.a.", "skin_sys": "C"} ## newly added - Third (3) change
hazard_band_lookup["H362"] = {"eye": "B", "inhal": "C", "skin_local": "n.a.", "skin_sys": "C"}
hazard_band_lookup["H370"] = {"eye": "B", "inhal": "C", "skin_local": "n.a.", "skin_sys": "C"}
hazard_band_lookup["H371"] = {"eye": "B", "inhal": "B", "skin_local": "n.a.", "skin_sys": "B"}
hazard_band_lookup["H372"] = {"eye": "B", "inhal": "D", "skin_local": "n.a.", "skin_sys": "D"}
hazard_band_lookup["H373"] = {"eye": "B", "inhal": "C", "skin_local": "n.a.", "skin_sys": "C"}


def split_hcodes(s):
    return re.findall(r'H\d{3}[A-Za-z]*', str(s))


def compute_route_band(hcodes, route, cid):
    max_band_val = 0
    for h in hcodes:
        # --------------------------------
        # H301–H303: conditional rules
        # --------------------------------
        if h == "H301":
            band = band_from_H301(hcodes, route)
        elif h == "H302":
            band = band_from_H302(hcodes, route)
        elif h == "H303":
            band = band_from_H303(hcodes, route)
        elif h == "H300":
            band = band_from_H300(hcodes, route)
        elif h == "H310":
            band = band_from_H310(route)
        elif h == "H314":
            band = band_from_H314(route, cid)
        elif h == "H330":
            band = band_from_H330(route)
        # --------------------------------
        # Static lookup rules
        # --------------------------------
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



X["hlist"] = X["H_codes"].apply(split_hcodes) # I suppose this would be the first step to link X with df

df=X

df["band_eye"] = df.apply(
    lambda row: compute_route_band(
        row["hlist"],
        "eye",
        int(row["CID"])
    ),
    axis=1)

df["band_inhal"] = df.apply(
    lambda row: compute_route_band(
        row["hlist"],
        "inhal",
        int(row["CID"])
    ),
    axis=1)

df["band_skin_local"] = df.apply(
    lambda row: compute_route_band(
        row["hlist"],
        "skin_local",
        int(row["CID"])
    ),
    axis=1)

df["band_skin_sys"] = df.apply(
    lambda row: compute_route_band(
        row["hlist"],
        "skin_sys",
        int(row["CID"])
    ),
    axis=1)

df2 = df[['CID','band_eye','band_inhal','band_skin_local','band_skin_sys']]


#df2.to_csv('26082026_Extracted_Hazard_bands.csv',index=False)

df2.to_csv('27082026_Extracted_Hazard_bands.csv',index=False)


