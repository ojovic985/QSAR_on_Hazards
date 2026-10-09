import pandas as pd
pattern = r'H350|H360|H361'
df = pd.read_csv("GHS_Classes_Binaries.csv")
filtered_df = df[df['H_codes'].str.contains(pattern, case=False, na=False)]
cids = filtered_df["CID"].tolist()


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


def get_ghs_section(cid, session):
    url = (
        f"https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/{cid}/JSON"
        "?heading=GHS%20Classification"
    )
    r = session.get(url, timeout=20)
    if r.status_code != 200:
        return None
    return r.json()


import re


def extract_ghs(data):
    h_codes = set()
    pictograms = set()
    signal_words = set()
    def walk(obj):
        if isinstance(obj, dict):
            name = obj.get("Name", "")
            if name == "GHS Hazard Statements":
                for item in obj.get("Value", {}).get("StringWithMarkup", []):
                    text = item.get("String", "")
                    found = re.findall(
                        r'\bH\d{3}[A-Za-z]{0,3}\b',
                        text
                    )
                    h_codes.update(found)
            if name == "Signal":
                for item in obj.get("Value", {}).get("StringWithMarkup", []):
                    signal_words.add(
                        item.get("String", "").strip()
                    )
            if name == "Pictogram(s)":
                for item in obj.get("Value", {}).get("StringWithMarkup", []):
                    for m in item.get("Markup", []):
                        if m.get("Type") == "Icon":
                            pictograms.add(
                                m.get("Extra", "").strip()
                            )
            for v in obj.values():
                walk(v)
        elif isinstance(obj, list):
            for item in obj:
                walk(item)
    walk(data)
    return {
        "H_codes": "; ".join(sorted(h_codes)),
        "Pictograms": "; ".join(sorted(pictograms)),
        "Signal_Word": "; ".join(sorted(signal_words))
    }

results = []

for i, cid in enumerate(cids):
    data = get_ghs_section(cid, session)
    ghs = extract_ghs(data) if data else {
        "H_codes": "",
        "Pictograms": "",
        "Signal_Word": ""
    }
    results.append({
        "CID": cid,
        **ghs
    })
    if i % 200 == 0:
        print(i)

ghs_df = pd.DataFrame(results)
ghs_df.to_csv("H350_H360_H361_corrected_extracted_codes_27_08_2026.csv", index=False)


X = pd.read_csv("GHS_Classes_Binaries.csv")
X = X.iloc[:,1:]
X=X.iloc[:,:4]

### How to replace X rows containing the same "CID" column as ghs_df "CID" values with all those rows of ghs_df whose column 'H_codes' differs from the same labeled column 'H_codes' of X?


import re

# 1. Set 'CID' as index temporarily for alignment
X_indexed = X.set_index('CID')
ghs_indexed = ghs_df.set_index('CID')

# Get common CIDs
common_cids = X_indexed.index.intersection(ghs_indexed.index)

# Align data for common CIDs
x_codes = X_indexed.loc[common_cids, 'H_codes'].astype(str)
ghs_codes = ghs_indexed.loc[common_cids, 'H_codes'].astype(str)

# Regex pattern: find letters/dashes right after 3 digits, but before a delimiter/end of string
# This turns "H360f-d; H350i" into "H360; H350"
suffix_pattern = r'(?<=H\d{3})[a-zA-Z\-]+'

def strip_suffixes(text):
    return re.sub(suffix_pattern, '', text)

# Normalise both series to remove suffixes
x_codes_cleaned = x_codes.apply(strip_suffixes)
ghs_codes_cleaned = ghs_codes.apply(strip_suffixes)

# --- NEW MISMATCH MASK CRITERIA ---
# Condition A: The original text strings are different
# Condition B: The strings become exactly equal once suffixes are stripped
mismatch_mask = (x_codes != ghs_codes) & (x_codes_cleaned == ghs_codes_cleaned)

# Extract final matching CIDs to update
cids_to_update = common_cids[mismatch_mask]

# Additional Question: Count the number of row replacements
replacement_count = len(cids_to_update)
print(f"Number of row replacements due strictly to missing suffixes: {replacement_count}")

# 3. Perform the replacement in-place or on a new DataFrame copy
New_X = X.copy()
New_X.set_index('CID', inplace=True)
New_X.loc[cids_to_update, 'H_codes'] = ghs_indexed.loc[cids_to_update, 'H_codes']

# 4. Restore 'CID' back to a standard column
New_X.reset_index(inplace=True)
New_X.to_csv("GHS_Codes_CORR_27082026.csv", index=False)

