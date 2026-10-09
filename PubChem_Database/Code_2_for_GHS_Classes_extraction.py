import pandas as pd
import time
import random

inp9 = pd.read_csv("GHS_cids_4_from_Padel_of_Hazard_Classes_part_1.csv")

cids = inp9["CID"].tolist()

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


def get_ghs_section(cid, session, max_attempts=12):
    url = (
        f"https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/{cid}/JSON"
        "?heading=GHS%20Classification")
    for attempt in range(max_attempts):
        try:
            r = session.get(url, timeout=25)
            if r.status_code == 404:
                return "HTTP 404" 
            # Good response
            if r.status_code == 200:
                # small polite delay
                time.sleep(0.15)
                return r.json()
            # PubChem throttling
            if r.status_code in [429, 503]:
                wait = (2 ** attempt) + random.uniform(0.5, 1.5)
                print(f"CID {cid}: throttled ({r.status_code}), sleeping {wait:.1f}s")
                time.sleep(wait)
                continue
            # Other HTTP issues → skip safely
            print(f"CID {cid}: HTTP {r.status_code}, skipping")
            return None
        except requests.exceptions.RequestException as e:
            wait = (2 ** attempt) + random.uniform(0.5, 1.5)
            print(f"CID {cid}: network error, sleeping {wait:.1f}s")
            time.sleep(wait)
    # After many attempts, just skip — NEVER crash loop
    print(f"CID {cid}: failed after retries, skipping")
    return None


import re

def extract_ghs(data):
    h_codes = set()
    pictograms = set()
    signal_words = set()
    def walk(obj):
        if isinstance(obj, dict):
            name = obj.get("Name", "")
            # --- H codes ---
            if name == "GHS Hazard Statements":
                for item in obj.get("Value", {}).get("StringWithMarkup", []):
                    text = item.get("String", "")
                    found = re.findall(r'H\d{3}', text)
                    h_codes.update(found)
            # --- Signal word (note: Name is "Signal") ---
            if name == "Signal":
                for item in obj.get("Value", {}).get("StringWithMarkup", []):
                    signal_words.add(item.get("String", "").strip())
            # --- Pictograms from Markup, NOT String ---
            if name == "Pictogram(s)":
                for item in obj.get("Value", {}).get("StringWithMarkup", []):
                    for m in item.get("Markup", []):
                        if m.get("Type") == "Icon":
                            pictograms.add(m.get("Extra", "").strip())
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
    time.sleep(0.12)
    if i % 200 == 0:
        print(i)


ghs_df = pd.DataFrame(results)
ghs_df.to_csv("GHS_codes_of_cids_4_from_Padel_of_Hazard_Classes_part_1_2.csv", index=False)

