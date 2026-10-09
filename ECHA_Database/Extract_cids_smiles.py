import requests
from urllib.parse import quote
import pandas as pd
import re
import time


A = pd.read_csv("Missing_CID_Harmonised_List.csv")

session = requests.Session()
session.headers.update({
    "User-Agent": "ozone regulatory research (contact: ozren_jovic@yahoo.com)"
})


cas_regex = r"\b\d{2,7}-\d{2}-\d\b"


from urllib.parse import quote

def cas_to_cid(cas_number):
    # Remove whitespace and ensure clean string format
    clean_cas = str(cas_number).strip()
    encoded = quote(clean_cas)        
    # PubChem processes CAS numbers via the name endpoint
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{encoded}/cids/JSON"        
    r = session.get(url, timeout=20)
    if r.status_code != 200:
        return None            
    data = r.json()
    return data.get("IdentifierList", {}).get("CID", [None])[0]


def normalize_name(name):
    name = name.lower().strip()    
    # remove bracketed synonyms
    if "(" in name:
        name = name.split("(")[0].strip()    
    # British → American normalization (very important for PubChem)
    name = name.replace("sulph", "sulf")    
    return name


def name_to_cid(name):
    clean = normalize_name(name)
    encoded = quote(clean)    
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{encoded}/cids/JSON"    
    r = session.get(url, timeout=20)
    if r.status_code != 200:
        return None    
    data = r.json()
    return data.get("IdentifierList", {}).get("CID", [None])[0]


def search_name_to_cid(name):
    url = "https://pubchem.ncbi.nlm.nih.gov/rest/autocomplete/compound/" + name
    r = requests.get(url, timeout=20)
    if r.status_code != 200:
        return None    
    suggestions = r.json().get("dictionary_terms", {}).get("compound", [])
    if not suggestions:
        return None
    best = suggestions[0]    
    # now resolve that to CID
    url2 = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{best}/cids/JSON"
    r2 = requests.get(url2, timeout=20)
    if r2.status_code != 200:
        return None    
    return r2.json()["IdentifierList"]["CID"][0]
    

def name_to_cid_2(name):
    clean = normalize_name(name)
    encoded = quote(clean)   
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{encoded}/cids/TXT?name_type=word"
    r = session.get(url, timeout=20)
    if r.status_code != 200:
        return None
    text = r.text.strip()
    if not text:
        return None
    return int(text.splitlines()[0])


def cid_to_smiles(cid):
    if not cid:
        return None        
    # Requesting Canonical SMILES (change to 'IsomericSMILES' if stereochemistry is needed)
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}//property/CanonicalSMILES/JSON"    
    r = session.get(url, timeout=20)
    if r.status_code != 200:
        return None        
    data = r.json()
    try:
        return data["PropertyTable"]["Properties"][0]["ConnectivitySMILES"]
    except (KeyError, IndexError):
        return None


def cid_to_cas(cid):
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/synonyms/JSON"
    r = session.get(url, timeout=20)
    if r.status_code != 200:
        return None
    syns = r.json().get("InformationList", {}).get("Information", [])[0].get("Synonym", [])
    for s in syns:
        m = re.search(cas_regex, s)
        if m:
            return m.group(0)
    return None



names_df_2 = A
names = names_df_2.loc[:,"Substance name"].tolist()
cas_numbers = names_df_2["CAS number"].tolist()
#cids = names_df_2["CID"].tolist()

rows_2 = []

for i, cas in enumerate(cas_numbers):    
    # 1) first try exact PUG name match
    cid = cas_to_cid(cas)    
    # 2) fallback to autocomplete if that failed
    if cid is None:
        cid = search_name_to_cid(cas)
        if cid is None:
            cid = name_to_cid(normalize_name(names[i]))
            if cid is None:
                cid = name_to_cid_2(normalize_name(names[i]))
                if cid is None:
                    cid = search_name_to_cid(normalize_name(names[i]))
    if cas is None and cid is not None:
        cas = cid_to_cas(cid)                  
    # 3) get CAS as before
    smiles = cid_to_smiles(cid) if cid else None
    rows_2.append({
        "Substance name" : names[i],
        "CAS": cas,
        "CID": cid,
        "SMILES": smiles
    })
    if i % 10 == 0:
        print(i, cas, cid)
    time.sleep(3)


### Error occured ### loop has to be repeated
rows_2 =pd.DataFrame(rows_2)

rows_2.to_csv("Curated_2_part_1_Missing_CID_Harmonised_List.csv",index=False)

rows = pd.read_csv("Curated_2_part_1_Missing_CID_Harmonised_List.csv")
row_all = pd.concat([rows,rows_2],axis=0)
row_all.to_csv("For_Curating_2_Missing_CID_Harmonised_List.csv",index=False) 

df_subset = names_df_2[552:]
names_df_2 = df_subset # repeat the loop from above
