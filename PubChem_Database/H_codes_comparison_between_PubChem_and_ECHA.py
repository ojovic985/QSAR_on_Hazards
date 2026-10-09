import pandas as pd


X1 = pd.read_csv("With_Also_GHS_Classes_Sol_Phase_4_ready_for_II_regression_After_Curation_step_4_on_14_08_2026.csv")
df = X1
df = df.drop_duplicates(subset=["CID"]).reset_index(drop=True)
df_p = df[['CID','H_codes']]
df_p['CID']=df_p['CID'].astype(int)
df_p=df_p.rename(columns = {'H_codes':'H_codes_ECHA'})

X2A =pd.read_csv("GHS_Classes_Binaries.csv")
X_H=pd.read_csv("213801_Y_values_with_CID.csv")

X2 = X_H.merge(X2A,on="CID",how="inner")
X2_p = X2[['CID','H_codes']]
X2_p['CID']=X2_p['CID'].astype(int)
X2_p=X2_p.rename(columns = {'H_codes':'H_codes_PubChem'}) # So for 2435 compounds of matching CID numbers between two Databases we merged H_codes from ECHA and PubChem for one-fragment compounds as two columns and now can compare their H_codes 

df_merge = df_p.merge(X2_p,on ='CID', how='inner')  # So for 2435 compounds of matching CID numbers between two Databases we merged H_codes from ECHA and PubChem for one-fragment compounds as two columns and now can compare their H_codes 

# Question: How do we code complete number of matches (both columns the same, but please not that same elements only sorted in different order mean the same information, example is below)

Example:
>>> df_merge
           CID                              H_codes_ECHA                                    H_codes_PubChem
0         7474  H351; H341; H331; H311; H301; H373; H411  H301; H302; H311; H312; H320; H331; H341; H350...
1          980                    H332; H312; H302; H373  H301; H302; H312; H314; H315; H317; H318; H332...
2         7492        H330; H310; H300; H373; H400; H410  H300; H310; H319; H330; H370; H372; H373; H400...
3         7497              H226; H332; H312; H302; H314  H226; H290; H302; H311; H312; H314; H318; H331...
4         7498                          H335; H315; H319                             H227; H315; H319; H335
...        ...                                       ...                                                ...
2430  11701254        H330; H302; H314; H334; H317; H412                 H302; H314; H317; H330; H334; H412 # all six elements match but they are sorted differently, the order should not effect confirmation of the same H-codes, how do code that?
2431    139038                                H315; H317                                               H317
2432      8773                                      H411           H302; H315; H318; H319; H335; H400; H410
2433      7789                                H317; H413                             H315; H319; H335; H400
2434  44146930              H226; H242; H315; H400; H410                       H226; H242; H315; H400; H410 # all elements are the same and sorted the same



# 1. Clean the strings by splitting by '; ' and converting them to sets
# We handle potential NaN values and strip accidental whitespaces
set_echa = df_merge['H_codes_ECHA'].dropna().str.split(';').apply(lambda x: set(i.strip() for i in x))
set_pubchem = df_merge['H_codes_PubChem'].dropna().str.split(';').apply(lambda x: set(i.strip() for i in x))

# 2. Check for exact equality between the sets
def check_exact_match(row):
    # Handle possible NaN values safely
    if pd.isna(row['H_codes_ECHA']) or pd.isna(row['H_codes_PubChem']):
        return False
        
    # Split strings by semicolon, strip whitespace, and compare sets
    echa_set = set(i.strip() for i in str(row['H_codes_ECHA']).split(';') if i.strip())
    pubchem_set = set(i.strip() for i in str(row['H_codes_PubChem']).split(';') if i.strip())
    
    return echa_set == pubchem_set

# Apply the function across rows (axis=1)
df_merge['is_exact_match'] = df_merge.apply(check_exact_match, axis=1)
 
# Count the total number of complete matches
total_matches = df_merge['is_exact_match'].sum()
print(f"Total number of exact matches: {total_matches}")

df_merge.to_csv("H_codes_comparison_output_between_PubChem_and_ECHA.csv",index=False)

Exact Matches: 881
ECHA is a strict subset of PubChem: 1208
PubChem is a strict subset of ECHA: 15
Partial Overlap (disagreeing mixtures): 274
Completely different H-codes (Zero Overlap): 65




