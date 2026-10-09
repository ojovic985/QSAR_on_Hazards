from __future__ import division
import torch
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore") #suppress warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import csv
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV,GridSearchCV
import math
import xgboost as xgb
from scipy.stats.stats import pearsonr
from sklearn.metrics import auc
from sklearn.metrics import roc_auc_score
from scipy.stats import chisquare

#inp = pd.read_csv('.csv', sep=',')
#Y=inp.iloc[:,0]
#Y1=Y.to_numpy()

#np.set_printoptions(threshold=np.inf)
#pd.set_option("display.max_columns", None)
#pd.set_option("display.max_rows", None)

# list(X4r.columns.values)

Y1=["MW","nHeavyAtom","TopoPSA","VABC","PetitjeanNumber","XLogP","nHBAcc","nHBDon","nAcid","nBase","nRotB","Kier1","nRing","naAromAtom","TPSA","WPATH","LabuteASA","BalabanJ","BertzCT"]


## Dataset pre-preparation for compromise with large databases

inp = pd.read_csv('GHS_Merged_Padel_descriptors_rdkit_and_fingerprints.csv', sep=',')
#inp = pd.read_csv('CDK_Updated_nitro/GHS_Merged_Padel_descriptors_rdkit_and_fingerprints_updated_nitro.csv', sep=',') test with updated nitro

inp = inp.drop(columns = inp.loc[:,'FP_0':'FP_2047'].columns)
inp = inp.drop(['Name', 'Formula', 'SMILES', 'InChIKey', 'standard_smiles'], axis=1)


inp = inp.replace("#NAME?", np.nan)


type_dict = {col: float for col in inp.columns}
type_dict['CID']= int

inp = inp.astype(type_dict)
inp = inp[inp['frag_flag']==0]
inp = inp.drop(['frag_flag', 'frag_count'], axis=1)

inp3 = pd.read_csv("GHS_Classes_Binaries.csv", sep=',') # inp2.drop(['Health', 'Fire', 'Instability', 'Water', 'Oxidizer', 'Instability-AlwStab-0', 'Health-Injury-234', 'standard_smiles'], axis=1)
inp3 = inp3.iloc[:,1:]
inp3 = inp3.drop(['H_codes','Pictograms','Signal_Word'], axis=1)
inp3 = inp3.astype(int)

inp = inp.merge(inp3,on="CID",how='left')

inp = inp[inp["Flammable_Liquids"].notna() & ~np.isinf(inp["Flammable_Liquids"])]
inp = inp.reset_index()
inp = inp.iloc[:,1:]

Y = inp.loc[:,'Explosives':'Global_Warming'].astype(int)
Y.to_csv("213801_Y_values.csv",index=False)
Y1=pd.concat([inp["CID"],Y],axis=1)
Y1.to_csv("213801_Y_values_with_CID.csv",index=False)
X = inp.drop(columns = inp.loc[:,'Explosives':'Global_Warming'].columns)

YU=X.loc[:,X.apply(pd.Series.nunique) != 1]
Fe44=YU.T.drop_duplicates().T

Fe44.replace([np.inf, -np.inf], np.nan, inplace=True)

Fe44 = Fe44.dropna(axis=1)

### Testing
#Te=np.repeat(1, [Fe44.shape[1]], axis=0)
#Ve=np.diag(Te)
#Fe55=pd.DataFrame.corr(Fe44)
#Te55=Fe55-Ve
#Terek=np.zeros(Fe55.shape[1])
#for i in range(len(Terek)):
#  Terek[i]=np.max(Te55.iloc[:,i])

  
#haa=np.max(Terek)
###Test ended with haa being lower than one, and withouT nan values!

#Fe33 = X.loc[:,~X.apply(lambda x: x.duplicated(),axis=1).all()].copy()

X=Fe44
del Fe44

np.sum(X.isna().sum())
#np.int64(0)

X.to_csv("CID_Charge_and_NonNa_Padel_Indep_vars_213801_rows.csv",index=False) #dimension 213801 x 420

X.to_csv("CID_Charge_and_NonNa_Padel_Indep_vars_213801_rows_updated_nitro.csv",index=False) #dimension 213801 x 420 but does NOT have sorted CIDs in the same way as CID_Charge_and_NonNa_Padel_Indep_vars_213801_rows.c !!!!!!!!!!!!!!!!!!!!

X_test = pd.read_csv('CID_Charge_and_NonNa_Padel_Indep_vars_213801_rows.csv')

# X.columns.equals(X_test.columns) > So, the same columns between CID_Charge_and_NonNa_Padel_Indep_vars_213801_rows and CID_Charge_and_NonNa_Padel_Indep_vars_213801_rows_updated_nitro





#PART II


from __future__ import division
import torch
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore") #suppress warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import csv
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV,GridSearchCV
import math
import xgboost as xgb
from scipy.stats.stats import pearsonr
from sklearn.metrics import auc
from sklearn.metrics import roc_auc_score
from scipy.stats import chisquare

inp = pd.read_csv('GHS_Merged_Padel_descriptors_rdkit_and_fingerprints.csv', sep=',')
inp = inp.drop(columns = inp.loc[:,'ATS0m':'Zagreb'].columns)

inp = inp.drop(['Name', 'Formula', 'SMILES', 'InChIKey', 'standard_smiles'], axis=1)


inp = inp.replace("#NAME?", np.nan)


type_dict = {col: float for col in inp.columns}
type_dict['CID']= int
inp = inp.astype(type_dict)
inp = inp[inp['frag_flag']==0]
inp = inp.drop(['frag_flag', 'frag_count'], axis=1)

inp3 = pd.read_csv("GHS_Classes_Binaries.csv", sep=',') # inp2.drop(['Health', 'Fire', 'Instability', 'Water', 'Oxidizer', 'Instability-AlwStab-0', 'Health-Injury-234', 'standard_smiles'], axis=1)
inp3 = inp3.iloc[:,1:]
inp3 = inp3.drop(['H_codes','Pictograms','Signal_Word'], axis=1)
inp3 = inp3.astype(int)

inp = inp.merge(inp3,on="CID",how='left')

inp = inp[inp["Flammable_Liquids"].notna() & ~np.isinf(inp["Flammable_Liquids"])]
inp = inp.reset_index()
inp = inp.iloc[:,1:]


Y = inp.loc[:,'Explosives':'Global_Warming'].astype(int)
#Y.to_csv("213801_Y_values.csv",index=False) # verified
#Y1=pd.concat([inp["CID"],Y],axis=1)
#Y1.to_csv("213801_Y_values_with_CID.csv",index=False) # to verify
X = inp.drop(columns = inp.loc[:,'Explosives':'Global_Warming'].columns)

YU=X.loc[:,X.apply(pd.Series.nunique) != 1]
Fe44=YU.T.drop_duplicates().T

Fe44.replace([np.inf, -np.inf], np.nan, inplace=True)

Fe44 = Fe44.dropna(axis=1)


X=Fe44
del Fe44

np.sum(X.isna().sum())
#np.int64(0)

#>>> X.columns[0:23]
#Index(['CID', 'apol', 'naAromAtom', 'nAromBond', 'nAtom', 'nHeavyAtom', 'nH',
#       'nB', 'nC', 'nN', 'nO', 'nS', 'nP', 'nF', 'nCl', 'nBr', 'nI', 'nX',
#       'charge', 'LabuteASA', 'BalabanJ', 'BertzCT', 'FP_0'],
#      dtype='object')


X.to_csv("CID_Fingeprint_and_var_input_13_5_2026_of_213801_rows.csv",index=False) #dimension 213801 x 2070

# Part III Merging

inp1 = pd.read_csv('CID_Charge_and_NonNa_Padel_Indep_vars_213801_rows.csv', sep=',')

inp2 = pd.read_csv('CID_Fingeprint_and_var_input_13_5_2026_of_213801_rows.csv', sep=',')

inp2 = inp2.drop(columns = inp2.loc[:,'CID':'BertzCT'].columns)

inp = pd.concat([inp1,inp2],axis=1)

inp.to_csv("213801_rows_All_Indep_vars_with_CID_Charge.csv",index=False)




inp1 = pd.read_csv('CID_Charge_and_NonNa_Padel_Indep_vars_213801_rows.csv', sep=',')

inp3A = pd.read_csv("MACCSFingerprinter_for_GHS_Classes.csv")
inp3B = pd.read_csv("ExtendedFingerprinter_for_GHS_Classes.csv")
inp3C = pd.read_csv("EStateFingerprinter_for_GHS_Classes.csv")
inp3D = pd.read_csv("Fingerprinter_for_GHS_Classes.csv")

inp3_1 = inp3A.merge(inp3B,on="CID",how='left')
del inp3A
del inp3B
inp3_2 = inp3_1.merge(inp3C,on="CID",how='inner')
del inp3C
inp3_3 = inp3_2.merge(inp3D,on="CID",how='left')
del inp3D
inp3 = inp1.merge(inp3_3,on="CID",how='inner')
inp3.to_csv("EXP_2_CID_Charge_and_NonNa_Padel_Indep_vars_213801_rows_plus_MACCS_Ext_EState_Fingerprinter.csv",index=False)



inp8 = pd.read_csv("GHS_Classes_Binaries.csv", sep=',') # inp2.drop(['Health', 'Fire', 'Instability', 'Water', 'Oxidizer', 'Instability-AlwStab-0', 'Health-Injury-234', 'standard_smiles'], axis=1)
inp8 = inp8.iloc[:,1:]
inp8 = inp8.drop(['H_codes','Pictograms','Signal_Word'], axis=1)
inp8 = inp8.astype(int)


inp3 = inp3.replace("#NAME?", np.nan)
type_dict = {col: float for col in inp3.columns}
type_dict['CID']= int
inp3 = inp3.astype(type_dict)


inp3 = inp3.merge(inp8,on="CID",how='inner')

inp3 = inp3[inp3["Flammable_Liquids"].notna() & ~np.isinf(inp3["Flammable_Liquids"])]
inp3 = inp3.reset_index()
inp3 = inp3.iloc[:,1:]


Y = inp3.loc[:,'Explosives':'Global_Warming'].astype(int)
Y.to_csv("EXP_2A_213772_Y_values.csv",index=False)
inp3 = inp3.drop(columns = inp3.loc[:,'Explosives':'Global_Warming'].columns)
X = inp3
YU=X.loc[:,X.apply(pd.Series.nunique) != 1]
Fe44=YU.T.drop_duplicates().T
Fe44.replace([np.inf, -np.inf], np.nan, inplace=True)

Fe44 = Fe44.dropna(axis=1)
X=Fe44
del Fe44
X.to_csv("EXP_2A_CID_Charge_and_NonNa_Padel_Indep_vars_213772_rows_plus_MACCS_Ext_EState_Fingerprinter.csv",index=False)


inp1 = pd.read_csv('CID_Charge_and_NonNa_Padel_Indep_vars_213801_rows.csv', sep=',')

inp3A = pd.read_csv("MACCSFingerprinter_for_GHS_Classes.csv")
inp3B = pd.read_csv("ExtendedFingerprinter_for_GHS_Classes.csv")
inp3C = pd.read_csv("Fingerprinter_for_GHS_Classes.csv")

inp3_1 = inp3A.merge(inp3B,on="CID",how='left')
del inp3A
del inp3B
inp3_2 = inp3_1.merge(inp3C,on="CID",how='left')
del inp3C
del inp3_1
inp3 = inp1.merge(inp3_2,on="CID",how='inner')
del inp1

inp8 = pd.read_csv("GHS_Classes_Binaries.csv", sep=',') # inp2.drop(['Health', 'Fire', 'Instability', 'Water', 'Oxidizer', 'Instability-AlwStab-0', 'Health-Injury-234', 'standard_smiles'], axis=1)
inp8 = inp8.iloc[:,1:]
inp8 = inp8.drop(['H_codes','Pictograms','Signal_Word'], axis=1)
inp8 = inp8.astype(int)


inp3 = inp3.replace("#NAME?", np.nan)
type_dict = {col: float for col in inp3.columns}
type_dict['CID']= int
inp3 = inp3.astype(type_dict)


#### this whole part is already done earlier
inp3 = inp3.merge(inp8,on="CID",how='inner')
inp3 = inp3[inp3["Flammable_Liquids"].notna() & ~np.isinf(inp3["Flammable_Liquids"])]
inp3 = inp3.reset_index()
inp3 = inp3.iloc[:,1:]


Y = inp3.loc[:,'Explosives':'Global_Warming'].astype(int)
Y.to_csv("EXP_2_213801_Y_values.csv",index=False) 

inp3 = inp3.drop(columns = inp3.loc[:,'Explosives':'Global_Warming'].columns)
X = inp3
YU=X.loc[:,X.apply(pd.Series.nunique) != 1]
Fe44=YU.T.drop_duplicates().T
Fe44.replace([np.inf, -np.inf], np.nan, inplace=True)

Fe44 = Fe44.dropna(axis=1)
X=Fe44
del Fe44
X.to_csv("EXP_2_CID_Charge_and_NonNa_Padel_Indep_vars_213801_rows_plus_MACCS_Ext_Fingerprinter.csv",index=False) # This 












inp1 = pd.read_csv('CID_Charge_and_NonNa_Padel_Indep_vars_213801_rows.csv', sep=',')

inp3E = pd.read_csv("AtomPairs2DFingerprinter_for_GHS_Classes.csv")
inp3F = pd.read_csv("GraphOnlyFingerprinter_for_GHS_Classes.csv")
inp3G = pd.read_csv("SubstructureFingerprinter_for_GHS_Classes.csv")

inp3_1 = inp3E.merge(inp3F,on="CID",how='left')
del inp3E
del inp3F
inp3_2 = inp3_1.merge(inp3G,on="CID",how='left')
del inp3G


inp3 = inp1.merge(inp3_2,on="CID",how='inner')

inp3.to_csv("EXP_3_CID_Charge_and_NonNa_Padel_Indep_vars_213801_rows_plus_AtomPairs_Graph_Substructure.csv",index=False)

inp8 = pd.read_csv("GHS_Classes_Binaries.csv", sep=',') # inp2.drop(['Health', 'Fire', 'Instability', 'Water', 'Oxidizer', 'Instability-AlwStab-0', 'Health-Injury-234', 'standard_smiles'], axis=1)
inp8 = inp8.iloc[:,1:]
inp8 = inp8.drop(['H_codes','Pictograms','Signal_Word'], axis=1)
inp8 = inp8.astype(int)


inp3 = inp3.replace("#NAME?", np.nan)
type_dict = {col: float for col in inp3.columns}
type_dict['CID']= int
inp3 = inp3.astype(type_dict)


inp3 = inp3.merge(inp8,on="CID",how='inner')

inp3 = inp3[inp3["Flammable_Liquids"].notna() & ~np.isinf(inp3["Flammable_Liquids"])]
inp3 = inp3.reset_index()
inp3 = inp3.iloc[:,1:]


Y = inp3.loc[:,'Explosives':'Global_Warming'].astype(int)
Y.to_csv("GHS_Classes_Binaries_213801_Y_values.csv",index=False) # Earlier named as "EXP_3_213801_Y_values.csv"

inp3 = inp3.drop(columns = inp3.loc[:,'Explosives':'Global_Warming'].columns)
X = inp3
YU=X.loc[:,X.apply(pd.Series.nunique) != 1]
Fe44=YU.T.drop_duplicates().T
Fe44.replace([np.inf, -np.inf], np.nan, inplace=True)

Fe44 = Fe44.dropna(axis=1)
X=Fe44
del Fe44
X.to_csv("EXP_3_CID_Charge_and_NonNa_Padel_Indep_vars_213801_rows_plus_AtomPairs_Graph_Substructure.csv",index=False)






inp3G = pd.read_csv("PubchemFingerprinter_for_GHS_Classes.csv")

inp1 = pd.read_csv('CID_Charge_and_NonNa_Padel_Indep_vars_213801_rows.csv', sep=',')

inp3 = inp1.merge(inp3G,on="CID",how='inner')
X = inp3
YU=X.loc[:,X.apply(pd.Series.nunique) != 1]
Fe44=YU.T.drop_duplicates().T
Fe44.replace([np.inf, -np.inf], np.nan, inplace=True)

Fe44 = Fe44.dropna(axis=1)
X=Fe44
del Fe44
X.to_csv("EXP_4_CID_Charge_and_NonNa_Padel_Indep_vars_213801_rows_plus_PubchemFingerprinter.csv",index=False)
### No need to produce Y for exp 4 as it is the same as for EXP 3.





inp1 = pd.read_csv('CID_Charge_and_NonNa_Padel_Indep_vars_213801_rows.csv', sep=',')
inp2 = inp1['CID']
inp2.to_csv('CID_only_of_CID_Charge_and_NonNa_Padel_Indep_vars_213801_rows.csv',index=False)

#inp4 = pd.read_csv("KlekotaRothFingerprinter_for_GHS_Classes.csv")
#only 243 thousand instead of 269 thousand descriptors. Couldn't be merged with inp4
# inp3 = inp1.merge(inp4,on="CID",how='inner')

#so attempt2 with only KlekotaRoth models:

inp4 = pd.read_csv("KlekotaRothFingerprinter_for_GHS_Classes.csv")

inp1 = pd.read_csv('CID_only_of_CID_Charge_and_NonNa_Padel_Indep_vars_213801_rows.csv', sep=',')

inp = inp1.merge(inp4,on="CID",how='left')

