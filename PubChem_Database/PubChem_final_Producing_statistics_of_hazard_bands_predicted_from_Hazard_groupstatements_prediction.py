import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report

Yuk = pd.read_csv("213801_Yuk_vals_from_27082026_Extracted_Hazard_bands.csv")
#df = pd.read_csv("EXP_4_CID_charge_NonNa_Padel_Indep_vars_2801_rows_plus_Pubchem.csv")
#df2 = pd.concat([df['CID'],Yuk],axis=1)
df2 = Yuk
df2['CID'] = df2['CID'].astype(int)

funct = 'band_eye'
#funct = 'band_inhal'
#funct = 'band_skin_local'
#funct = 'band_skin_sys'


inp2_cv=pd.read_csv("PubChem_171041_CV_predicted_H_statements_and_hazard_bands.csv")
inp2_cv_rel = inp2_cv[['CID','band_eye',  'band_inhal',  'band_skin_local', 'band_skin_sys']]
inp2_cv_rel = inp2_cv_rel.rename(columns ={'band_eye': 'band_eye_cv_pred', 'band_inhal':'band_inhal_cv_pred','band_skin_local':'band_skin_local_cv_pred','band_skin_sys':'band_skin_sys_cv_pred'})

inp2_tr=pd.read_csv("PubChem_171041_cal_predicted_H_statements_and_hazard_bands.csv")
inp2_tr_rel = inp2_tr[['CID','band_eye',  'band_inhal',  'band_skin_local', 'band_skin_sys']]
inp2_tr_rel = inp2_tr_rel.rename(columns ={'band_eye': 'band_eye_tr_pred', 'band_inhal':'band_inhal_tr_pred','band_skin_local':'band_skin_local_tr_pred','band_skin_sys':'band_skin_sys_tr_pred'})

inp2_te=pd.read_csv("PubChem_42760_val_predicted_H_statements_and_hazard_bands.csv")
inp2_te_rel = inp2_te[['CID','band_eye',  'band_inhal',  'band_skin_local', 'band_skin_sys']]
inp2_te_rel = inp2_te_rel.rename(columns ={'band_eye': 'band_eye_te_pred', 'band_inhal':'band_inhal_te_pred','band_skin_local':'band_skin_local_te_pred','band_skin_sys':'band_skin_sys_te_pred'})

band_to_int = {
    "n.a.": 0,
    "A": 1,
    "B": 2,
    "C": 3,
    "D": 4,
    "E": 5}

####### For band eye of classes B-E: proceed to the end of file (after results) and come back
##*COME BACK*##

X = inp2_cv_rel.merge(df2,on='CID',how='inner')
X2 = X.merge(inp2_tr_rel,on='CID',how='inner')
X3 = inp2_te_rel.merge(df2,on='CID',how='inner')


Y = df2[f'{funct}'].map(band_to_int)
Y = X2[f'{funct}_tr_pred'].map(band_to_int)
Y = X2[f'{funct}_cv_pred'].map(band_to_int)
Y = X3[f'{funct}_te_pred'].map(band_to_int)

counts = np.bincount(Y)
for value, count in enumerate(counts):
   print(f"Number of {value}: {count}")

    
Ytrue_trCV =  X2[f'{funct}'].map(band_to_int)
Ytrue_te = X3[f'{funct}'].map(band_to_int)

Y_pred_cv = X2[f'{funct}_cv_pred'].map(band_to_int)
Y_pred_tr = X2[f'{funct}_tr_pred'].map(band_to_int)
Y_pred_te = X3[f'{funct}_te_pred'].map(band_to_int)

################ For band_eye with four classes B-E ####
Ytrue_trCV = Ytrue_trCV - 2
Ytrue_te = Ytrue_te - 2
Y_pred_cv = Y_pred_cv - 2
Y_pred_tr = Y_pred_tr - 2
Y_pred_te = Y_pred_te -2
num_classes = 4
############### For band_eye with four classes B-E ####


if funct == 'band_eye': # and we regard five classes for band_inhal although six is another option to analyse
    num_classes = 5
    for i in range(len(Ytrue_trCV)):
        if Ytrue_trCV[i]>1:
            Ytrue_trCV[i]=Ytrue_trCV[i]-1
    for i in range(len(Ytrue_te)):
        if Ytrue_te[i]>1:
            Ytrue_te[i]=Ytrue_te[i]-1
    for i in range(len(Y_pred_cv)):
        if Y_pred_cv[i]>1:
            Y_pred_cv[i]=Y_pred_cv[i]-1
    for i in range(len(Y_pred_tr)):
        if Y_pred_tr[i]>1:
            Y_pred_tr[i]=Y_pred_tr[i]-1
    for i in range(len(Y_pred_te)):
        if Y_pred_te[i]>1:
            Y_pred_te[i]=Y_pred_te[i]-1
else:
    num_classes = 6


def calculate_multiclass_metrics(y_true, y_pred):
        cm = confusion_matrix(y_true, y_pred, labels=range(num_classes))    
        # 3. Vectorized extraction of TP, FP, FN, TN per class via matrix manipulation
        tp = np.diag(cm)
        fp = np.sum(cm, axis=0) - tp
        fn = np.sum(cm, axis=1) - tp
        tn = np.sum(cm) - (tp + fp + fn)    
        # 4. Calculate core metrics per class (handles division by zero safely)
        precision_per_class = np.divide(tp, (tp + fp), out=np.zeros_like(tp, dtype=float), where=(tp + fp) != 0)
        recall_per_class = np.divide(tp, (tp + fn), out=np.zeros_like(tp, dtype=float), where=(tp + fn) != 0)
        specificity_per_class = np.divide(tn, (tn + fp), out=np.zeros_like(tn, dtype=float), where=(tn + fp) != 0)
        f1_per_class = np.divide(2 * tp, (2 * tp + fp + fn), out=np.zeros_like(tp, dtype=float), where=(2 * tp + fp + fn) != 0)
        bal_acc_per_class = recall_per_class   
        # 5. Global Aggregations (Macro-averaging provides unweighted mean across all classes)
        metrics = {
            'accuracy': np.sum(tp) / len(y_true),
            'precision_macro': np.mean(precision_per_class),
            'recall_macro': np.mean(recall_per_class),
            'specificity_macro': np.mean(specificity_per_class),
            'f1_macro': np.mean(f1_per_class),
            'balanced_accuracy_macro': np.mean(bal_acc_per_class),
            # Raw arrays stored if detailed class breakdown inspection is needed
            'per_class_tp': tp, 'per_class_tn': tn, 'per_class_fp': fp, 'per_class_fn': fn,
            'per_class_f1': f1_per_class
        }
        return metrics
   

m_tr = calculate_multiclass_metrics(Ytrue_trCV, Y_pred_tr)
m_cv = calculate_multiclass_metrics(Ytrue_trCV, Y_pred_cv)
m_te = calculate_multiclass_metrics(Ytrue_te, Y_pred_te)

print(f"Accuracy:     Test={m_te['accuracy']:.4f} | Train={m_tr['accuracy']:.4f} | CV={m_cv['accuracy']:.4f}")
print(f"Balanced Acc: Test={m_te['balanced_accuracy_macro']:.4f} | Train={m_tr['balanced_accuracy_macro']:.4f} | CV={m_cv['balanced_accuracy_macro']:.4f}")
print(f"Precision:    Test={m_te['precision_macro']:.4f} | Train={m_tr['precision_macro']:.4f} | CV={m_cv['precision_macro']:.4f}")
print(f"Recall:       Test={m_te['recall_macro']:.4f} | Train={m_tr['recall_macro']:.4f} | CV={m_cv['recall_macro']:.4f}")
print(f"Specificity:  Test={m_te['specificity_macro']:.4f} | Train={m_tr['specificity_macro']:.4f} | CV={m_cv['specificity_macro']:.4f}")
print(f"F1 Score (Macro): Test={m_te['f1_macro']:.4f} | Train={m_tr['f1_macro']:.4f} | CV={m_cv['f1_macro']:.4f}")


###################### funct = 'band_eye' for five classes ####################################

Accuracy:     Test=0.7395 | Train=0.7777 | CV=0.7325
Balanced Acc: Test=0.4536 | Train=0.5249 | CV=0.4372
Precision:    Test=0.6405 | Train=0.7533 | CV=0.6556
Recall:       Test=0.4536 | Train=0.5249 | CV=0.4372
Specificity:  Test=0.8794 | Train=0.8955 | CV=0.8760
F1 Score (Macro): Test=0.4946 | Train=0.5779 | CV=0.4774

################ End of band_eye for five classes results ####################


###################### funct = 'band_inhal' for six classes ####################################

Accuracy:     Test=0.7389 | Train=0.7747 | CV=0.7324
Balanced Acc: Test=0.4644 | Train=0.5227 | CV=0.4364
Precision:    Test=0.6298 | Train=0.7410 | CV=0.6500
Recall:       Test=0.4644 | Train=0.5227 | CV=0.4364
Specificity:  Test=0.8985 | Train=0.9108 | CV=0.8954
F1 Score (Macro): Test=0.4960 | Train=0.5733 | CV=0.4791

################ End of band_inhal results for six classes ####################


###################### funct = 'band_skin_local' six classes ####################################

Accuracy:     Test=0.7601 | Train=0.8049 | CV=0.7486
Balanced Acc: Test=0.4244 | Train=0.5026 | CV=0.4062
Precision:    Test=0.6176 | Train=0.7444 | CV=0.6220
Recall:       Test=0.4244 | Train=0.5026 | CV=0.4062
Specificity:  Test=0.9085 | Train=0.9249 | CV=0.9044
F1 Score (Macro): Test=0.4577 | Train=0.5463 | CV=0.4379

################ End of band_skin_local results ####################


###################### funct = 'band_skin_sys' 6 classes ####################################

Accuracy:     Test=0.6585 | Train=0.7005 | CV=0.6452
Balanced Acc: Test=0.3214 | Train=0.3694 | CV=0.3035
Precision:    Test=0.5350 | Train=0.6410 | CV=0.5345
Recall:       Test=0.3214 | Train=0.3694 | CV=0.3035
Specificity:  Test=0.8980 | Train=0.9100 | CV=0.8939
F1 Score (Macro): Test=0.3566 | Train=0.4222 | CV=0.3351

################ End of band_skin_sys results ####################



####### For band eye of classes B-E: proceed to the end of file (after results), HERE:
#For four class Band-eye B-E:

if funct == 'band_eye':
   na_mask = df2["band_eye"] == "n.a."
   na_mask_2 = inp2_cv_rel["band_eye_cv_pred"] == "n.a."
   na_mask_3 = inp2_tr_rel["band_eye_tr_pred"] == "n.a."
   na_mask_4 = inp2_te_rel["band_eye_te_pred"] == "n.a."
   n_swapped = na_mask.sum()
   n_swapped_2 = na_mask_2.sum()
   n_swapped_3 = na_mask_3.sum()
   n_swapped_4 = na_mask_4.sum()
   df2.loc[na_mask, "band_eye"] = "B"
   inp2_cv_rel.loc[na_mask_2, "band_eye_cv_pred"] = "B"
   inp2_tr_rel.loc[na_mask_3, "band_eye_tr_pred"] = "B"
   inp2_te_rel.loc[na_mask_4, "band_eye_te_pred"] = "B"
   print(f"\n👁️ Eye endpoint: Converted {n_swapped} True 'n.a.' observations into class 'B'.")
   print(f"\n👁️ Eye endpoint: Converted {n_swapped_2} CV predicted 'n.a.' observations into class 'B'.")
   print(f"\n👁️ Eye endpoint: Converted {n_swapped_3} Tr predicted 'n.a.' observations into class 'B'.")
   print(f"\n👁️ Eye endpoint: Converted {n_swapped_4} Te predicted 'n.a.' observations into class 'B'.")

#### Now come back above the the point ##*COME BACK*##

###################### funct = 'band_eye' for four classes ####################################
Accuracy:     Test=0.7590 | Train=0.7970 | CV=0.7529
Balanced Acc: Test=0.5076 | Train=0.5687 | CV=0.4923
Precision:    Test=0.7301 | Train=0.8494 | CV=0.7550
Recall:       Test=0.5076 | Train=0.5687 | CV=0.4923
Specificity:  Test=0.8535 | Train=0.8738 | CV=0.8494
F1 Score (Macro): Test=0.5671 | Train=0.6443 | CV=0.5525
###################### funct = 'band_eye' for four classes ####################################

