import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report

Yuk = pd.read_csv("Yuk_2801_CID_sorted_Hazard_bands.csv")
df = pd.read_csv("EXP_4_CID_charge_NonNa_Padel_Indep_vars_2801_rows_plus_Pubchem.csv")
df2 = pd.concat([df['CID'],Yuk],axis=1)
df2['CID'] = df2['CID'].astype(int)

inp2_cv=pd.read_csv("28_08_2026_to_run_on_other_laptop/ECHA_2241_CV_predicted_H_statements_and_hazard_bands.csv")
inp2_cv_rel = inp2_cv[['CID','band_eye',  'band_inhal',  'band_skin_local', 'band_skin_sys']]
inp2_cv_rel = inp2_cv_rel.rename(columns ={'band_eye': 'band_eye_cv_pred', 'band_inhal':'band_inhal_cv_pred','band_skin_local':'band_skin_local_cv_pred','band_skin_sys':'band_skin_sys_cv_pred'})

inp2_tr=pd.read_csv("28_08_2026_to_run_on_other_laptop/ECHA_2241_cal_predicted_H_statements_and_hazard_bands.csv")
inp2_tr_rel = inp2_tr[['CID','band_eye',  'band_inhal',  'band_skin_local', 'band_skin_sys']]
inp2_tr_rel = inp2_tr_rel.rename(columns ={'band_eye': 'band_eye_tr_pred', 'band_inhal':'band_inhal_tr_pred','band_skin_local':'band_skin_local_tr_pred','band_skin_sys':'band_skin_sys_tr_pred'})

inp2_te=pd.read_csv("28_08_2026_to_run_on_other_laptop/ECHA_560_val_predicted_H_statements_and_hazard_bands.csv")
inp2_te_rel = inp2_te[['CID','band_eye',  'band_inhal',  'band_skin_local', 'band_skin_sys']]
inp2_te_rel = inp2_te_rel.rename(columns ={'band_eye': 'band_eye_te_pred', 'band_inhal':'band_inhal_te_pred','band_skin_local':'band_skin_local_te_pred','band_skin_sys':'band_skin_sys_te_pred'})

band_to_int = {
    "n.a.": 0,
    "A": 1,
    "B": 2,
    "C": 3,
    "D": 4,
    "E": 5}

#funct = 'band_eye'
funct = 'band_inhal'
#funct = 'band_skin_local'
funct = 'band_skin_sys'


X = inp2_cv_rel.merge(df2,on='CID',how='inner')
X2 = X.merge(inp2_tr_rel,on='CID',how='inner')
X3 = inp2_te_rel.merge(df2,on='CID',how='inner')

Y = df2[f'{funct}'].map(band_to_int)

counts = np.bincount(Y)
for value, count in enumerate(counts):
   print(f"Number of {value}: {count}")

### For Five classes for 'band_inhal':
if funct == 'band_inhal' or funct == 'band_skin_sys':
    X2 = X2[X2[f'{funct}_tr_pred'] != 'A'].reset_index(drop=True)
    X2 = X2[X2[f'{funct}_cv_pred'] != 'A'].reset_index(drop=True)
    X3 = X3[X3[f'{funct}_te_pred'] != 'A'].reset_index(drop=True)

#X2=X2.reset.index()
    
Ytrue_trCV =  X2[f'{funct}'].map(band_to_int)
Ytrue_te = X3[f'{funct}'].map(band_to_int)

Y_pred_cv = X2[f'{funct}_cv_pred'].map(band_to_int)
Y_pred_tr = X2[f'{funct}_tr_pred'].map(band_to_int)
Y_pred_te = X3[f'{funct}_te_pred'].map(band_to_int)

Y = Ytrue_te

if funct != 'band_skin_local': # and we regard five classes for band_inhal although six is another option to analyse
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


###For six classes for 'band_inhal': # band_eye and band_skin_sys have 0 predicted training Cv and test set for class 'A' as is also the case with true classes
num_classes = 6
X = inp2_cv_rel.merge(df2,on='CID',how='inner')
X2 = X.merge(inp2_tr_rel,on='CID',how='inner')
X3 = inp2_te_rel.merge(df2,on='CID',how='inner')

Ytrue_trCV =  X2[f'{funct}'].map(band_to_int)
Ytrue_te = X3[f'{funct}'].map(band_to_int)

Y_pred_cv = X2[f'{funct}_cv_pred'].map(band_to_int)
Y_pred_tr = X2[f'{funct}_tr_pred'].map(band_to_int)
Y_pred_te = X3[f'{funct}_te_pred'].map(band_to_int)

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

Accuracy:     Test=0.5857 | Train=0.7492 | CV=0.5658
Balanced Acc: Test=0.2918 | Train=0.5696 | CV=0.2981
Precision:    Test=0.5229 | Train=0.7138 | CV=0.4915
Recall:       Test=0.2918 | Train=0.5696 | CV=0.2981
Specificity:  Test=0.8402 | Train=0.9060 | CV=0.8348
F1 Score (Macro): Test=0.3119 | Train=0.5899 | CV=0.2975

################ End of band_eye for five classes results ####################

###################### funct = 'band_inhal' for five classes ####################################

Accuracy:     Test=0.3560 | Train=0.6243 | CV=0.3162
Balanced Acc: Test=0.3824 | Train=0.6854 | CV=0.3362
Precision:    Test=0.4914 | Train=0.7287 | CV=0.4325
Recall:       Test=0.3824 | Train=0.6854 | CV=0.3362
Specificity:  Test=0.8420 | Train=0.9070 | CV=0.8308
F1 Score (Macro): Test=0.3532 | Train=0.6655 | CV=0.2941

################ End of band_inhal results for five classes ####################

### Why for band_inhal we consider five and six classes:

>>> Y = Ytrue_trCV
>>> counts = np.bincount(Y)
... for value, count in enumerate(counts):
...    print(f"Number of {value}: {count}")
... 
Number of 0: 651
Number of 1: 0
Number of 2: 343
Number of 3: 252
Number of 4: 847
Number of 5: 148
>>> Y = Ytrue_te
>>> counts = np.bincount(Y)
... for value, count in enumerate(counts):
...    print(f"Number of {value}: {count}")
...    
Number of 0: 145
Number of 1: 0
Number of 2: 92
Number of 3: 54
Number of 4: 236
Number of 5: 33

>>> Y = Y_pred_te
>>> counts = np.bincount(Y)
... for value, count in enumerate(counts):
...    print(f"Number of {value}: {count}")
...    
Number of 0: 307
Number of 1: 1
Number of 2: 91
Number of 3: 104
Number of 4: 43
Number of 5: 14
>>> Y = Y_pred_tr
>>> counts = np.bincount(Y)
... for value, count in enumerate(counts):
...    print(f"Number of {value}: {count}")
...    
Number of 0: 821
Number of 1: 2
Number of 2: 482
Number of 3: 534
Number of 4: 273
Number of 5: 129
>>> Y = Y_pred_cv
>>> counts = np.bincount(Y)
... for value, count in enumerate(counts):
...    print(f"Number of {value}: {count}")
...    
Number of 0: 1270
Number of 1: 3
Number of 2: 423
Number of 3: 367
Number of 4: 133
Number of 5: 45

>>> funct
'band_inhal'


###################### funct = 'band_inhal' for six classes ####################################
Accuracy:     Test=0.3554 | Train=0.6238 | CV=0.3155
Balanced Acc: Test=0.3180 | Train=0.5710 | CV=0.2795
Precision:    Test=0.4095 | Train=0.6073 | CV=0.3603
Recall:       Test=0.3180 | Train=0.5710 | CV=0.2795
Specificity:  Test=0.8683 | Train=0.9224 | CV=0.8589
F1 Score (Macro): Test=0.2940 | Train=0.5545 | CV=0.2448
################ End of band_inhal results for six classes ####################


###################### funct = 'band_skin_local' six classes ####################################

Accuracy:     Test=0.4750 | Train=0.7407 | CV=0.4560
Balanced Acc: Test=0.2984 | Train=0.6358 | CV=0.2952
Precision:    Test=0.5223 | Train=0.8249 | CV=0.4787
Recall:       Test=0.2984 | Train=0.6358 | CV=0.2952
Specificity:  Test=0.8651 | Train=0.9326 | CV=0.8590
F1 Score (Macro): Test=0.3135 | Train=0.6910 | CV=0.3133

################ End of band_skin_local results ####################


###################### funct = 'band_skin_sys' 5 classes ####################################

Accuracy:     Test=0.4268 | Train=0.6885 | CV=0.3855
Balanced Acc: Test=0.3788 | Train=0.6686 | CV=0.3128
Precision:    Test=0.4720 | Train=0.7413 | CV=0.4029
Recall:       Test=0.3788 | Train=0.6686 | CV=0.3128
Specificity:  Test=0.8447 | Train=0.9154 | CV=0.8312
F1 Score (Macro): Test=0.3745 | Train=0.6825 | CV=0.2994

################ End of band_skin_sys results ####################




#### for band_eye four classes analysis results for direct comparison with multiclass model, as in multiclass model, 19 n.a. examples for band_eye had to be deleted in the start as 19 examples are too few to build and test a model, so training, Cv and test analyses were conducted only on B, C, D and E classes (as band_eye does not have (even in theory) A class). Here in binary prediction of hazard H-statement groups one can predict n.a. examples from predicted H-statement groups (but usually cannot predict all H-statement groups), so here in H-statement analysis one predicts n.a., B-E classes. To make comparable multi-class prediction analysis with binary H-statement predictions for band_eye, we will try to obtain statistics by deleting n.a. class examples. 

import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report

Yuk = pd.read_csv("Yuk_2801_CID_sorted_Hazard_bands.csv")
df = pd.read_csv("EXP_4_CID_charge_NonNa_Padel_Indep_vars_2801_rows_plus_Pubchem.csv")
df2 = pd.concat([df['CID'],Yuk],axis=1)
df2['CID'] = df2['CID'].astype(int)

inp2_cv=pd.read_csv("28_08_2026_to_run_on_other_laptop/ECHA_2241_CV_predicted_H_statements_and_hazard_bands.csv")
inp2_cv_rel = inp2_cv[['CID','band_eye',  'band_inhal',  'band_skin_local', 'band_skin_sys']]
inp2_cv_rel = inp2_cv_rel.rename(columns ={'band_eye': 'band_eye_cv_pred', 'band_inhal':'band_inhal_cv_pred','band_skin_local':'band_skin_local_cv_pred','band_skin_sys':'band_skin_sys_cv_pred'})

inp2_tr=pd.read_csv("28_08_2026_to_run_on_other_laptop/ECHA_2241_cal_predicted_H_statements_and_hazard_bands.csv")
inp2_tr_rel = inp2_tr[['CID','band_eye',  'band_inhal',  'band_skin_local', 'band_skin_sys']]
inp2_tr_rel = inp2_tr_rel.rename(columns ={'band_eye': 'band_eye_tr_pred', 'band_inhal':'band_inhal_tr_pred','band_skin_local':'band_skin_local_tr_pred','band_skin_sys':'band_skin_sys_tr_pred'})

inp2_te=pd.read_csv("28_08_2026_to_run_on_other_laptop/ECHA_560_val_predicted_H_statements_and_hazard_bands.csv")
inp2_te_rel = inp2_te[['CID','band_eye',  'band_inhal',  'band_skin_local', 'band_skin_sys']]
inp2_te_rel = inp2_te_rel.rename(columns ={'band_eye': 'band_eye_te_pred', 'band_inhal':'band_inhal_te_pred','band_skin_local':'band_skin_local_te_pred','band_skin_sys':'band_skin_sys_te_pred'})

band_to_int = {
    "n.a.": 0,
    "A": 1,
    "B": 2,
    "C": 3,
    "D": 4,
    "E": 5}

band_to_int2 = {
    "n.a.": 0,
    "A": 0,
    "B": 0,
    "C": 1,
    "D": 2,
    "E": 3}


funct = 'band_eye'

df3 = df2[df2['band_eye'] != 'n.a.'] # deleting 19 true n.a. examples from band_eye in both training and test set
X = inp2_cv_rel.merge(df3,on='CID',how='inner')
X2 = X.merge(inp2_tr_rel,on='CID',how='inner')
X3 = inp2_te_rel.merge(df3,on='CID',how='inner')
Y = df3[f'{funct}'].map(band_to_int)

counts = np.bincount(Y)
for value, count in enumerate(counts):
   print(f"Number of {value}: {count}")


Ytrue_trCV =  X2[f'{funct}'].map(band_to_int)
Ytrue_te = X3[f'{funct}'].map(band_to_int)

Y_pred_cv = X2[f'{funct}_cv_pred'].map(band_to_int)
Y_pred_tr = X2[f'{funct}_tr_pred'].map(band_to_int)
Y_pred_te = X3[f'{funct}_te_pred'].map(band_to_int)

rout=2

if rout == 2:
    Ytrue_trCV = Ytrue_trCV - 2
    Ytrue_te = Ytrue_te - 2
    #Y_pred_cv = Y_pred_cv - 2
    #Y_pred_tr = Y_pred_tr - 2 if uncommented then it yields an error "ValueError: 'list' argument must have no negative elements"
    #Y_pred_te = Y_pred_te - 2
    #num_classes = 4



>>> Y=Ytrue_trCV
>>> counts = np.bincount(Y)
... for value, count in enumerate(counts):
...    print(f"Number of {value}: {count}")
... 
Number of 0: 1230
Number of 1: 382
Number of 2: 463
Number of 3: 148


>>> Y=Ytrue_te
>>> counts = np.bincount(Y)
... for value, count in enumerate(counts):
...    print(f"Number of {value}: {count}")
...    
Number of 0: 314
Number of 1: 91
Number of 2: 121
Number of 3: 33


>> Y=Y_pred_cv
>>> counts = np.bincount(Y)
... for value, count in enumerate(counts):
...    print(f"Number of {value}: {count}")
...    
Number of 0: 165
Number of 1: 0
Number of 2: 1798
Number of 3: 148
Number of 4: 67
Number of 5: 45
>>> Y=Y_pred_tr
>>> counts = np.bincount(Y)
... for value, count in enumerate(counts):
...    print(f"Number of {value}: {count}")
... 
Number of 0: 114
Number of 1: 0
Number of 2: 1557
Number of 3: 291
Number of 4: 132
Number of 5: 129
>>> len(Y)
2223
>>> len(Y_pred_cv)
>>> Y=Y_pred_te
>>> counts = np.bincount(Y)
... for value, count in enumerate(counts):
...    print(f"Number of {value}: {count}")
...    
Number of 0: 47
Number of 1: 0
Number of 2: 459
Number of 3: 24
Number of 4: 15
Number of 5: 14
>>> len(Y)
559



Y_pred_cv = X2[f'{funct}_cv_pred'].map(band_to_int2)
Y_pred_tr = X2[f'{funct}_tr_pred'].map(band_to_int2)
Y_pred_te = X3[f'{funct}_te_pred'].map(band_to_int2)

num_classes = 4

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

###################### funct = 'band_eye' for four classes ####################################
Accuracy:     Test=0.6172 | Train=0.7755 | CV=0.5996
Balanced Acc: Test=0.3783 | Train=0.6938 | CV=0.3585
Precision:    Test=0.6597 | Train=0.8839 | CV=0.6083
Recall:       Test=0.3783 | Train=0.6938 | CV=0.3585
Specificity:  Test=0.7906 | Train=0.8806 | CV=0.7881
F1 Score (Macro): Test=0.3898 | Train=0.7309 | CV=0.3685
################ End of band_eye for four classes results ####################




