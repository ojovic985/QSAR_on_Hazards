    #https://stackoverflow.com/questions/43927725/python-hyperparameter-optimization-for-xgbclassifier-using-randomizedsearchcv
    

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
import joblib
from sklearn.model_selection import cross_val_score
import os
import seaborn as sns
from sklearn.model_selection import KFold
import re
import ast
import glob

df = pd.read_csv("EXP_4_CID_Charge_and_NonNa_Padel_Indep_vars_213801_rows_plus_PubchemFingerprinter.csv") # As Model_IV_213801 !!! Important!

testingg=0
if 'CID' in df.columns:
   df['CID']=df['CID'].astype(int)
   CIDs = df['CID']
   testingg=1
   df = df.drop_duplicates(subset=['CID'], keep='first')
   df = df.drop(columns = {'CID'})

if 'standard_smiles' in df.columns:
   df = df.drop(columns = {'standard_smiles'})


Yuk = pd.read_csv("PubChem_213801_frag_free_CID_alligned_unique_rule-equivalent_H-statement_groups.csv")

number_of_classes=2
file_loaded = pd.read_csv('List_of_PubChem_rule-equivalent_H-statement_groups.csv',header=None)

for jun in range(0,len(file_loaded)):
    Name_def = file_loaded.iloc[jun,0]
    funct=f"RESULTS_PubChem_Rule-equivalent_H-statement_groups_Model_V_{Name_def}" #####!!!! Crucial to INPUT before running!!!! # New Directory with all codes, inputs and results
    funct2=f"RESULTS_PubChem_Rule-equivalent_H-statement_groups_Model_V_{Name_def}_All_4_models_merged" #####!!!! Crucial to INPUT before running!!!! # Result statistics part of the file
    funct_pkl = f"RESULTS_PubChem_Rule-equivalent_H-statement_groups_Model_V_{Name_def}_All_4_models_merged.pkl" #####!!!! Crucial to INPUT before running!!!! # Saved model
    
    ############
    target_directory = f"/home/ozren/F_CASS/RESULTS_PubChem_Rule-equivalent_H-statement_groups_Model_I_{Name_def}"
    search_pattern = os.path.join(target_directory,"PLS_RESULTS*")
    matching_files = glob.glob(search_pattern)
    target_file = matching_files[0]
    column_names = []
    
    df1 = pd.read_csv(f'RESULTS_PubChem_Rule-equivalent_H-statement_groups_Model_I_{Name_def}/Cal_X.csv', sep=',')
    df1_val = pd.read_csv(f'RESULTS_PubChem_Rule-equivalent_H-statement_groups_Model_I_{Name_def}/Val_X.csv', sep=',')
    
    with open(target_file,"r") as file:
        for line in file:
            if "Variable Names:" in line:
                match = re.search(r"\[.*]", line)
                if match:
                    column_names = ast.literal_eval(match.group(0))

    if len(column_names) ==len(df1.columns):
        df1.columns = column_names
        df1_val.columns = column_names
    
    target_directory = f"/home/ozren/F_CASS/RESULTS_PubChem_Rule-equivalent_H-statement_groups_Model_II_{Name_def}"
    search_pattern = os.path.join(target_directory,"XGB*")
    matching_files = glob.glob(search_pattern)
    target_file = matching_files[0]
    column_names = []
    
    df2 = pd.read_csv(f'RESULTS_PubChem_Rule-equivalent_H-statement_groups_Model_II_{Name_def}/Cal_X.csv', sep=',')
    df2_val = pd.read_csv(f'RESULTS_PubChem_Rule-equivalent_H-statement_groups_Model_II_{Name_def}/Val_X.csv', sep=',')
    
    with open(target_file,"r") as file:
        for line in file:
            if "Variable Names:" in line:
                match = re.search(r"\[.*]", line)
                if match:
                    column_names = ast.literal_eval(match.group(0))

    if len(column_names) ==len(df2.columns):
        df2.columns = column_names
        df2_val.columns = column_names
    

    target_directory = f"/home/ozren/F_CASS/RESULTS_PubChem_Rule-equivalent_H-statement_groups_Model_III_{Name_def}"
    search_pattern = os.path.join(target_directory,"XGB*")
    matching_files = glob.glob(search_pattern)
    target_file = matching_files[0]
    column_names = []
    
    df3 = pd.read_csv(f'RESULTS_PubChem_Rule-equivalent_H-statement_groups_Model_III_{Name_def}/Cal_X.csv', sep=',')
    df3_val = pd.read_csv(f'RESULTS_PubChem_Rule-equivalent_H-statement_groups_Model_III_{Name_def}/Val_X.csv', sep=',')
    
    with open(target_file,"r") as file:
        for line in file:
            if "Variable Names:" in line:
                match = re.search(r"\[.*]", line)
                if match:
                    column_names = ast.literal_eval(match.group(0))

    if len(column_names) ==len(df3.columns):
        df3.columns = column_names
        df3_val.columns = column_names

    target_directory = f"/home/ozren/F_CASS/RESULTS_PubChem_Rule-equivalent_H-statement_groups_Model_IV_{Name_def}"
    search_pattern = os.path.join(target_directory,"XGB*")
    matching_files = glob.glob(search_pattern)
    target_file = matching_files[0]
    column_names = []
    
    df4 = pd.read_csv(f'RESULTS_PubChem_Rule-equivalent_H-statement_groups_Model_IV_{Name_def}/Cal_X.csv', sep=',')
    df4_val = pd.read_csv(f'RESULTS_PubChem_Rule-equivalent_H-statement_groups_Model_IV_{Name_def}/Val_X.csv', sep=',')
    
    with open(target_file,"r") as file:
        for line in file:
            if "Variable Names:" in line:
                match = re.search(r"\[.*]", line)
                if match:
                    column_names = ast.literal_eval(match.group(0))

    if len(column_names) ==len(df4.columns):
        df4.columns = column_names
        df4_val.columns = column_names


    dfs = [df1, df2, df3, df4]
    cleaned_dfs = []
    seen_columns = set()

    for i, df in enumerate(dfs):
        if i == 0:
            # Keep the first dataframe exactly as it is
            cleaned_dfs.append(df)
            seen_columns.update(df.columns)
        else:
            cols_to_keep = [col for col in df.columns if col not in seen_columns]        
            # Subset the dataframe to only unique columns
            cleaned_dfs.append(df[cols_to_keep])
            seen_columns.update(cols_to_keep)

    # Concatenate horizontally since rows are perfectly aligned
    X4 = pd.concat(cleaned_dfs, axis=1)

    dfs_val = [df1_val, df2_val, df3_val, df4_val]

    cleaned_dfs_val = []
    seen_columns = set()

    for i, df in enumerate(dfs_val):
        if i == 0:
            # Keep the first dataframe exactly as it is
            cleaned_dfs_val.append(df)
            seen_columns.update(df.columns)
        else:
            cols_to_keep = [col for col in df.columns if col not in seen_columns]        
            # Subset the dataframe to only unique columns
            cleaned_dfs_val.append(df[cols_to_keep])
            seen_columns.update(cols_to_keep)

    # Concatenate horizontally since rows are perfectly aligned
    X3 = pd.concat(cleaned_dfs_val, axis=1)

    Y = Yuk[[Name_def]]
    df_Y_float32 = Y.astype('float32')
    Y = df_Y_float32.values
    y_label=Y
    print(X4.shape)
    
    def tr_te_seq_split_2(y,fold,position): # Changed! before was tr_te_seq_split(X,y,fold,position)
      #Xtrain=X[X.index % fold != position] REMOVED
      ytrain = np.delete(y, np.arange(position, y.size, fold))
      #Xtest=X.iloc[position::fold, :] REMOVED
      ytest=y[position::fold]
      return ytrain, ytest # Before was Xtrain, ytrain, Xtest, ytest
    
    
    def st_scaler_pd(Xtrain,Xtest): 
      sc = StandardScaler()
      sc.fit(Xtrain)
      Xcal=pd.DataFrame(sc.transform(Xtrain))
      Xval=pd.DataFrame(sc.transform(Xtest))
      return Xcal,Xval
    
    
    import numpy as np
    from scipy.spatial.distance import cdist
    from sklearn.neighbors import NearestNeighbors
    
    def sahigara_ad(X4r, X3r):
        n = X4r.shape[0]
        k = int(np.sqrt(n))    
        # 1. Use NearestNeighbors instead of cdist (Memory efficient)
        # n_jobs=-1 uses all 20 of your CPU cores
        nn = NearestNeighbors(n_neighbors=k+1, metric='euclidean', n_jobs=-1)
        nn.fit(X4r)    
        # distances shape: (n, k+1). First column is always 0 (distance to self)
        distances, _ = nn.kneighbors(X4r)
        Dk = distances[:, 1:] # Drop the 0 distance (distance to self)    
        # 2. Local density
        di = Dk.mean(axis=1)    
        # 3. Reference cutoff
        Q1, Q3 = np.quantile(di, [0.25, 0.75])
        d_ref = Q3 + 1.5 * (Q3 - Q1)    
        # 4. Local thresholds (Vectorized version)
        # Mask values above d_ref and calculate mean per row
        masked_Dk = np.where(Dk <= d_ref, Dk, np.nan)
        t_i = np.nanmean(masked_Dk, axis=1)    
        valid = ~np.isnan(t_i)
        X4r_valid = X4r[valid]
        t_i_valid = t_i[valid]    
        eps = 1e-12
        t_i_valid = np.maximum(t_i_valid, eps)    
        # 5. Test distances (Batching X3r to avoid memory issues)
        # We find the distance to the single nearest neighbor in X4r_valid
        nn_test = NearestNeighbors(n_neighbors=1, metric='euclidean', n_jobs=-1)
        nn_test.fit(X4r_valid)    
        # dist_to_nearest is the numerator, we need to compare vs t_i_valid
        # Note: Sahigara AD usually compares X3 to the whole distribution.
        # To keep your logic exactly the same without the memory crash:
        X3r_D_min, _ = nn_test.kneighbors(X3r)
        X3r_D_min = X3r_D_min.flatten()    
        # For the full APD logic (is it close to ANY valid point's threshold):
        # This part is still tricky with 200k. A safe "Nearest" approximation:
        dist_test, indices = nn_test.kneighbors(X3r)
        indices = indices.flatten()
        dist_test = dist_test.flatten()    
        # Check if distance to nearest neighbor is <= its specific threshold
        X3r_APD = dist_test <= t_i_valid[indices]
        AD_score = dist_test / t_i_valid[indices]    
        return X3r_APD, AD_score, X3r_APD.mean()
    
    #seq_pos_sel=[] # Optimized on prior runs (from Model 4 on Flammable Liquids set to default 1)
    #for i in range(5):
    #   X4,y_label4,X3,y3=tr_te_seq_split(XX,y_label,fold=5,position=i)
    #   X4r,X3r= st_scaler_pd(X4,X3)
    #   La_vec, La_prob, La_mean = sahigara_ad(X4r, X3r)
    #   seq_pos_sel=np.append(seq_pos_sel,La_mean)
    #Optimized on prior runs (from Model 4 on Flammable Liquids set to default 1)
    #### End of preliminary "optimal" Applicability-domain train-test split selection #### 
    
    optimal_AD_test_split = 1 ## Optimized on prior runs
    y_label4,y3=tr_te_seq_split_2(y_label,fold=5,position=optimal_AD_test_split) # Before was X4,y_label4,X3,y3=tr_te_seq_split(X,y_label,fold=5,position=optimal_AD_test_split)
    if testingg==1:
        CIDs_tr,CIDs_test = tr_te_seq_split2(CIDs,fold=5,position=optimal_AD_test_split)    
    
    X4r,X3r= st_scaler_pd(X4,X3)
    
    gbm = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="auc",
        tree_method='hist',  # CRITICAL for 200k samples
        n_jobs=-1,           # Uses all 20 cores for training each tree
        device="cpu")         
    
    n_estimators = [10,50] # [5,20,50,100,200,400,1000] Number of gradient boosted trees.
    learning_rate = [0.05,0.1,0.2] # Boosting learning rate (xgb’s “eta”)
    max_depth = [3,4,5,6,7] # Maximum tree depth for base learners.
    min_child_weight = [1.0, 1.2] # Minimum sum of instance weight(hessian) needed in a child.
    colsample_bytree = [1.0] # Subsample ratio of columns when constructing each tree.
    gamma = [0, 0.5, 1.0,2.0,10.0] # Minimum loss reduction required to make a further partition on a leaf node of the tree.
    
    random_grid = {'n_estimators': n_estimators,
    'learning_rate': learning_rate,
    'max_depth': max_depth,
    'min_child_weight': min_child_weight,
    'colsample_bytree': colsample_bytree,
    'gamma': gamma}
    
    gbm_random = RandomizedSearchCV(
        estimator = gbm,
        param_distributions = random_grid,
        n_iter = 50,         # Reduced from 100 to start; 100 * 5 folds is 500 trainings!
        cv = 5, 
        scoring = "roc_auc",
        verbose = 3, 
        random_state = 3, 
        n_jobs = 1           # Let XGBoost (n_jobs=-1 above) handle the parallel work
    )
    
    gbm_random.fit(X4r,y_label4)
    
    n_estimators=gbm_random.best_params_['n_estimators']
    learning_rate=gbm_random.best_params_['learning_rate']
    min_child_weight= gbm_random.best_params_['min_child_weight']
    colsample_bytree=gbm_random.best_params_['colsample_bytree']
    max_depth=gbm_random.best_params_['max_depth']
    gamma=gbm_random.best_params_['gamma']
    
    gbm = xgb.XGBClassifier(n_estimators = n_estimators, learning_rate=learning_rate, min_child_weight=min_child_weight, colsample_bytree=colsample_bytree, max_depth=max_depth, gamma=gamma, random_state = 35, objective="binary:logistic",eval_metric="auc")
    gbm.fit(X4r,y_label4)
    prediction_train_gbm = gbm.predict(X4r)
    
    arglength=X4r.shape[1]
    
    import pandas as pd
    import numpy as np
    
    # 1. Get feature importance and sort
    # (Using your gbm model trained on best_params_)
    fe = gbm.feature_importances_
    # Get indices of features sorted by importance (descending)
    sorted_idx = np.argsort(fe)[::-1]
    
    # 2. Pre-calculate the correlation matrix for the top features
    # Limits the scope to the top 100 or 'arglength' to save RAM
    top_n = min(100, len(sorted_idx)) 
    top_indices = sorted_idx[:top_n]
    X_top = X4r.iloc[:, top_indices]
    corr_matrix = X_top.corr().abs()
    
    # 3. Iterative selection: keep feature only if it's not redundant
    selected_indices = []
    selected_original_indices = []
    
    for i, col_i in enumerate(corr_matrix.columns):
        is_redundant = False
        for col_j in selected_indices:
            if corr_matrix.loc[col_i, col_j] >= 0.9:
                is_redundant = True
                break    
        if not is_redundant:
            selected_indices.append(col_i)
            selected_original_indices.append(top_indices[i])
    
    int_array = np.array(selected_original_indices)
    int_array = np.array(selected_original_indices).astype(int)
    VALsel = X4.columns[int_array].tolist()
    
    
    base_params = gbm_random.best_params_
    base_params.update({'tree_method': 'hist', 'n_jobs': -1})
    
    base_params
    brojac = 2
    AUROC_CV1 = []
    varnumthreshold = 30
    
    
    
    # We use the sorted int_array we created in the previous step
    while brojac < len(int_array):
        brojac += 1
        current_features = int_array[0:brojac]
        K = X4r.iloc[:, current_features]    
        # 1. Use cross_val_score instead of manual for-loop
        # This is much faster and cleaner
        model = xgb.XGBClassifier(**base_params)
        scores = cross_val_score(model, K, y_label4, cv=5, scoring='roc_auc', n_jobs=1)
        current_mean_auc = scores.mean()
        AUROC_CV1.append(current_mean_auc)    
        print(f"Features: {brojac} | AUC: {current_mean_auc:.4f}")    
        # 2. Stop condition logic
        if brojac > varnumthreshold:
            # If the AUC decreases or stops improving significantly, break
            if AUROC_CV1[-1] < AUROC_CV1[-2]:
                print("Stopping: Performance started decreasing.")
                break
    
    
    optimal_idx = np.argmax(AUROC_CV1)
    nValsel = optimal_idx + 3 # +3 because we started brojac at 3
    Bvar = int_array[0:nValsel]
    
    
    
    # --- 1. Optimal Fe
    optimal_idx = np.argmax(AUROC_CV1)
    nValsel = optimal_idx + 3 # +3 because we started brojac at 3
    Bvar = int_array[0:nValsel]
    #Feature Extraction (Mapped from Prior Code) ---
    AUROC_CV1 = np.array(AUROC_CV1)
    # Filter out zeros to avoid argmax issues if the loop stopped early
    AUROC_CV1p = AUROC_CV1[AUROC_CV1 != 0]
    
    # nValsel calculation based on your original logic (+3 offset)
    nValsel = 3 + np.argmax(AUROC_CV1p)
    Bvar = int_array[0:nValsel]
    
    # Select final optimized datasets
    Xcal = X4r.iloc[:, Bvar]
    Xval = X3r.iloc[:, Bvar]
    
    # Display results for confirmation
    print(f"Optimal Variables Found: {nValsel}")
    print(f"Top Features: {X4.columns[Bvar].tolist()}")
    
    final_feature_names=X4.columns[Bvar].tolist()
    
    # --- 2. Final Refined Grid Search (Your 'aa, bb, cc' Logic) ---
    # Extract best params from your most recent Search/Fit to seed the final tune
    a = n_estimators      # Number of trees (aa)
    b = max_depth         # Tree depth (cc)
    c = learning_rate    # Learning rate (bb)
    d = gamma             # Minimum loss reduction
    e = min_child_weight  # Hessian weight
    
    # Map your Prior Code ranges into the final param_grid
    n2_estimators = np.array([0.5*a, a, 2*a, 5*a]).astype(int)
    max_depth2 = [b, b+1, b+2] if b > 2 else [b, b+1]
    learning_rate2 = [0.6*c, c, 1.3*c]
    gamma2 = [0, 0.5, 1] if d == 0 else [0.5*d, d, 3*d]
    min_child_weight2 = [1*e, 2*e]
    
    param_grid_final = {
        'n_estimators': n2_estimators,
        'learning_rate': learning_rate2,
        'max_depth': max_depth2,
        'gamma': gamma2,
        'min_child_weight': min_child_weight2,
        'tree_method': ['hist'], # CRITICAL: Optimized for 200k rows
        'n_jobs': [-1]           # Uses all 20 CPU cores
    }
    
    # Final Grid Search execution
    gbm = xgb.XGBClassifier(objective="binary:logistic", eval_metric="auc")
    gbm_grid_final = GridSearchCV(
        estimator=gbm, 
        param_grid=param_grid_final, 
        verbose=3, 
        n_jobs=1, # GridSearchCV waits; XGBoost (n_jobs=-1) does the heavy lifting
        scoring="roc_auc",
        cv=5
    )
    
    print("Starting final model optimization on Xcal...")
    gbm_grid_final.fit(Xcal, y_label4)
    
    # --- 3. Final Model Construction & Save ---
    # Extract best parameters from the final search
    best_params = gbm_grid_final.best_params_
    
    gbm_final = xgb.XGBClassifier(
        n_estimators=best_params['n_estimators'],
        learning_rate=best_params['learning_rate'],
        max_depth=best_params['max_depth'],
        gamma=best_params['gamma'],
        min_child_weight=best_params['min_child_weight'],
        colsample_bytree=colsample_bytree,
        random_state=35,
        objective="binary:logistic",
        eval_metric="auc",
        tree_method='hist',
        n_jobs=-1
    )
    
    # Fit the final model on the calibration set
    gbm_final.fit(Xcal, y_label4)
    gbm = gbm_final
    gbm.fit(Xcal, y_label4)
    
    Importan = gbm.feature_importances_
    importance_df = pd.DataFrame({'Feature': final_feature_names, 'Importance': Importan}).sort_values(by='Importance',ascending = False)
    
    # New solution
    
    
    # 1. Create the results directory
    os.makedirs(f"{funct}", exist_ok=True)
    
    joblib.dump(gbm,f"{funct}/{funct_pkl}") 
    
    gbm = joblib.load(f"{funct}/{funct_pkl}") 
    print("Workflow complete. Final model saved.")
    
    
    ##################################################### CRUCIAL NOT TO MIX WITH OTHER MODELS ###############
    
    # Applicability Domain Filtering
    La_vec, La_prob, La_mean = sahigara_ad(Xcal, Xval)
    Xval_2 = Xval[La_vec]
    if testingg==1:
        CIDs_test_2 = CIDs_test[La_vec]
    
    y5 = y3[La_vec].reshape(-1) # Flatten early
    y3 = y3.reshape(-1)
    
    # Optimized Predictions using 'hist' method inherited from gbm
    prediction_train_gbm = gbm.predict(Xcal)
    prediction_test_gbm = gbm.predict(Xval)
    prediction_test_gbm_2 = gbm.predict(Xval_2)
    
    prediction_train_gbm_prob = gbm.predict_proba(Xcal)
    prediction_test_gbm_prob = gbm.predict_proba(Xval)
    prediction_test_gbm_prob_2 = gbm.predict_proba(Xval_2)
    
    
    
    
    
    from sklearn.model_selection import KFold
    
    kfold = 10
    Y_pred_uk_gbm = np.empty(len(y_label4))
    Y_pred_proba_uk_gbm = np.empty([len(y_label4), 2])
    cv_scores = []
    
    # Sequential K-Fold (Optimized)
    kf = KFold(n_splits=kfold, shuffle=False) # shuffle = True for ozone destroyers, otherwise it should be shuffle = False 
    for train_idx, test_idx in kf.split(Xcal):
        X_tr, X_te = Xcal.iloc[train_idx], Xcal.iloc[test_idx]
        y_tr, y_te = y_label4[train_idx], y_label4[test_idx]    
        gbm.fit(X_tr, y_tr)    
        Y_pred_uk_gbm[test_idx] = gbm.predict(X_te)
        Y_pred_proba_uk_gbm[test_idx] = gbm.predict_proba(X_te)    
        # Calculate accuracy for this fold
        fold_acc = np.mean(Y_pred_uk_gbm[test_idx] == y_te.flatten())
        cv_scores.append(fold_acc)
    
    PCC_CV_gbm = np.mean(cv_scores)
    
    # Block-wise CV (Simplified)
    # Using KFold with shuffle=False effectively handles your Block-wise logic
    # since it takes contiguous blocks of data.
    
    
    
    
    
    
    import numpy as np
    from sklearn.model_selection import RepeatedStratifiedKFold
    from sklearn.base import clone
    
    # =====================================================================
    # --- MULTICLASS MONDRIAN CROSS-CONFORMAL PREDICTION ------------------
    # --- 10 repetitions × 5 folds
    # =====================================================================
    
    print("\n" + "-" * 70)
    print("Initializing TWOclass Mondrian Cross-Conformal Predictor") # TWO-class 
    print("10 repetitions × 5-fold cross-conformal calibration")
    print("-" * 70)
    
    # ---------------------------------------------------------------------
    # Configuration
    # ---------------------------------------------------------------------
    
    epsilon = 0.20                  # Significance level
                                    # 0.20 = nominal 80% confidence level
    number_of_classes = 2 # TWO-class 
    num_classes = number_of_classes
    n_splits = 5
    n_repeats = 10
    total_folds = n_splits * n_repeats
    
    # ---------------------------------------------------------------------
    # Dimensions
    # ---------------------------------------------------------------------
    
    X_train=Xcal
    X_test = Xval
    X_test2 = Xval_2
    
    n_train = X_train.shape[0]
    n_test = X_test.shape[0]
    n_test2 = X_test2.shape[0]
    base_gbm_model = gbm
    
    # ---------------------------------------------------------------------
    # Accumulators for cross-conformal p-values
    #
    # Each external test observation receives one p-value vector from
    # every one of the 50 proper-training/calibration folds.
    #
    # These fold-level p-values are subsequently averaged.
    # ---------------------------------------------------------------------
    
    p_vals_cv_accum = np.zeros((n_train, num_classes), dtype=float) ###!###
    
    p_vals_test_accum = np.zeros((n_test, num_classes), dtype=float)
    p_vals_test2_accum = np.zeros((n_test2, num_classes), dtype=float)
    
    # Number of valid predictions contributing to each accumulator
    test_prediction_count = 0
    test2_prediction_count = 0
    
    # =====================================================================
    # --- MONDRIAN P-VALUE CALCULATION -----------------------------------
    # =====================================================================
    
    def calculate_multiclass_p_values_vectorized(y_probs, cal_buckets):
        """
        Calculate class-specific Mondrian conformal p-values.
        For each class c:
            p_c(x) =
                [1 + number of calibration probabilities <= p_c(x)]
                -------------------------------------------------
                        [1 + number of calibration observations]
        The '+1' correction corresponds to including the test observation
        in the ranked calibration set.
        Parameters
        ----------
        y_probs : ndarray, shape (n_samples, n_classes)
            Predicted class probabilities for new observations.
        cal_buckets : dict
            cal_buckets[c] contains the sorted calibration probabilities
            for class c, using only calibration observations whose TRUE
            class is c.
        Returns
        -------
        p_values_matrix : ndarray, shape (n_samples, n_classes)
            Mondrian class-specific conformal p-values.
        """
        n_samples, n_classes = y_probs.shape
        p_values_matrix = np.zeros(
            (n_samples, n_classes),
            dtype=float
        )
        for c in range(n_classes):
            bucket = cal_buckets[c]
            # No calibration observations for this class
            if len(bucket) == 0:
                p_values_matrix[:, c] = 0.0
                continue
            # Number of calibration probabilities <= test probability
            counts = np.searchsorted(
                bucket,
                y_probs[:, c],
                side="right"
            )
            # Finite-sample conformal correction
            p_values_matrix[:, c] = (
                counts + 1.0
            ) / (
                len(bucket) + 1.0
            )
        return p_values_matrix
    
    # =====================================================================
    # --- REPEATED CROSS-CONFORMAL CALIBRATION ----------------------------
    # =====================================================================
    
    rskf = RepeatedStratifiedKFold(
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_state=42
    )
    
    y_train_flat = np.asarray(y_label4).flatten() # Prevent dataframe/series
    
    print(
        f"Executing {total_folds} proper-training/calibration folds "
        f"({n_repeats} repetitions × {n_splits} folds)..."
    )
    
    for fold_idx, (train_idx, calib_idx) in enumerate(
            rskf.split(X_train, y_train_flat),
            start=1
        ):
        # ================================================================
        # 1. Proper training set
        # ================================================================
        X_proper_train = X_train.iloc[train_idx]
        y_proper_train = y_train_flat[train_idx]
        # ================================================================
        # 2. Calibration set
        # ================================================================
        X_calib = X_train.iloc[calib_idx]
        y_calib = y_train_flat[calib_idx]
        # ================================================================
        # 3. Fit model ONLY on proper training observations
        # ================================================================
        fold_model = clone(base_gbm_model)
        fold_model.fit(
            X_proper_train,
            y_proper_train
        )
        # ================================================================
        # 4. Generate probabilities for the calibration set
        #
        # IMPORTANT:
        # These observations are NOT used to fit fold_model.
        # ================================================================
        calib_probs = fold_model.predict_proba(X_calib)
        # ================================================================
        # 5. Construct Mondrian calibration buckets
        #
        # For each class c, only observations whose TRUE class is c
        # contribute to the calibration distribution.
        # ================================================================
        fold_cal_buckets = {}
        for c in range(num_classes):
            class_mask = (y_calib == c)
            fold_cal_buckets[c] = np.sort(
                calib_probs[class_mask, c]
            )
        # [ADDED] Step 2 & 3: Compute and Accumulate Out-of-Fold CV P-Values
        # Compute conformal p-values for the calibration holdout partition itself
        fold_p_vals_cv = calculate_multiclass_p_values_vectorized(calib_probs, fold_cal_buckets)
        p_vals_cv_accum[calib_idx, :] += fold_p_vals_cv
        # ================================================================
        # 6. Predict external test set 1
        # ================================================================    
        test_probs = fold_model.predict_proba(X_test)
        fold_p_vals_test = calculate_multiclass_p_values_vectorized(
            test_probs,
            fold_cal_buckets
        )
        p_vals_test_accum += fold_p_vals_test
        # ================================================================
        # 7. Predict external test set 2
        # ================================================================
        test2_probs = fold_model.predict_proba(X_test2)
        fold_p_vals_test2 = calculate_multiclass_p_values_vectorized(
            test2_probs,
            fold_cal_buckets
        )
        p_vals_test2_accum += fold_p_vals_test2
        test_prediction_count += 1
        test2_prediction_count += 1
        # ================================================================
        # Progress information
        # ================================================================
        if fold_idx % n_splits == 0:
            completed_repeat = fold_idx // n_splits
            print(
                f"  Completed repetition "
                f"{completed_repeat}/{n_repeats} "
                f"({fold_idx}/{total_folds} folds)"
            )
    
    # =====================================================================
    # --- CROSS-CONFORMAL P-VALUE AGGREGATION -----------------------------
    # =====================================================================
    
    p_vals_cv = p_vals_cv_accum / float(n_repeats)
    
    p_vals_test = (
        p_vals_test_accum /
        float(test_prediction_count)
    )
    
    p_vals_test2 = (
        p_vals_test2_accum /
        float(test2_prediction_count)
    )
    
    
    # =====================================================================
    # --- FORM MULTICLASS PREDICTION SETS --------------------------------
    # =====================================================================
    
    cp_sets_cv = (p_vals_cv >= epsilon).astype(int)
    
    cp_sets_test = (
        p_vals_test >= epsilon
    ).astype(int)
    
    cp_sets_test2 = (
        p_vals_test2 >= epsilon
    ).astype(int)
    
    # =====================================================================
    # --- CONFORMAL EVALUATION -------------------------------------------
    # =====================================================================
    def evaluate_conformal_metrics(y_true, cp_sets, num_classes):
        """
        Evaluate multiclass Mondrian conformal prediction.
        Metrics
        -------
        overall_coverage
            Fraction of prediction sets containing the true class.
        class_coverage
            Coverage calculated separately for every true class.
        efficiency
            Fraction of prediction sets containing exactly one class.
        empty_fraction
            Fraction of prediction sets containing no classes.
        multi_fraction
            Fraction of prediction sets containing >1 class.
        mean_set_size
            Mean number of classes in the prediction set.
        """
        y_true = np.asarray(y_true, dtype=int).flatten()
        n_samples = len(y_true)
        # Number of classes assigned to each observation
        set_sizes = np.sum(cp_sets, axis=1)
        # ---------------------------------------------------------------
        # Overall coverage
        # ---------------------------------------------------------------
        contains_true_class = (
            cp_sets[
                np.arange(n_samples),
                y_true
            ]
        )
        overall_coverage = np.mean(
            contains_true_class
        )
        # ---------------------------------------------------------------
        # Class-specific coverage
        # ---------------------------------------------------------------
        class_coverage = {}
        for c in range(num_classes):
            class_mask = (y_true == c)
            if np.sum(class_mask) == 0:
                class_coverage[c] = np.nan
            else:
                class_coverage[c] = np.mean(
                    cp_sets[class_mask, c]
                )
        # ---------------------------------------------------------------
        # Prediction-set structure
        # ---------------------------------------------------------------
        efficiency = np.mean(
            set_sizes == 1
        )
        empty_fraction = np.mean(
            set_sizes == 0
        )
        multi_fraction = np.mean(
            set_sizes > 1
        )
        mean_set_size = np.mean(
            set_sizes
        )
        return {
            "overall_coverage": overall_coverage,
            "class_coverage": class_coverage,
            "efficiency": efficiency,
            "empty_fraction": empty_fraction,
            "multi_fraction": multi_fraction,
            "mean_set_size": mean_set_size,
            "sizes": set_sizes
        }
    
    
    # =====================================================================
    # --- FINAL EVALUATION ------------------------------------------------
    # =====================================================================
    
    print("\nComputing final cross-conformal metrics...")
    
    cp_metrics_cv = evaluate_conformal_metrics(y_train_flat, cp_sets_cv, num_classes)
    
    cp_metrics_test = evaluate_conformal_metrics(
        y3,
        cp_sets_test,
        num_classes
    )
    
    cp_metrics_test2 = evaluate_conformal_metrics(
        y5,
        cp_sets_test2,
        num_classes
    )
    
    
    # =====================================================================
    # --- RESULTS ---------------------------------------------------------
    # =====================================================================
    
    def print_conformal_results(
        name,
        metrics,
        epsilon,
        num_classes
    ):
        print("\n" + "=" * 70)
        print(name)
        print("=" * 70)
        print(
            f"Overall Validity          : "
            f"{metrics['overall_coverage']:.4f}"
        )
        print(
            f"Nominal Target Validity   : "
            f"{1 - epsilon:.4f}"
        )
        print(
            f"Validity Gap              : "
            f"{metrics['overall_coverage'] - (1 - epsilon):+.4f}"
        )
        print(
            f"Efficiency (|set| = 1)    : "
            f"{metrics['efficiency']:.4f}"
        )
        print(
            f"Multi-label (|set| > 1)   : "
            f"{metrics['multi_fraction']:.4f}"
        )
        print(
            f"Empty (|set| = 0)         : "
            f"{metrics['empty_fraction']:.4f}"
        )
        print(
            f"Mean Prediction Set Size : "
            f"{metrics['mean_set_size']:.4f}"
        )
        print("\nClass-specific Validity:")
        for c in range(num_classes):
            coverage = metrics["class_coverage"][c]
            if np.isnan(coverage):
                print(f"  Class {c}: NA")
            else:
                print(f"  Class {c}: {coverage:.4f}")
    
    
    print_conformal_results(
        "Cross-validation CAL SET",
        cp_metrics_cv,
        epsilon,
        num_classes
    )
    
    print_conformal_results(
        "EXTERNAL TEST SET 1",
        cp_metrics_test,
        epsilon,
        num_classes
    )
    
    print_conformal_results(
        "EXTERNAL TEST SET 2",
        cp_metrics_test2,
        epsilon,
        num_classes
    )
    
    print("\n" + "=" * 70)
    print("Multiclass Mondrian cross-conformal prediction complete.")
    print("=" * 70)
    
    #### Comment the term "coverage" for two-classes Mondrian CP is actually "VALIDITY" - but no need to change that term in the coding part - only in the final printing and output
    
    
    
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from scipy.stats import chisquare
    
    def calculate_metrics_vectorized(y_true, y_probs, thresholds):
        """Calculates all metrics for a range of thresholds using vectorization."""
        y_true = y_true.flatten()
        # Broadcase comparison: (n_thresholds, 1) vs (1, n_samples) -> (n_thresholds, n_samples)
        preds = y_probs[:, 1][None, :] > thresholds[:, None]    
        tp = np.logical_and(preds == 1, y_true == 1).sum(axis=1)
        tn = np.logical_and(preds == 0, y_true == 0).sum(axis=1)
        fp = np.logical_and(preds == 1, y_true == 0).sum(axis=1)
        fn = np.logical_and(preds == 0, y_true == 1).sum(axis=1)    
        # Avoid division by zero
        precision = np.divide(tp, (tp + fp), out=np.zeros_like(tp, dtype=float), where=(tp + fp) != 0)
        recall = np.divide(tp, (tp + fn), out=np.zeros_like(tp, dtype=float), where=(tp + fn) != 0)
        specificity = np.divide(tn, (tn + fp), out=np.zeros_like(tn, dtype=float), where=(tn + fp) != 0)
        accuracy = (tp + tn) / len(y_true)
        f1 = np.divide(2 * tp, (2 * tp + fp + fn), out=np.zeros_like(tp, dtype=float), where=(2 * tp + fp + fn) != 0)
        bal_acc = 0.5 * (recall + specificity)    
        return tp, tn, fp, fn, precision, recall, specificity, accuracy, f1, bal_acc
    
    # 1. Setup Thresholds
    num_steps = 400
    threshold_range = np.linspace(0.001, 1.001, num_steps)
    
    # 2. Run vectorized search on CV results
    tp_ar, tn_ar, fp_ar, fn_ar, prec_ar, rec_ar, spec_ar, acc_ar, f1_ar, ba_ar = \
        calculate_metrics_vectorized(y_label4, Y_pred_proba_uk_gbm, threshold_range)
    
    # 3. Find Optimal Threshold (based on F1)
    idx = np.argmax(f1_ar)
    threshold = threshold_range[idx]
    
    # Final CV Metrics
    F1_CV, BalAcc_CV, precision_CV, recall_CV, specificity_CV, accuracy_CV = f1_ar[idx], ba_ar[idx], prec_ar[idx], rec_ar[idx], spec_ar[idx], acc_ar[idx]
    TP_CV, TN_CV, FP_CV, FN_CV = tp_ar[idx], tn_ar[idx], fp_ar[idx], fn_ar[idx]
    
    # 4. Apply Best Threshold to other sets (Train, Test, AD-Test)
    def get_final_metrics(y_true, y_probs, thresh):
        y_true = y_true.flatten()
        preds = (y_probs[:, 1] > thresh).astype(int)
        tp = np.sum((preds == 1) & (y_true == 1))
        tn = np.sum((preds == 0) & (y_true == 0))
        fp = np.sum((preds == 1) & (y_true == 0))
        fn = np.sum((preds == 0) & (y_true == 1))    
        metrics = {
            'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn,
            'ba': 0.5 * ((tp/(tp+fn)) + (tn/(tn+fp))),
            'pr': tp/(tp+fp) if (tp+fp) != 0 else 0,
            're': tp/(tp+fn),
            'sp': tn/(tn+fp),
            'acc': (tp+tn)/len(y_true),
            'f1': 2*tp/(2*tp+fp+fn) if (2*tp+fp+fn) !=0 else 0
        }
        return metrics
    
    m_tr = get_final_metrics(y_label4, prediction_train_gbm_prob, threshold)
    m_te = get_final_metrics(y3, prediction_test_gbm_prob, threshold)
    m_te2 = get_final_metrics(y5, prediction_test_gbm_prob_2, threshold)
    
    # 5. ROC-AUC and Chi-Square
    AUROC_CV = roc_auc_score(y_label4, Y_pred_proba_uk_gbm[:, 1])
    AUROC_TR = roc_auc_score(y_label4, prediction_train_gbm_prob[:, 1])
    AUROC_TEST = roc_auc_score(y3, prediction_test_gbm_prob[:, 1])
    AUROC_TEST_2 = roc_auc_score(y5, prediction_test_gbm_prob_2[:, 1])
    
    # Chi-Square Calculation Helper
    def calc_chi(tp, tn, total, thresh):
        f_obs = [tp + tn, total - (tp + tn)]
        f_exp = [round(total * (1 - thresh)), round(total * thresh)]
        return chisquare(f_obs=f_obs, f_exp=f_exp)
    
    CHI_TR = calc_chi(m_tr['tp'], m_tr['tn'], len(y_label4), threshold)
    CHI_TEST = calc_chi(m_te['tp'], m_te['tn'], len(y3), threshold)
    CHI_TEST_2 = calc_chi(m_te2['tp'], m_te2['tn'], len(y5), threshold)
    CHI_CV = calc_chi(TP_CV, TN_CV, len(y_label4), threshold)
    
    
    
    from sklearn.model_selection import KFold
    
    kfold_stab = 30
    # Pre-allocate using NumPy for speed over Pandas DataFrames
    Pd_sum_feat_imp = np.zeros((kfold_stab, Xcal.shape[1]))
    y_test_flat = y3.flatten()
    Bias_Y_test = np.zeros((len(y_test_flat), kfold_stab))
    
    kf_stab = KFold(n_splits=kfold_stab, shuffle=False)
    
    print(f"Starting Stability Analysis ({kfold_stab} models)...")
    for i, (train_idx, test_idx) in enumerate(kf_stab.split(Xcal)):
        # Train using the best params found earlier
        gbm.fit(Xcal.iloc[train_idx], y_label4[train_idx])    
        Pd_sum_feat_imp[i, :] = np.abs(gbm.feature_importances_)
        Bias_Y_test[:, i] = gbm.predict_proba(Xval)[:, 1]
        if (i+1) % 5 == 0: print(f"Completed {i+1}/{kfold_stab} folds...")
    
    # --- Vectorized Stability Metrics ---
    # Calculate across the 30-run axis (axis=0)
    var_std = np.std(Pd_sum_feat_imp, axis=0)
    var_mean = np.mean(Pd_sum_feat_imp, axis=0)
    # Handle potential divide by zero if a feature is always 0
    var_stab = np.divide(var_mean, var_std, out=np.zeros_like(var_mean), where=var_std != 0)
    
    # Vectorized Bias (Mean Prediction across 30 runs)
    Bias = np.mean(Bias_Y_test, axis=1)
    
    final_threshold = threshold
    mean_bias = np.mean(Bias)
    median_bias = np.median(Bias)
    var_stab2 = np.zeros_like(var_stab)
    
    exec(open("New_code_OUTPUT_of_FSLCorTI_XGB_classification_code5_plus_Logistic_PLS_2_updated_17_08_26.py").read())
    
    from contextlib import redirect_stdout
    
    with open (f"{funct}/XGB_{funct2}.txt", "w") as f:  
        with redirect_stdout(f):
            exec(open("New_code_OUTPUT_of_FSLCorTI_XGB_classification_code5_plus_Logistic_PLS_2_updated_17_08_26.py").read())
            
    
    ###########################
    
    # 5. Export Feature Labels and Mappings
    # Use the final_feature_names we defined in the previous step
    labels_df = pd.DataFrame({
        'Position': Bvar,
        'Feature_Name': final_feature_names
    })
    labels_df.to_csv(f"{funct}/Labels.csv", index=False) 
    
    import matplotlib.pyplot as plt
    
    # 1. Load the mapped feature labels directly from your disk export
    labels_csv_path = f"{funct}/Labels.csv"
    
    if os.path.exists(labels_csv_path):
        print(f"Loading descriptor mappings cleanly from {labels_csv_path}...")
        labels_df = pd.read_csv(labels_csv_path)
        # Extract only the Feature_Name column for our chart axis
        chart_feature_names = labels_df['Feature_Name'].to_numpy()
    else:
        # Fallback safety default in case the file hasn't written to disk yet
        print(f"Warning: {labels_csv_path} not found. Falling back to active runtime variables.")
        chart_feature_names = np.array(final_feature_names)
    
    
    
    # =====================================================================
    # --- 3. Bar Plot: Variable Stability (mean/std) [UPDATED] ------------
    # =====================================================================
    n_selected_features = len(chart_feature_names)
    x_positions = np.arange(n_selected_features)
    
    plt.figure(figsize=(12, 6)) # Optimized width for rotated text names
    
    # Plot stability using linear position slots
    plt.bar(x_positions, var_stab, align='center', width=0.5, color='g', label="Stability")
    
    plt.xlabel('Optimized QSAR Descriptor Variables', fontsize=11, fontweight='bold', labelpad=10)
    plt.ylabel('Stability (Mean/StDev)', fontsize=11, fontweight='bold', labelpad=10)
    plt.title('Feature Stability', fontsize=13, fontweight='bold', pad=12)
    
    # Place ONLY the text feature names on the horizontal tick marks
    plt.xticks(x_positions, chart_feature_names, rotation=45, ha='right', fontsize=10)
    plt.grid(axis='y', linestyle=':', alpha=0.5)
    plt.legend()
    
    plt.savefig(f"{funct}/Var_stab.png", dpi=300, bbox_inches="tight")
    plt.close()
    
    
    # =====================================================================
    # --- 4. Bar Plot: Variable Importance [UPDATED] ----------------------
    # =====================================================================
    plt.figure(figsize=(12, 6)) # Optimized width for rotated text names
    
    # Plot importance using identical linear position slots
    plt.bar(x_positions, Importan, align='center', width=0.5, color='r', label="Importance")
    
    plt.xlabel('Optimized QSAR Descriptor Variables', fontsize=11, fontweight='bold', labelpad=10)
    plt.ylabel('Variable Importance (Weight)', fontsize=11, fontweight='bold', labelpad=10)
    plt.title('Feature Importance', fontsize=13, fontweight='bold', pad=12)
    
    # Place ONLY the text feature names on the horizontal tick marks
    plt.xticks(x_positions, chart_feature_names, rotation=45, ha='right', fontsize=10)
    plt.grid(axis='y', linestyle=':', alpha=0.5)
    plt.legend()
    
    plt.savefig(f"{funct}/Var_Import.png", dpi=300, bbox_inches="tight")
    plt.close()
    
    
    # =====================================================================
    # --- MONDRIAN CONFORMAL PREDICTOR VISUALIZATION ----------------------
    # =====================================================================
    # Extract class tracking lists dynamically from the metric dictionaries
    classes = [f"Class {c}" for c in range(num_classes)]
    cv_coverage = [cp_metrics_cv['class_coverage'][c] for c in range(num_classes)]
    test1_coverage = [cp_metrics_test['class_coverage'][c] for c in range(num_classes)]
    test2_coverage = [cp_metrics_test2['class_coverage'][c] for c in range(num_classes)]
    
    # Set setup geometries for a clean grouped bar structure
    x = np.arange(len(classes))
    width = 0.25
    
    plt.figure(figsize=(12, 7))
    
    # Plot each validation bucket profile
    plt.bar(x - width, cv_coverage, width, label='Cross-Validation (OOF)', color='#2b5c8f', edgecolor='black', alpha=0.9)
    plt.bar(x, test1_coverage, width, label='External Test Set 1', color='#4682b4', edgecolor='black', alpha=0.9)
    plt.bar(x + width, test2_coverage, width, label='External Test Set 2 (AD)', color='#87ceeb', edgecolor='black', alpha=0.9)
    
    # Add the crucial theoretical mathematical boundary limit line (1 - epsilon)
    target_line = 1.0 - epsilon
    plt.axhline(y=target_line, color='r', linestyle='--', linewidth=2, 
                label=f'Nominal Target Validity Boundary ({target_line*100:.0f}%)')
    
    # Style the chart axes to clean scientific standards
    plt.xlabel('Hazard Band Target Classes', fontsize=12, fontweight='bold', labelpad=10)
    plt.ylabel('Empirical Coverage Rate', fontsize=12, fontweight='bold', labelpad=10)
    plt.title('Mondrian Conformal Prediction Validity Across Datasets\n'
              f'(Target Confidence Level: {target_line*100:.0f}%)', fontsize=14, fontweight='bold', pad=15)
    
    plt.xticks(x, classes, fontsize=11)
    plt.ylim(0, 1.1)  # Leave headroom for the chart legend box
    plt.grid(axis='y', linestyle=':', alpha=0.6)
    
    # Force the chart legend out of the way of data bars
    plt.legend(loc='lower right', frameon=True, shadow=True, fontsize=10)
    
    # Apply data labels on top of bars to enable scanning values quickly
    for i in range(len(classes)):
        if not np.isnan(cv_coverage[i]):
            plt.text(i - width, cv_coverage[i] + 0.02, f"{cv_coverage[i]:.2f}", ha='center', va='bottom', fontsize=9)
        if not np.isnan(test1_coverage[i]):
            plt.text(i, test1_coverage[i] + 0.02, f"{test1_coverage[i]:.2f}", ha='center', va='bottom', fontsize=9)
        if not np.isnan(test2_coverage[i]):
            plt.text(i + width, test2_coverage[i] + 0.02, f"{test2_coverage[i]:.2f}", ha='center', va='bottom', fontsize=9)
    
    
    # Clean, safe export block
    output_path = f"{funct}/Mondrian_CP_Coverage.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    
    print(f"Mondrian Conformal Prediction coverage plot successfully saved to {output_path}")
    
    
    print(f"All plots and CSV labels saved successfully")
    
    Xcal.to_csv(f"{funct}/Cal_X.csv",index=False)
    Xval.to_csv(f"{funct}/Val_X.csv",index=False) 
    pd.DataFrame(y_label4).to_csv(f"{funct}/Cal_Y.csv",index=False) 
    pd.DataFrame(y3).to_csv(f"{funct}/Val_Y.csv",index=False) 
    pd.DataFrame(y5).to_csv(f"{funct}/AD_Adjusted_Val_Y.csv",index=False) 
    Xval_2.to_csv(f"{funct}/AD_Adjusted_Val_X.csv",index=False)
    pd.DataFrame(prediction_train_gbm).to_csv(f"{funct}/Pred_Cal_Y.csv",index=False)
    pd.DataFrame(prediction_test_gbm).to_csv(f"{funct}/Pred_Val_Y.csv",index=False)
    pd.DataFrame(prediction_test_gbm_2).to_csv(f"{funct}/Pred_AD_Adjusted_Val_Y.csv",index=False)
    pd.DataFrame(Y_pred_uk_gbm).to_csv(f"{funct}/CV_10fold_Cal_Y.csv",index=False)
    if testingg==1:
        pd.DataFrame(CIDs_tr).to_csv(f"{funct}/CID_Cal.csv",index=False)
        pd.DataFrame(CIDs_test).to_csv(f"{funct}/CID_Val.csv",index=False)
        pd.DataFrame(CIDs_test_2).to_csv(f"{funct}/CID_Val_2.csv",index=False)    
    
    
    ##################### PLS Part #############################################
    
    
    def logit_Param_St_error(x, y):
        log1 = LogisticRegression(max_iter=1000)
        log1.fit(x, y)
        Y_pred_proba = log1.predict_proba(x)    
        # Design matrix: [Intercept, Features]
        X_design = np.hstack([np.ones((x.shape[0], 1)), x])    
        # V is the weight matrix for Logistic Regression
        # We use a sparse-friendly calculation instead of np.diagflat for 200k rows
        w = Y_pred_proba[:, 0] * Y_pred_proba[:, 1]    
        # Covariance = inv(X.T @ V @ X)
        # This reduces 200,000 rows down to a small (n_features+1) square matrix
        XT_V = X_design.T * w
        covLogit = np.linalg.inv(XT_V @ X_design)    
        logitParams = np.insert(log1.coef_, 0, log1.intercept_)
        Stand_error_of_logitParams = np.sqrt(np.diag(covLogit))
        return logitParams, Stand_error_of_logitParams
    
    
    
    
    
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.model_selection import KFold
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.linear_model import LogisticRegression
    
    kfold = 10
    ncomp = 7
    kf = KFold(n_splits=kfold, shuffle=False)
    Y_pred_uk1 = np.zeros((len(y_label4), ncomp))
    
    X4r = Xcal
    X3r = Xval
    
    print("Starting PLS Cross-Validation...")
    for train_idx, test_idx in kf.split(X4r):
        X_tr, X_te = X4r.iloc[train_idx], X4r.iloc[test_idx]
        y_tr = y_label4[train_idx]    
        # Center the data
        X_tr_centered = X_tr - X_tr.mean(axis=0)
        X_te_centered = X_te - X_tr.mean(axis=0) # Must use train mean    
        for x in range(1, ncomp + 1):
            pls1 = PLSRegression(n_components=x)
            pls1.fit(X_tr_centered, y_tr)        
            # Optimized Score Projection (Factor)
            # Using pseudo-inverse for stability
            fac = np.linalg.pinv(pls1.x_loadings_.T @ pls1.x_weights_).T @ pls1.x_weights_.T        
            T_train = X_tr_centered @ fac.T
            T_test = X_te_centered @ fac.T        
            log1 = LogisticRegression().fit(T_train, y_tr.flatten())
            Y_pred_uk1[test_idx, x-1] = log1.predict_proba(T_test)[:, 1]
    
    
    
    
    def mean_pd(X4r,X3r): 
      X4p=X4r - np.mean(X4r, axis=0)
      X3p=X3r - np.mean(X4r, axis=0)
      return X4p,X3p
    
    
    # Select best n_components based on AUROC
    auroc_scores = [roc_auc_score(y_label4, Y_pred_uk1[:, i]) for i in range(ncomp)]
    best_ncomp = np.argmax(auroc_scores)
    
    
    Y_pred_uk2 = Y_pred_uk1[:,np.argmax(auroc_scores)]
    
    
    AUROC_CV= roc_auc_score(y_label4,Y_pred_uk2)
    
    
    Y_pred_val=np.empty(len(y3))
    Y_pred_cal=np.empty(len(y_label4))
    pls1 = PLSRegression(n_components=(best_ncomp+1))
    pls1.fit(X4r, y_label4)
    fac=np.linalg.inv(np.dot(pls1.x_weights_.transpose(),pls1.x_loadings_)).dot(pls1.x_weights_.transpose())
    T_train_scores=X4r.dot(fac.transpose())
    T_test_scores=X3r.dot(fac.transpose())
    log1=LogisticRegression()
    log1.fit(T_train_scores,y_label4)
    Y_pred_cal=log1.predict(T_train_scores)
    Y_pred_val=log1.predict(T_test_scores)
    
    Y_pred_cal_proba=log1.predict_proba(T_train_scores)
    Y_pred_val_proba=log1.predict_proba(T_test_scores)
    
    
    Xtrain=X4r
    varX=np.zeros(best_ncomp+1)
    for i in range(best_ncomp+1):
      Xtrain=Xtrain-np.matmul(pls1.x_scores_[:,i].reshape(pls1.x_scores_[:,i].shape[0],1),pls1.x_loadings_[:,i].reshape(1,pls1.x_loadings_[:,i].shape[0]))
      varX[i]=1-np.sum(np.diagonal(np.matmul(Xtrain.transpose(),Xtrain)))/np.sum(np.diagonal(np.matmul(X4r.transpose(),X4r)))
    
    Importan=np.linalg.inv(np.dot(pls1.x_weights_.transpose(),pls1.x_loadings_)).dot(pls1.x_weights_.transpose()).transpose().dot(log1.coef_.transpose()).reshape(-1)
    
    Abs_Importan=abs(Importan)
    Logistic_PLS_comps_coefs=log1.coef_
    PLS_regression_coefficients=pls1.coef_
    
    logitParams2,Stand_error_of_logitParams2=logit_Param_St_error(T_train_scores,y_label4)
    
    ja=np.repeat(divmod(Xcal.shape[0],kfold)[0],kfold,axis=0)
    for j in range(divmod(Xcal.shape[0],kfold)[1]):
      ja[j]=ja[j]+1
    
    ja=ja[::-1]
    jab=np.cumsum(ja)
    Y_pred_uk_log_Bl=np.empty(len(y_label4))
    Y_pred_proba_uk_log_Bl=np.empty([len(y_label4),2])
    for i in range(kfold):
       if i==0:
          Xcal_test = Xcal[0:ja[i]]
          Xcal_train = Xcal.drop(Xcal.index[np.arange(0, ja[i], 1)])
          y_label4_train=np.delete(y_label4,np.arange(0, ja[i], 1))
          y_label4_test=y_label4[0:ja[i]]
          Xcal_train,Xcal_test=mean_pd(Xcal_train,Xcal_test)
          pls1.fit(Xcal_train, y_label4_train)
          fac=np.linalg.inv(np.dot(pls1.x_weights_.transpose(),pls1.x_loadings_)).dot(pls1.x_weights_.transpose())
          T_train_scores=Xcal_train.dot(fac.transpose())
          T_test_scores=Xcal_test.dot(fac.transpose())
          log1=LogisticRegression()
          log1.fit(T_train_scores,y_label4_train)
          Y_pred = log1.predict(T_test_scores)
          Y_pred_prob_Bl=log1.predict_proba(T_test_scores)
          Y_pred_uk_log_Bl[Xcal_test.index]=Y_pred
          Y_pred_proba_uk_log_Bl[Xcal_test.index]=Y_pred_prob_Bl
       else:
          Xcal_test = Xcal[jab[i-1]:jab[i]]
          Xcal_train = Xcal.drop(Xcal.index[np.arange(jab[i-1], jab[i], 1)])
          y_label4_train=np.delete(y_label4,np.arange(jab[i-1], jab[i], 1))
          y_label4_test=y_label4[jab[i-1]:jab[i]]
          Xcal_train,Xcal_test=mean_pd(Xcal_train,Xcal_test)
          pls1.fit(Xcal_train, y_label4_train)
          fac=np.linalg.inv(np.dot(pls1.x_weights_.transpose(),pls1.x_loadings_)).dot(pls1.x_weights_.transpose())
          T_train_scores=Xcal_train.dot(fac.transpose())
          T_test_scores=Xcal_test.dot(fac.transpose())
          log1=LogisticRegression()
          log1.fit(T_train_scores,y_label4_train)
          Y_pred = log1.predict(T_test_scores)
          Y_pred_prob_Bl=log1.predict_proba(T_test_scores)
          Y_pred_uk_log_Bl[Xcal_test.index]=Y_pred
          Y_pred_proba_uk_log_Bl[Xcal_test.index]=Y_pred_prob_Bl
    
    
    
    # --- Vectorized Threshold Search ---
    thresholds = np.linspace(0.001, 1.001, 400)
    # Broadcast comparison: (400, 1) vs (1, 200000)
    # Y_pred_uk2 contains the probabilities for the best_ncomp
    y_probs = Y_pred_uk1[:, best_ncomp]
    preds_matrix = y_probs[None, :] > thresholds[:, None]
    
    # Calculate TP, TN, FP, FN for all 400 thresholds at once
    tp = ((preds_matrix == 1) & (y_label4.flatten() == 1)).sum(axis=1)
    tn = ((preds_matrix == 0) & (y_label4.flatten() == 0)).sum(axis=1)
    fp = ((preds_matrix == 1) & (y_label4.flatten() == 0)).sum(axis=1)
    fn = ((preds_matrix == 0) & (y_label4.flatten() == 1)).sum(axis=1)
    
    # Calculate F1 and find best threshold
    f1_scores = np.divide(2*tp, (2*tp + fp + fn), out=np.zeros_like(tp, dtype=float), where=(2*tp + fp + fn) != 0)
    best_thresh_idx = np.argmax(f1_scores)
    final_threshold = thresholds[best_thresh_idx]
    
    
    
    import numpy as np
    from scipy.stats import chisquare
    
    def get_metrics_fast(y_true, y_prob, thresh):
        y_true = y_true.flatten()
        preds = (y_prob > thresh).astype(int)    
        tp = np.sum((preds == 1) & (y_true == 1))
        tn = np.sum((preds == 0) & (y_true == 0))
        fp = np.sum((preds == 1) & (y_true == 0))
        fn = np.sum((preds == 0) & (y_true == 1))    
        # Calculate metrics
        ba = 0.5 * ((tp/(tp+fn)) + (tn/(tn+fp))) if (tp+fn) > 0 and (tn+fp) > 0 else 0
        acc = (tp + tn) / len(y_true)
        f1 = 2*tp / (2*tp + fp + fn) if (2*tp + fp + fn) > 0 else 0    
        return tp, tn, fp, fn, ba, acc, f1
    
    
    
    def get_final_metrics(y_true, y_probs, thresh):
        y_true = y_true.flatten()
        preds = (y_probs[:, 1] > thresh).astype(int)
        tp = np.sum((preds == 1) & (y_true == 1))
        tn = np.sum((preds == 0) & (y_true == 0))
        fp = np.sum((preds == 1) & (y_true == 0))
        fn = np.sum((preds == 0) & (y_true == 1))    
        metrics = {
            'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn,
            'ba': 0.5 * ((tp/(tp+fn)) + (tn/(tn+fp))),
            'pr': tp/(tp+fp) if (tp+fp) != 0 else 0,
            're': tp/(tp+fn),
            'sp': tn/(tn+fp),
            'acc': (tp+tn)/len(y_true),
            'f1': 2*tp/(2*tp+fp+fn) if (2*tp+fp+fn) !=0 else 0
        }
        return metrics
    
    m_tr = get_final_metrics(y_label4, Y_pred_cal_proba, final_threshold)
    m_te = get_final_metrics(y3, Y_pred_val_proba, final_threshold)
    CV = get_final_metrics(y_label4, Y_pred_proba_uk_log_Bl, final_threshold)
    
    
    
    # Calculate for all sets using the threshold found in the previous step
    tp_te, tn_te, fp_te, fn_te, BalAcc_TEST, precision_TEST, recall_TEST, specificity_TEST, accuracy_TEST, F1_TEST = get_final_metrics(y3, Y_pred_val_proba, final_threshold)
    TP_CV, TN_CV, FP_CV, FN_CV, BalAcc_CV, precision_CV, recall_CV, specificity_CV, accuracy_CV, F1_CV = get_final_metrics(y_label4, Y_pred_proba_uk_log_Bl, final_threshold)
    tp_tr, tn_tr, fp_tr, fn_tr, BalAcc_TR, precision_TR, recall_TR, specificity_TR, accuracy_TR, F1_TR = get_final_metrics(y_label4, Y_pred_cal_proba, final_threshold)
    
    
    
    
    
    def safe_chi(ba, n, thresh):
        obs = [round(ba * n), round((1 - ba) * n)]
        # Ensure obs sum matches n exactly
        if sum(obs) != n:
            obs[0] += (n - sum(obs))    
        exp = [round(n / 2), n - round(n / 2)] # 50% margin baseline
        return chisquare(f_obs=obs, f_exp=exp)
    
    CHI_CV = safe_chi(CV['ba'], len(y_label4), final_threshold)
    CHI_TEST = safe_chi(m_te['ba'], len(y3), final_threshold)
    CHI_TR = safe_chi(m_tr['ba'], len(y_label4), final_threshold)
    
    AUROC_TR=roc_auc_score(y_label4,Y_pred_cal_proba[:,1])
    AUROC_TEST=roc_auc_score(y3,Y_pred_val_proba[:,1])
    
    
    kfold_stab = 30
    # Pre-allocate using numpy arrays for speed
    pd_imp1 = np.zeros((kfold_stab, Xcal.shape[1])) # pls1.coef_
    pd_imp2 = np.zeros((kfold_stab, Xcal.shape[1])) # Importo
    bias_test_matrix = np.zeros((len(y3), kfold_stab))
    
    kf_stab = KFold(n_splits=kfold_stab, shuffle=False)
    
    for i, (train_idx, _) in enumerate(kf_stab.split(Xcal)):
        X_tr = Xcal.iloc[train_idx]
        y_tr = y_label4[train_idx]    
        # Use mean_pd logic
        X_tr_c = X_tr - X_tr.mean(axis=0)
        X_val_c = Xval - X_tr.mean(axis=0)    
        pls1.fit(X_tr_c, y_tr)    
        # Vectorized Factor calculation
        fac = np.linalg.pinv(pls1.x_loadings_.T @ pls1.x_weights_).T @ pls1.x_weights_.T
        T_tr = X_tr_c @ fac.T
        T_te = X_val_c @ fac.T    
        log1 = LogisticRegression(max_iter=1000).fit(T_tr, y_tr.flatten())   
        # Store results
        pd_imp1[i, :] = np.abs(pls1.coef_.flatten())
        # Importo is the combined PLS-Logistic vector
        importo = fac.T @ log1.coef_.flatten()
        pd_imp2[i, :] = np.abs(importo)
        bias_test_matrix[:, i] = log1.predict_proba(T_te)[:, 1]
    
    # Vectorized Mean, Std, and Stability
    var_mean = np.mean(pd_imp1, axis=0)
    var_std = np.std(pd_imp1, axis=0)
    var_stab = np.divide(var_mean, var_std, out=np.zeros_like(var_mean), where=var_std!=0)
    
    var_mean2 = np.mean(pd_imp2, axis=0)
    var_std2 = np.std(pd_imp2, axis=0)
    var_stab2 = np.divide(var_mean2, var_std2, out=np.zeros_like(var_mean2), where=var_std2!=0)
    
    # Vectorized Jackknife Bias
    Bias = np.mean(bias_test_matrix, axis=1)
    
    
    
    # Ensure we are using the 30-fold count for Jackknife metrics
    k_stab = 30 
    
    # Jackknife Bias Calculation (Probability Scale)
    # Bias is the mean of 30 predictions; Y_pred_val_proba is the final model prediction
    bias_diff = np.abs((k_stab - 1) * (Bias - Y_pred_val_proba[:, 1]))
    median_bias = np.median(bias_diff)
    mean_bias = np.mean(bias_diff)
    
    ##### coded separately in PLS_code_part.py
    # Now execute your reporting script
    print("\n" * 5)
    print("PLS_Logistic_Regression_on_FSLCTI-XGB_selected variables:")
    exec(open("New_OUTPUT_of_T-score_PLS_Logistic_Regression.py").read())
    
    
    # =====================================================================
    # --- FINAL ENHANCED VISUALIZATION: VARIABLE NAMES PLOT (BINARY Case) -
    # =====================================================================
    import os
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    
    # 1. Load the mapped feature labels directly from your disk export
    labels_csv_path = f"{funct}/Labels.csv"
    
    if os.path.exists(labels_csv_path):
        print(f"Loading descriptor mappings cleanly from {labels_csv_path}...")
        labels_df = pd.read_csv(labels_csv_path)
        # Extract only the Feature_Name column for our chart axis
        chart_feature_names = labels_df['Feature_Name'].to_numpy()
    else:
        # Fallback safety default in case the file hasn't written to disk yet
        print(f"Warning: {labels_csv_path} not found. Falling back to active runtime variables.")
        chart_feature_names = np.array(final_feature_names)
    
    # 2. Setup standard 1D linear geometries
    n_selected_features = len(chart_feature_names)
    x_indices = np.arange(n_selected_features)
    
    plt.figure(figsize=(12, 6))  # Simplified, compact aspect ratio for a single vector profile
    
    # 3. Plot the single 1D regression vector cleanly (using your binary 'Importan' array)
    # Since it's binary, a single professional navy color is preferred
    plt.bar(x_indices, Importan, align='center', width=0.5, color='#1f77b4', 
            edgecolor='black', alpha=0.9, label="PLS-Log Coefficient")
    
    # 4. Clean structural axis polishing matching publication rules
    plt.axhline(0, color='black', linestyle='-', linewidth=1.2, alpha=0.7)  # Baseline reference at zero
    plt.xlabel('Optimized QSAR Descriptor Variables', fontsize=11, fontweight='bold', labelpad=10)
    plt.ylabel('PLS-Log Vector Coefficient Value', fontsize=11, fontweight='bold', labelpad=10)
    plt.title('PLS-Logistic Regression Coefficient Profile Vector', fontsize=13, fontweight='bold', pad=12)
    
    # Map ONLY the feature text names straight to the tick locations and align right
    plt.xticks(x_indices, chart_feature_names, rotation=45, ha='right', fontsize=10)
    plt.grid(axis='y', linestyle=':', alpha=0.5)
    plt.legend(loc='best')
    
    # 5. Clean, safe export block
    output_chart_path = f"{funct}/Regr_vec_PLS-Log_Binary_Named.png"
    plt.savefig(output_chart_path, dpi=300, bbox_inches="tight")
    plt.close()
    
    print(f"Named binary PLS regression coefficients chart successfully saved to: {output_chart_path}")
    
    
    from contextlib import redirect_stdout
    
    with open (f"{funct}/PLS_{funct2}.txt", 'w') as f: 
        with redirect_stdout(f):
            exec(open("New_OUTPUT_of_T-score_PLS_Logistic_Regression.py").read())
            
    
    
    
    
    ################### New solution ###########################
