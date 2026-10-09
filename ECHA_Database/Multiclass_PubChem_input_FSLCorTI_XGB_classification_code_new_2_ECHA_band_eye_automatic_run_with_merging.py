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


############################
############# Adapted to Hazard Banding 1 (below) ################################
#############################

#Y1=["charge","MW","nHeavyAtom","TopoPSA","VABC","PetitjeanNumber","XLogP","nHBAcc","nHBDon","nAcid","nBase","nRotB","Kier1","nRing","naAromAtom","TPSA","WPATH","LabuteASA","BalabanJ","BertzCT"]

df = pd.read_csv("EXP_4_CID_charge_NonNa_Padel_Indep_vars_2801_rows_plus_Pubchem.csv")

cols_to_drop = ['CID']
df.drop(columns=cols_to_drop, inplace=True)

Yuk = pd.read_csv("Yuk_2801_CID_sorted_Hazard_bands.csv")

df_X_float32 = df.astype('float32')
X = df_X_float32

band_to_int = {
    "n.a.": 0,
    "A": 1,
    "B": 2,
    "C": 3,
    "D": 4,
    "E": 5}

Y = Yuk["band_eye"].map(band_to_int)

#>>> counts = np.bincount(Y)
#>>> for value, count in enumerate(counts):
#...     print(f"Number of {value}: {count}")
#... 
#Number of 0: 19
#Number of 1: 0
#Number of 2: 1544
#Number of 3: 473
#Number of 4: 584
#Number of 5: 181

X = pd.concat([X,Y],axis=1)

X = X[X["band_eye"] != 0]
X = X.reset_index(drop=True)

Y = X["band_eye"]
X = X.drop(["band_eye"], axis=1)
Y=Y-2

number_of_classes=4

file_loaded = pd.read_csv('List_of_band_eye_ECHA_Hazard_Bands.csv',header=None)

for jun in range(0,len(file_loaded)):
    Name_def = file_loaded.iloc[jun,0]
    funct=f"RESULTS_ECHA_Model_V_2801_five_class_{Name_def}" #####!!!! Crucial to INPUT before running!!!! # New Directory with all codes, inputs and results
    funct2=f"RESULTS_ECHA_Model_V_2801_five_class_{Name_def}_Pubchem" #####!!!! Crucial to INPUT before running!!!! # Result statistics part of the file
    funct_pkl = f"ECHA_Model_V_2801_five_class_{Name_def}.pkl" #####!!!! Crucial to INPUT before running!!!! # Saved model
    y_label = Y

    ############ New
    target_directory = f"/home/ozren/F_CASS/ECHA_17_08_2026/RESULTS_Model_I_2801_four_class_2782_{Name_def}"
    search_pattern = os.path.join(target_directory,"XGB*")
    matching_files = glob.glob(search_pattern)
    target_file = matching_files[0]
    column_names = []
    df1 = pd.read_csv(f'RESULTS_Model_I_2801_four_class_2782_{Name_def}/Cal_X.csv', sep=',')
    df1_val = pd.read_csv(f'RESULTS_Model_I_2801_four_class_2782_{Name_def}/Val_X.csv', sep=',')
    
    with open(target_file,"r") as file:
        for line in file:
            if "Selected variable names:" in line:
                match = re.search(r"\[.*]", line)
                if match:
                    column_names = ast.literal_eval(match.group(0))

    if len(column_names) ==len(df1.columns):
        df1.columns = column_names
        df1_val.columns = column_names
    
    target_directory = f"/home/ozren/F_CASS/ECHA_17_08_2026/RESULTS_ECHA_Model_II_2801_five_class_{Name_def}"
    search_pattern = os.path.join(target_directory,"XGB*")
    matching_files = glob.glob(search_pattern)
    target_file = matching_files[0]
    column_names = []
    
    df2 = pd.read_csv(f'RESULTS_ECHA_Model_II_2801_five_class_{Name_def}/Cal_X.csv', sep=',')
    df2_val = pd.read_csv(f'RESULTS_ECHA_Model_II_2801_five_class_{Name_def}/Val_X.csv', sep=',')
    
    with open(target_file,"r") as file:
        for line in file:
            if "Selected variable names:" in line:
                match = re.search(r"\[.*]", line)
                if match:
                    column_names = ast.literal_eval(match.group(0))

    if len(column_names) ==len(df2.columns):
        df2.columns = column_names
        df2_val.columns = column_names
    

    target_directory = f"/home/ozren/F_CASS/ECHA_17_08_2026/RESULTS_ECHA_Model_III_2801_five_class_{Name_def}"
    search_pattern = os.path.join(target_directory,"XGB*")
    matching_files = glob.glob(search_pattern)
    target_file = matching_files[0]
    column_names = []
    
    df3 = pd.read_csv(f'RESULTS_ECHA_Model_III_2801_five_class_{Name_def}/Cal_X.csv', sep=',')
    df3_val = pd.read_csv(f'RESULTS_ECHA_Model_III_2801_five_class_{Name_def}/Val_X.csv', sep=',')
    
    with open(target_file,"r") as file:
        for line in file:
            if "Selected variable names:" in line:
                match = re.search(r"\[.*]", line)
                if match:
                    column_names = ast.literal_eval(match.group(0))

    if len(column_names) ==len(df3.columns):
        df3.columns = column_names
        df3_val.columns = column_names

    target_directory = f"/home/ozren/F_CASS/ECHA_17_08_2026/RESULTS_ECHA_Model_IV_2801_five_class_{Name_def}"
    search_pattern = os.path.join(target_directory,"XGB*")
    matching_files = glob.glob(search_pattern)
    target_file = matching_files[0]
    column_names = []
    
    df4 = pd.read_csv(f'RESULTS_ECHA_Model_IV_2801_five_class_{Name_def}/Cal_X.csv', sep=',')
    df4_val = pd.read_csv(f'RESULTS_ECHA_Model_IV_2801_five_class_{Name_def}/Val_X.csv', sep=',')
    
    with open(target_file,"r") as file:
        for line in file:
            if "Selected variable names:" in line:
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


    ################ Continue after selection of one out of four classes from above! #############
    #Y2= [d for d in Y1 if d in X.columns]    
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
    
    ### Best Train-test split with 10 important vars using Applicability domain loop ###
    #common_columns = list(set(Y2) & set(X.columns))
    #XX = X[common_columns]
    
    #seq_pos_sel=[]
    #for i in range(5):
    #   X4,y_label4,X3,y3=tr_te_seq_split(XX,y_label,fold=5,position=i)
    #   X4r,X3r= st_scaler_pd(X4,X3)
    #   La_vec, La_prob, La_mean = sahigara_ad(X4r, X3r)
    #   seq_pos_sel=np.append(seq_pos_sel,La_mean) 
    
    optimal_AD_test_split = 1 # For other three bands - isto za sve model I-IV
    
    #### End of preliminary "optimal" Applicability-domain train-test split selection #### 
    
    y_label4,y3=tr_te_seq_split_2(y_label,fold=5,position=optimal_AD_test_split) # Before was X4,y_label4,X3,y3=tr_te_seq_split(X,y_label,fold=5,position=optimal_AD_test_split)
    
    X4r,X3r= st_scaler_pd(X4,X3)
    
    gbm = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=number_of_classes, ########################################### Critically relevant
        eval_metric="mlogloss",
        tree_method='hist',  # CRITICAL for 200k samples
        n_jobs=-1)          # Uses all 20 cores for training each tree         
    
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
        scoring = "roc_auc_ovr",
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
    
    gbm = xgb.XGBClassifier(
        n_estimators=n_estimators, 
        learning_rate=learning_rate, 
        min_child_weight=min_child_weight, 
        colsample_bytree=colsample_bytree, 
        max_depth=max_depth, 
        gamma=gamma, 
        random_state=35, 
        objective="multi:softprob",
        num_class=number_of_classes,             # Ensure this matches SIX
        eval_metric="mlogloss"    # FIXED LINE: Uses valid internal multiclass metric
    )
    
    gbm.fit(X4r, y_label4)
    
    prediction_train_gbm = gbm.predict(X4r)
    
    arglength=X.shape[1]
    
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
    
    
    # Ensure base_params explicitly carries over the necessary multiclass architecture
    base_params = gbm_random.best_params_.copy()
    base_params.update({
        'tree_method': 'hist', 
        'n_jobs': -1,
        'objective': 'multi:softprob',  # Explicitly force multiclass behavior
        'num_class': number_of_classes,                 # Explicitly keep class counts 
        'eval_metric': 'mlogloss'
    })
    
    # --- Corrected Loop Settings ---
    brojac = 0  # Start at 0 so we can sequentially test features starting from 1
    AUROC_CV1 = []
    varnumthreshold = 30
    
    from sklearn.model_selection import cross_val_score
    
    print("Starting Sequential Feature Evaluation...")
    while brojac < len(int_array):
        brojac += 1  # Becomes 1 on the first iteration    
        # Slices from 0 up to brojac (e.g., [0:1] fetches exactly the top 1 feature)
        current_features = int_array[0:brojac]
        K = X4r.iloc[:, current_features]        
        # Initialize the model dynamically with explicit parameters
        model = xgb.XGBClassifier(**base_params)    
        # cross_val_score handles multiclass split correctly via stratified folds
        scores = cross_val_score(model, K, y_label4, cv=5, scoring='roc_auc_ovr', n_jobs=1)
        current_mean_auc = scores.mean()
        AUROC_CV1.append(current_mean_auc)        
        print(f"Features: {brojac} | AUC: {current_mean_auc:.4f}")        
        # Early stopping condition logic safely triggered after threshold
        if brojac > varnumthreshold:
            # Check if current AUC (brojac) dropped below the previous AUC (brojac - 1)
            if AUROC_CV1[-1] < AUROC_CV1[-2]:
                print(f"Stopping: Performance decreased at feature count {brojac}.")
                break
    
    
    optimal_idx = np.argmax(AUROC_CV1)
    nValsel = optimal_idx + 1 # +1 because we started brojac at 1
    Bvar = int_array[0:nValsel]
    
    # --- 1. Optimal Feature Extraction (Mapped from Prior Code) ---
    AUROC_CV1 = np.array(AUROC_CV1)
    # Filter out zeros to avoid argmax issues if the loop stopped early
    AUROC_CV1p = AUROC_CV1[AUROC_CV1 != 0]
    
    # Select final optimized datasets using your verified Bvar array
    Xcal = X4r.iloc[:, Bvar]
    Xval = X3r.iloc[:, Bvar]
    
    # Display results for confirmation
    print(f"Optimal Variables Found: {nValsel}")
    print(f"Top Features: {X4.columns[Bvar].tolist()}")
    
    final_feature_names = X4.columns[Bvar].tolist()
    
    # --- 2. Final Refined Grid Search (Corrected Parameter Mapping) ---
    # FIXED: Explicitly force extraction of a single numeric scalar value from the dictionary
    a = int(gbm_random.best_params_['n_estimators'])
    b = int(gbm_random.best_params_['max_depth'])
    c = float(gbm_random.best_params_['learning_rate'])
    d = float(gbm_random.best_params_['gamma'])
    e = float(gbm_random.best_params_['min_child_weight'])
    
    # Construct localized parameters arrays dynamically
    n2_estimators = np.array([0.5*a, a, 2*a]).astype(int) # Reduced to 3 steps to prevent search explosion
    max_depth2 = [b, b+1, b+2] if b > 2 else [b, b+1]
    learning_rate2 = [0.6*c, c, 1.3*c]
    gamma2 = [0, 0.5, 1] if d == 0 else [0.5*d, d, 2*d]
    min_child_weight2 = [1*e, 2*e]
    
    # Keep this focused strictly on tuning parameters
    param_grid_final = {
        'n_estimators': n2_estimators,
        'learning_rate': learning_rate2,
        'max_depth': max_depth2,
        'gamma': gamma2,
        'min_child_weight': min_child_weight2
    }
    
    from sklearn.model_selection import GridSearchCV
    
    # FIXED: Structural engine parameters ('tree_method', 'n_jobs') moved inside the constructor
    gbm = xgb.XGBClassifier(
        objective="multi:softprob", 
        random_state=35, 
        num_class=number_of_classes, 
        eval_metric="mlogloss",
        tree_method='hist', # FIXED: Set directly here for your 200k samples
        n_jobs=-1           # FIXED: Enables multi-threading utilizing all 20 CPU cores
    )
    
    gbm_grid_final = GridSearchCV(
        estimator=gbm, 
        param_grid=param_grid_final, 
        verbose=3, 
        n_jobs=1,           # Keeps master loop single-threaded while XGBoost parallelizes trees
        scoring="roc_auc_ovr",
        cv=5
    )
    
    print("Starting final model optimization on Xcal...")
    gbm_grid_final.fit(Xcal, y_label4)
    
    
    # --- 1. Extract the Already-Trained Best Model (Saves RAM and CPU cycles) ---
    # FIXED: best_estimator_ is already fitted on the entire Xcal dataset by GridSearchCV!
    gbm_final = gbm_grid_final.best_estimator_
    gbm = gbm_final  # Keeps your shorthand alias intact
    
    gbm_final.fit(Xcal, y_label4)
    
    # --- 2. Feature Importance Tracking ---
    Importan = gbm.feature_importances_
    importance_df = pd.DataFrame({
        'Feature': final_feature_names, 
        'Importance': Importan
    }).sort_values(by='Importance', ascending=False)
    
    import os
    os.makedirs(f"{funct}", exist_ok=True)
    
    joblib.dump(gbm,f"{funct}/{funct_pkl}")
    
    gbm = joblib.load(f"{funct}/{funct_pkl}") 
    
    print("Workflow complete. Final multiclass model saved.")
    
    
    ##################################################### CRUCIAL NOT TO MIX WITH OTHER MODELS ###############
    
    # --- 1. Applicability Domain Filtering ---
    La_vec, La_prob, La_mean = sahigara_ad(Xcal, Xval)
    Xval_2 = Xval[La_vec]
    y5 = y3[La_vec] # Flatten early
    y3 = y3
    
    # --- 2. Final Model Predictions ---
    # Note: If gbm was assigned using gbm_grid_final.best_estimator_, 
    # this .fit() line can be commented out to save time since it's already trained!
    gbm.fit(Xcal, y_label4)
    
    prediction_train_gbm = gbm.predict(Xcal)
    prediction_test_gbm = gbm.predict(Xval)
    prediction_test_gbm_2 = gbm.predict(Xval_2)
    
    prediction_train_gbm_prob = gbm.predict_proba(Xcal)
    prediction_test_gbm_prob = gbm.predict_proba(Xval)
    prediction_test_gbm_prob_2 = gbm.predict_proba(Xval_2)
    
    # --- 3. Sequential K-Fold Cross-Validation ---
    from sklearn.model_selection import KFold
    
    kfold = 10
    Y_pred_uk_gbm = np.empty(len(y_label4))
    Y_pred_proba_uk_gbm = np.empty([len(y_label4), number_of_classes])
    cv_scores = []
    
    # Extract hyperparameters cleanly from your master model
    trained_params = gbm.get_params()
    
    kf = KFold(n_splits=kfold, shuffle=False)
    print("Starting isolated Cross-Validation loop...")
    for train_idx, test_idx in kf.split(Xcal):
        X_tr, X_te = Xcal.iloc[train_idx], Xcal.iloc[test_idx]
        y_tr, y_te = y_label4[train_idx], y_label4[test_idx]        
        # FIXED: Initialize an isolated model clone for this specific fold iteration
        tmp_model = xgb.XGBClassifier(**trained_params)
        tmp_model.fit(X_tr, y_tr)        
        # Track cross validation outputs safely without overwriting 'gbm'
        Y_pred_uk_gbm[test_idx] = tmp_model.predict(X_te)
        Y_pred_proba_uk_gbm[test_idx] = tmp_model.predict_proba(X_te)        
        # Calculate fold validation performance 
        fold_acc = np.mean(Y_pred_uk_gbm[test_idx] == y_te.flatten())
        cv_scores.append(fold_acc)
    
    PCC_CV_gbm = np.mean(cv_scores)
    print(f"Cross-Validation Loop Complete. Mean Accuracy: {PCC_CV_gbm:.4f}")
    
    
    
    import numpy as np
    from sklearn.model_selection import RepeatedStratifiedKFold
    from sklearn.base import clone
    
    # =====================================================================
    # --- MULTICLASS MONDRIAN CROSS-CONFORMAL PREDICTION ------------------
    # --- 10 repetitions × 5 folds
    # =====================================================================
    
    print("\n" + "-" * 70)
    print("Initializing Multiclass Mondrian Cross-Conformal Predictor")
    print("10 repetitions × 5-fold cross-conformal calibration")
    print("-" * 70)
    
    # ---------------------------------------------------------------------
    # Configuration
    # ---------------------------------------------------------------------
    
    epsilon = 0.20                  # Significance level
                                    # 0.20 = nominal 80% confidence level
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
    
    cp_sets_cv = p_vals_cv >= epsilon
    
    cp_sets_test = (
        p_vals_test >= epsilon
    )
    
    cp_sets_test2 = (
        p_vals_test2 >= epsilon
    )
    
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
        y_true = np.asarray(y_true).flatten()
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
            f"Overall Coverage          : "
            f"{metrics['overall_coverage']:.4f}"
        )
        print(
            f"Nominal Target Coverage   : "
            f"{1 - epsilon:.4f}"
        )
        print(
            f"Coverage Gap              : "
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
        print("\nClass-specific coverage:")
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
    
    
    
    
    
    import numpy as np
    import pandas as pd
    from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report
    
    def calculate_multiclass_metrics(y_true, y_probs):
        """
        Calculates comprehensive multiclass classification metrics.
        Works natively for any arbitrary number of unique target classes.
        """
        # Safe data parsing transformation for Pandas objects or 2D vectors
        y_true = np.asarray(y_true).ravel().astype(int)   
        # Extract structural components
        num_classes = y_probs.shape[1]    
        # 1. Convert soft probabilities to hard label class predictions (Argmax)
        y_pred = np.argmax(y_probs, axis=1)    
        # 2. Compute the multi-class C x C confusion matrix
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
        bal_acc_per_class = 0.5 * (recall_per_class + specificity_per_class)    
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
    
    # =====================================================================
    # 1. Process Cross-Validation (CV) Array Metrics
    # =====================================================================
    # Y_pred_proba_uk_gbm must be shape (n_samples, n_classes)
    
    m_cv = calculate_multiclass_metrics(y_label4, Y_pred_proba_uk_gbm)
    m_tr = calculate_multiclass_metrics(y_label4, prediction_train_gbm_prob)
    m_te = calculate_multiclass_metrics(y3, prediction_test_gbm_prob)
    m_te2 = calculate_multiclass_metrics(y5, prediction_test_gbm_prob_2)
    
    AUROC_CV = roc_auc_score(y_label4, Y_pred_proba_uk_gbm, multi_class='ovr', average='macro')
    
    # Unpack global CV results
    F1_CV = m_cv['f1_macro']
    BalAcc_CV = m_cv['balanced_accuracy_macro']
    precision_CV = m_cv['precision_macro']
    recall_CV = m_cv['recall_macro']
    specificity_CV = m_cv['specificity_macro']
    accuracy_CV = m_cv['accuracy']
    
    # =====================================================================
    # 3. Multiclass ROC-AUC Metric Processing
    # =====================================================================
    AUROC_TR = roc_auc_score(y_label4, prediction_train_gbm_prob, multi_class='ovr', average='macro')
    AUROC_TEST = roc_auc_score(y3, prediction_test_gbm_prob, multi_class='ovr', average='macro')
    AUROC_TEST_2 = roc_auc_score(y5, prediction_test_gbm_prob_2, multi_class='ovr', average='macro')
    
    # =====================================================================
    # 4. Optional: Chi-Square Distribution Alternative for Multiclass
    # =====================================================================
    # The traditional 2-bin Chi-Square calculation used in binary templates does
    # not scale directly to arbitrary multi-class frequency splits. Instead, we compute 
    # a standard Chi-Square test over the global prediction distribution profile.
    from scipy.stats import chisquare
    
    def calc_multiclass_chi(y_true, y_probs):
        # Safe data parsing transformation for Pandas objects or 2D vectors
        y_true = np.asarray(y_true).ravel().astype(int)
        y_pred = np.argmax(y_probs, axis=1)
        num_classes = y_probs.shape[1]    
        # Observe actual prediction distribution counts across classes
        f_obs = np.bincount(y_pred, minlength=num_classes)
        # Expected profile defaults to equal distribution across all true labels
        f_exp = np.bincount(y_true, minlength=num_classes)    
        # Avoid zero counts causing division errors in expected array
        f_exp = np.where(f_exp == 0, 1e-5, f_exp)
        # Normalize frequencies to match overall sample lengths
        f_exp = f_exp * (np.sum(f_obs) / np.sum(f_exp))    
        return chisquare(f_obs=f_obs, f_exp=f_exp)
    
    CHI_TR = calc_multiclass_chi(y_label4, prediction_train_gbm_prob)
    CHI_TEST = calc_multiclass_chi(y3, prediction_test_gbm_prob)
    CHI_TEST_2 = calc_multiclass_chi(y5, prediction_test_gbm_prob_2)
    
    # =====================================================================
    # 5. Diagnostic Print Statement
    # =====================================================================
    print(f"CV Multiclass Evaluation Complete.")
    print(f"Global Accuracy: {accuracy_CV:.4f} | Macro F1-Score: {F1_CV:.4f} | Multiclass AUC: {AUROC_CV:.4f}")
    
    
    
    import numpy as np
    from sklearn.model_selection import KFold
    import xgboost as xgb
    
    kfold_stab = 30
    num_classes = number_of_classes
    
    # Pre-allocate feature importances (2D shape remains identical: runs x features)
    Pd_sum_feat_imp = np.zeros((kfold_stab, Xcal.shape[1]))
    
    # --- FIXED: Pre-allocate 3D array for multiclass probability tracking ---
    # Dimensions: (Number of Validation Samples, SIX Classes, 30 Runs)
    Bias_Y_test = np.zeros((len(Xval), num_classes, kfold_stab))
    
    kf_stab = KFold(n_splits=kfold_stab, shuffle=False)
    
    # Extract hyperparameters cleanly from your master gbm model
    trained_params = gbm.get_params()
    
    print(f"Starting Multiclass Stability Analysis ({kfold_stab} models)...")
    for i, (train_idx, test_idx) in enumerate(kf_stab.split(Xcal)):
        # FIXED: Initialize an isolated model clone for this run to protect the master gbm model
        tmp_model = xgb.XGBClassifier(**trained_params)    
        # Train clone using the subset data
        tmp_model.fit(Xcal.iloc[train_idx], y_label4[train_idx])        
        # Track feature importances
        Pd_sum_feat_imp[i, :] = np.abs(tmp_model.feature_importances_)    
        # FIXED: Save full number_of_classes-class probability matrices into the 3D array slicing along the 3th axis (i)
        Bias_Y_test[:, :, i] = tmp_model.predict_proba(Xval)    
        if (i+1) % 5 == 0: 
            print(f"Completed {i+1}/{kfold_stab} folds...")
    
    # --- Vectorized Stability Metrics ---
    # Feature importance variance calculations remain identical across axis=0 (runs)
    var_std = np.std(Pd_sum_feat_imp, axis=0)
    var_mean = np.mean(Pd_sum_feat_imp, axis=0)
    var_stab = np.divide(var_mean, var_std, out=np.zeros_like(var_mean), where=var_std != 0)
    
    # --- FIXED: Vectorized Multiclass Bias/Mean Prediction ---
    # Calculate the mean across the runs axis (axis=2)
    # Resulting array shape: (samples, number_of_classes) containing the stable average probability for every class
    Bias = np.mean(Bias_Y_test, axis=2)
    
    final_feature_names = np.array(final_feature_names)
    
    exec(open("Multiclass_OUTPUT_of_FSLCorTI_XGB_classification_code5.py").read())
    
    from contextlib import redirect_stdout
    
    with open (f"{funct}/XGB_{funct2}.txt", "w") as f:
        with redirect_stdout(f):
            exec(open("Multiclass_OUTPUT_of_FSLCorTI_XGB_classification_code5.py").read())
            
            
    
    
    import os
    import seaborn as sns
    import matplotlib.pyplot as plt
    import pandas as pd
    import numpy as np
    
    
    # 2. Bar Plot: Correlation between Prediction Intervals and Selected Variables
    # We combine the 80% intervals with the test features
    #TTT = pd.DataFrame(Test_80_perc_pred_int, columns=['Interval_80'])
    # Resetting index to ensure concatenation matches correctly
    #TTTT = pd.concat([TTT, Xval.reset_index(drop=True)], axis=1)
    
    # Calculate correlation and extract the first column (Interval_80 vs all others)
    #CORRR = TTTT.corr()
    #correlations_with_cp = CORRR.iloc[1:, 0].values  # Skip the self-correlation of Interval_80
    
    #plt.figure(figsize=(10, 6))
    #plt.bar(Bvar.astype(str), correlations_with_cp, align='center', width=0.5, color='b', label="Correlation R")
    #plt.xlabel('Variable Number (Position)')
    #plt.ylabel('Correlation (R) with CP Error Margins')
    #plt.title('CP Error Margin vs Variables')
    #plt.xticks(rotation=45)
    #plt.legend()
    #plt.savefig("RESULTS_Padel_Flammable_Liquids/CP.png", dpi=300, bbox_inches="tight")
    #plt.close()
    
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
    # --- 3. Bar Plot: Variable Stability (mean/std) ----------------------
    # =====================================================================
    # chart_feature_names is already loaded into active memory from your Labels.csv file
    n_features = len(chart_feature_names)
    x_positions = np.arange(n_features)
    plt.figure(figsize=(12, 6))  # Slightly wider to handle name footprints cleanly
    # Plot the stability bars sequentially using the index array positions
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
    
    
    
    ## Variable Importance 
    plt.figure(figsize=(12, 6))  # Slightly wider to handle name footprints cleanly
    # Plot the stability bars sequentially using the index array positions
    plt.bar(x_positions, Importan, align='center', width=0.5, color='r', label="Importance")
    plt.xlabel('Optimized QSAR Descriptor Variables', fontsize=11, fontweight='bold', labelpad=10)
    plt.ylabel('Variable Importance (Weight)', fontsize=11, fontweight='bold', labelpad=10)
    plt.title('Feature Importance', fontsize=13, fontweight='bold', pad=12)
    plt.xticks(x_positions, chart_feature_names, rotation=45, ha='right', fontsize=10)
    plt.grid(axis='y', linestyle=':', alpha=0.5)
    plt.legend()
    plt.savefig(f"{funct}/Var_import.png", dpi=300, bbox_inches="tight")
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
    
    
    
    print(f"All plots and CSV labels saved successfully in /{funct}/")
    
    
    
    Xcal.to_csv(f"{funct}/Cal_X.csv",index=False)
    Xval.to_csv(f"{funct}/Val_X.csv",index=False) 
    pd.DataFrame(y_label4).to_csv(f"{funct}/Cal_Y.csv",index=False) 
    pd.DataFrame(y3).to_csv(f"{funct}/Val_Y.csv",index=False) 
    pd.DataFrame(y5).to_csv(f"{funct}/AD_Adjusted_Val_Y.csv",index=False) 
    Xval_2.to_csv(f"{funct}/AD_Adjusted_Val_X.csv",index=False)
    
    
    # PLS part
    
    
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import KFold
    
    # Ensure parameters reflect your target multiclass shape
    ncomp = 7
    kfold = 10
    num_classes = number_of_classes  # e.g., 4 classes for band_eye
    
    X4r = Xcal
    X3r = Xval
    
    # ---------------------------------------------------------------------
    # MULTICLASS REALIGNMENT STEP: One-Hot Encoding the True Target Labels
    # ---------------------------------------------------------------------
    # Convert your flat training labels vector to a 2D dummy indicator matrix (N x K)
    y_label4_flat = y_label4.flatten().astype(int)
    Y_multiclass_dummy = np.zeros((len(y_label4_flat), num_classes))
    Y_multiclass_dummy[np.arange(len(y_label4_flat)), y_label4_flat] = 1.0
    
    # Pre-allocate 3D array for validation tracker: (Samples, Classes, Components)
    # This maps out soft class probabilities natively across all tuned PLS dimensions
    Y_pred_uk1_multiclass = np.zeros((len(y_label4), num_classes, ncomp))
    
    kf = KFold(n_splits=kfold, shuffle=False)
    print(f"Starting Multiclass PLS Cross-Validation Setup (Target Classes: {num_classes})...")
    
    for train_idx, test_idx in kf.split(X4r):
        X_tr, X_te = X4r.iloc[train_idx], X4r.iloc[test_idx]   
        # Extract the full 2D hot-encoded matrix slice for training this fold
        y_tr_matrix = Y_multiclass_dummy[train_idx, :]
        y_te_true = y_label4_flat[test_idx]  # Keep integer labels for the downstream logistic model    
        # Center features using training metrics to eliminate data leakage bounds
        X_tr_centered = X_tr - X_tr.mean(axis=0)
        X_te_centered = X_te - X_tr.mean(axis=0)    
        # -----------------------------------------------------------------
        # (Next Phase: Multi-Response PLS2 and Latent Score Projection)
        # -----------------------------------------------------------------
        pass
    
    
    
    
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    
    # Configuration variables inherited from Phase 1
    ncomp = 7
    kfold = 10
    num_classes = number_of_classes
    
    # --- Initialize the Multinomial Model for Latent Space Classification ---
    # We force multi_class='multinomial' to output soft class probabilities 
    # instead of flat binary logits.
    log_multi = LogisticRegression(multi_class='multinomial', solver='lbfgs', max_iter=1000)
    
    print("Processing PLS2-DA cross-validation and latent matrix projection loop...")
    
    for train_idx, test_idx in kf.split(X4r):
        X_tr, X_te = X4r.iloc[train_idx], X4r.iloc[test_idx]
        y_tr_matrix = Y_multiclass_dummy[train_idx, :]
        y_tr_labels = y_label4_flat[train_idx]  # Required for Multinomial fit    
        # Center variables cleanly
        X_tr_centered = X_tr - X_tr.mean(axis=0)
        X_te_centered = X_te - X_tr.mean(axis=0)    
        for x in range(1, ncomp + 1):
            # Initialize and fit PLS2 Multi-Response Regressor
            pls2 = PLSRegression(n_components=x)
            pls2.fit(X_tr_centered, y_tr_matrix)        
            # --- Multi-Response Score Projection (The PLS2 'fac' matrix) ---
            # Computes the projection matrix to map raw data to X-scores space
            fac = np.linalg.pinv(pls2.x_loadings_.T @ pls2.x_weights_).T @ pls2.x_weights_.T        
            # Project centered descriptors down to the optimized latent score spaces
            T_train = X_tr_centered @ fac.T
            T_test = X_te_centered @ fac.T        
            # Train the multinomial classifier natively in the latent variable domain
            log_multi.fit(T_train, y_tr_labels)        
            # Store soft probabilities for all unique target classes
            # Slices directly along our 3D space: (test block rows, all classes, current component x-1)
            Y_pred_uk1_multiclass[test_idx, :, x-1] = log_multi.predict_proba(T_test)
    
    # ---------------------------------------------------------------------
    # MULTICLASS COMPONENT SELECTION MATRIX ANALYSIS
    # ---------------------------------------------------------------------
    # Evaluate performance using Multiclass Macro ROC-AUC (One-vs-Rest)
    multiclass_auroc_scores = []
    for i in range(ncomp):
        probs_component = Y_pred_uk1_multiclass[:, :, i]
        # Calculate global multi-class AUC across all hazard bands
        score = roc_auc_score(y_label4_flat, probs_component, multi_class='ovr', average='macro')
        multiclass_auroc_scores.append(score)
    
    best_ncomp_multiclass = np.argmax(multiclass_auroc_scores)
    print(f"\nPLS2-DA CV Evaluation Complete.")
    print(f"Optimal Latent Components Selected: {best_ncomp_multiclass + 1}")
    print(f"Max Macro AUROC Achieved: {multiclass_auroc_scores[best_ncomp_multiclass]:.4f}")
    
    # --- Final Global Latent Space Matrix Extraction ---
    pls2_final = PLSRegression(n_components=(best_ncomp_multiclass + 1))
    pls2_final.fit(X4r, Y_multiclass_dummy)
    
    fac_final = np.linalg.pinv(pls2_final.x_loadings_.T @ pls2_final.x_weights_).T @ pls2_final.x_weights_.T
    
    T_train_scores_multi = X4r @ fac_final.T
    T_test_scores_multi  = X3r @ fac_final.T
    
    # Fit the master model
    log_multi.fit(T_train_scores_multi, y_label4_flat)
    Y_pred_cal_proba_multi = log_multi.predict_proba(T_train_scores_multi)
    Y_pred_val_proba_multi  = log_multi.predict_proba(T_test_scores_multi)
    
    # ---------------------------------------------------------------------
    # MULTICLASS X-VARIANCE EXTRACTION ACCOUNTED FOR [FIXED ENGINE]
    # ---------------------------------------------------------------------
    X_residual = X4r.copy().to_numpy() if hasattr(X4r, 'to_numpy') else X4r.copy()
    X_original = X_residual.copy()
    varX_multi = np.zeros(best_ncomp_multiclass + 1)
    
    total_original_variance = np.sum(X_original ** 2)
    
    for i in range(best_ncomp_multiclass + 1):
        # Vectorized deflation of the multi-response X space
        # scores[:, i] (N x 1) times loadings[:, i] (1 x features)
        score_col = pls2_final.x_scores_[:, i].reshape(-1, 1)
        loading_row = pls2_final.x_loadings_[:, i].reshape(1, -1)    
        # Deflate matrix
        X_residual = X_residual - np.matmul(score_col, loading_row)    
        # Calculate fractional variance explained up to current latent step
        current_residual_variance = np.sum(X_residual ** 2)
        varX_multi[i] = 1.0 - (current_residual_variance / total_original_variance)
    
    print(f"Cumulative X-Variance Explained by Components: {varX_multi}")
    
    
    
    
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    
    def multinomial_param_st_error(x, y, num_classes):
        """
        Calculates parameter coefficients and their corresponding asymptotic 
        Standard Errors for a Multiclass Multinomial Logistic Regression model.    
        Parameters:
        -----------
        x : ndarray or DataFrame, shape (n_samples, n_features)
            The design features matrix (e.g., your T_train_scores_multi).
        y : ndarray, shape (n_samples,)
            The true integer class labels (0, 1, 2, ..., K-1).
        num_classes : int
            The total number of unique classes (number_of_classes).
            
        Returns:
        --------
        coef_matrix : ndarray, shape (num_classes, n_features + 1)
            Matrix of parameter estimates (including intercepts in column 0).
        se_matrix : ndarray, shape (num_classes, n_features + 1)
            Matrix of corresponding Standard Errors.
        """
        X_data = np.asarray(x)
        y_data = np.asarray(y).flatten().astype(int)
        n_samples, n_features = X_data.shape    
        # 1. Fit the Multinomial Logistic Regression model using the multi_class framework
        log_multi = LogisticRegression(multi_class='multinomial', solver='lbfgs', max_iter=2000)
        log_multi.fit(X_data, y_data)    
        # Extract soft probabilities for all samples across all classes (N x K)
        Y_pred_proba = log_multi.predict_proba(X_data)    
        # Construct the design matrix by appending an intercept column of ones: shape (N, P + 1)
        X_design = np.hstack([np.ones((n_samples, 1)), X_data])
        P_dim = n_features + 1  # Total parameters per class (including intercept)    
        # 2. Build the Global Block Hessian Matrix (K*P_dim x K*P_dim)
        # The Hessian for multinomial regression with cross-entropy loss is a block matrix
        # where block (g, h) is given by: X.T @ W_gh @ X
        # W_gh is a diagonal weight matrix for samples i: W_gh[i] = prob[i, g] * (delta_gh - prob[i, h])
        total_dim = num_classes * P_dim
        Hessian = np.zeros((total_dim, total_dim))    
        for g in range(num_classes):
            for h in range(num_classes):
                # Calculate weight vector for this specific block pair
                if g == h:
                    w = Y_pred_proba[:, g] * (1.0 - Y_pred_proba[:, g])
                else:
                    w = -Y_pred_proba[:, g] * Y_pred_proba[:, h]            
                # Vectorized calculation of X.T @ V @ X for this block to avoid memory exhaustion
                XT_V = X_design.T * w
                block_matrix = XT_V @ X_design            
                # Assign block to the correct coordinate sectors inside the Global Hessian
                row_start = g * P_dim
                col_start = h * P_dim
                Hessian[row_start:row_start + P_dim, col_start:col_start + P_dim] = block_matrix            
        # 3. Compute Covariance Matrix via Pseudo-Inverse for numerical stability
        # (Protects the runtime pipeline from singular matrix errors in narrow PLS latent spaces)
        try:
            covariance_global = np.linalg.pinv(Hessian)
            global_standard_errors = np.sqrt(np.maximum(np.diagonal(covariance_global), 0.0))
        except np.linalg.LinAlgError:
            print("Warning: Hessian matrix is singular. Standard errors fallback to zero.")
            global_standard_errors = np.zeros(total_dim)        
        # 4. Restructure flat calculations into clean, scannable class matrices
        se_matrix = global_standard_errors.reshape(num_classes, P_dim)    
        # Package intercepts and coefficients into a single matching shape array
        coef_matrix = np.zeros((num_classes, P_dim))
        coef_matrix[:, 0] = log_multi.intercept_
        coef_matrix[:, 1:] = log_multi.coef_    
        return coef_matrix, se_matrix
    
    
    
    # =====================================================================
    # MULTICLASS FEATURE IMPORTANCE & PARAMETER EXTRACTION
    # =====================================================================
    # For multiclass PLS2-DA, feature importance vectors scale across classes.
    # We project the multidimensional Multinomial coefficients back onto the original feature space.
    # Projection factor: shape (n_features, n_components)
    projection_fac = np.linalg.pinv(pls2_final.x_loadings_.T @ pls2_final.x_weights_).T @ pls2_final.x_weights_.T
    
    # Importan matrix maps: (num_classes, original_features)
    Importan_multi = log_multi.coef_ @ projection_fac
    Abs_Importan_multi = np.abs(Importan_multi)
    
    # Shorthand aliases for downstream reporting integration
    Logistic_PLS_comps_coefs = log_multi.coef_
    PLS_regression_coefficients = pls2_final.coef_
    
    # Extract scannable parameter standard errors natively using our new engine
    logitParams2, Stand_error_of_logitParams2 = multinomial_param_st_error(
        T_train_scores_multi, 
        y_label4_flat, 
        num_classes
    )
    
    print("Multiclass PLS parameter error evaluation complete.")
    
    
    # =====================================================================
    # --- MULTICLASS PACKAGING FOR THE PLS REPORTING SCRIPT [FIXED] -------
    # =====================================================================
    # Cleanly extract the optimal cross-validation probability matrix from the 3D array
    # Slicing at best_ncomp_multiclass provides the exact (2225, 4) out-of-fold probability distribution
    Y_pred_proba_uk_log_Bl = Y_pred_uk1_multiclass[:, :, best_ncomp_multiclass]
    
    # Now, execute the metrics calculations cleanly using the sliced cross-validation matrix
    m_cv  = calculate_multiclass_metrics(y_label4, Y_pred_proba_uk_log_Bl)
    m_tr  = calculate_multiclass_metrics(y_label4, Y_pred_cal_proba_multi)
    m_te  = calculate_multiclass_metrics(y3, Y_pred_val_proba_multi)
    m_te2 = calculate_multiclass_metrics(y5, prediction_test_gbm_prob_2) # Optional fallback for test2 if needed
    
    # Unpack global CV results cleanly for the report columns
    F1_CV        = m_cv['f1_macro']
    BalAcc_CV    = m_cv['balanced_accuracy_macro']
    precision_CV = m_cv['precision_macro']
    recall_CV    = m_cv['recall_macro']
    specificity_CV = m_cv['specificity_macro']
    accuracy_CV  = m_cv['accuracy']
    
    # Unpack Multiclass AUROC scores (One-vs-Rest Macro)
    AUROC_TR     = roc_auc_score(y_label4_flat, Y_pred_cal_proba_multi, multi_class='ovr', average='macro')
    AUROC_TEST   = roc_auc_score(y3, Y_pred_val_proba_multi, multi_class='ovr', average='macro')
    AUROC_CV     = multiclass_auroc_scores[best_ncomp_multiclass] # Re-use the max score calculated in Phase 2 loop
    
    # Compute multi-class confusion matrices for structured printing
    from sklearn.metrics import confusion_matrix
    y_pred_tr = np.argmax(Y_pred_cal_proba_multi, axis=1)
    y_pred_te = np.argmax(Y_pred_val_proba_multi, axis=1)
    y_pred_cv = np.argmax(Y_pred_proba_uk_log_Bl, axis=1) # Extracting labels from fixed sliced array
    
    cm_train = confusion_matrix(y_label4_flat, y_pred_tr, labels=range(num_classes))
    cm_test  = confusion_matrix(y3, y_pred_te, labels=range(num_classes))
    cm_cv    = confusion_matrix(y_label4_flat, y_pred_cv, labels=range(num_classes))
    
    # Multiclass Jackknife Bias transformation loop 
    k_stab = 30
    bias_diff_multi = np.abs((k_stab - 1) * (Bias - Y_pred_val_proba_multi))
    mean_bias_multi = np.mean(bias_diff_multi, axis=0) 
    median_bias_multi = np.median(bias_diff_multi, axis=0) 
    
    
    # =====================================================================
    # --- COMPREHENSIVE VARIABLE MAPPING SEED FOR PLS INFERENCE REPORT ----
    # =====================================================================
    # 1. Unpack Training performance metrics from the m_tr dictionary
    accuracy_TR      = m_tr['accuracy']
    BalAcc_TR        = m_tr['balanced_accuracy_macro']
    precision_TR     = m_tr['precision_macro']
    recall_TR        = m_tr['recall_macro']
    specificity_TR   = m_tr['specificity_macro']
    F1_TR            = m_tr['f1_macro']
    
    # 2. Unpack External Test Set 1 performance metrics from the m_te dictionary
    accuracy_TE      = m_te['accuracy']
    BalAcc_TEST      = m_te['balanced_accuracy_macro']
    precision_TEST   = m_te['precision_macro']
    recall_TEST      = m_te['recall_macro']
    specificity_TEST = m_te['specificity_macro']
    F1_TEST          = m_te['f1_macro']
    
    # 3. Synchronize Cross-Validation out-of-fold accuracy from macro variables
    accuracy_CV      = m_cv['accuracy']
    
    # 4. Generate PLS-Specific Profile Distribution Tests (Chi-Square)
    # Computes standard multinomial goodness-of-fit over the projected coordinate shapes
    def calc_pls_multiclass_chi(y_true, y_probs):
        # MINIMAL FIX: Convert to 1D integer array to resolve "object too deep" DataFrame/Array shape error
        y_true_flat = np.asarray(y_true).ravel().astype(int)
        y_pred_labels = np.argmax(y_probs, axis=1)
        n_classes_detected = y_probs.shape[1]
        f_obs = np.bincount(y_pred_labels, minlength=n_classes_detected)
        f_exp = np.bincount(y_true_flat, minlength=n_classes_detected)
        f_exp = np.where(f_exp == 0, 1e-5, f_exp)
        f_exp = f_exp * (np.sum(f_obs) / np.sum(f_exp))
        return chisquare(f_obs=f_obs, f_exp=f_exp)
    
    print("Computing PLS distribution goodness-of-fit properties...")
    CHI_TR   = calc_pls_multiclass_chi(y_label4, Y_pred_cal_proba_multi)
    CHI_TEST = calc_pls_multiclass_chi(y3, Y_pred_val_proba_multi)
    
    # 5. Safe dimensional alias tracking for stability vectors
    # Maps your active var_stab sequence to provide uniform fallbacks inside the logging terminal
    var_stab2 = var_stab
    
    
    
    
    exec(open("OUTPUT_of_Multi-class_T-score_PLS_Logistic_Classification.py").read())
    
    from contextlib import redirect_stdout
    
    with open (f"{funct}/PLS_{funct2}.txt", "w") as f:
        with redirect_stdout(f):
            exec(open("OUTPUT_of_Multi-class_T-score_PLS_Logistic_Classification.py").read())
            
            
    
    # =====================================================================
    # --- FINAL ENHANCED VISUALIZATION: VARIABLE NAMES PLOT ---------------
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
    
    # 2. Setup cluster geometries based on the number of classes
    n_selected_features = len(chart_feature_names)
    x_indices = np.arange(n_selected_features)
    num_classes = Importan_multi.shape[0] # Number of target hazard classes (e.g., 4)
    width = 0.8 / num_classes  # Automatically scales bar widths to fit group spacing cleanly
    
    plt.figure(figsize=(15, 8)) # Tailored size for crisp, uncrowded label formatting
    
    # Define a professional, high-contrast chemometrics color palette
    colors = ['#1f77b4', '#aec7e8', '#ff7f0e', '#ffbb78', '#2ca02c', '#98df8a']
    
    # 3. Plot the sequential multi-class coefficient matrix slices
    for c in range(num_classes):
        # Pull the row trace vector for class c (maps column-for-column directly to the features)
        class_coefficients = Importan_multi[c, :]
        
        # Calculate the exact clustered offset positioning on the X-axis for this class bar
        offset = (c - (num_classes - 1) / 2) * width
        plt.bar(x_indices + offset, class_coefficients, width, 
                label=f'Hazard Class {c} Profile', 
                color=colors[c % len(colors)], edgecolor='black', alpha=0.9)
    
    # 4. Clean structural axis polishing matching publication rules
    plt.axhline(0, color='black', linestyle='-', linewidth=1.2, alpha=0.7)  # Baseline reference at zero
    plt.xlabel('Optimized QSAR Descriptor Variables', fontsize=12, fontweight='bold', labelpad=12)
    plt.ylabel('Projected PLS-Multinomial Regression Coefficient Value', fontsize=12, fontweight='bold', labelpad=10)
    plt.title('PLS2-DA Regression Vector Profile Comparison Across Toxicity Classes\n'
              f'Dataset Directory: {funct2}', fontsize=14, fontweight='bold', pad=15)
    
    # Map ONLY the feature names straight to the tick locations and align right to keep text clear
    plt.xticks(x_indices, chart_feature_names, rotation=45, ha='right', fontsize=10)
    plt.grid(axis='y', linestyle=':', alpha=0.5)
    
    # Force the chart legend box out of the way of data trends
    plt.legend(loc='best', frameon=True, shadow=True, fontsize=10)
    
    # 5. Clean, safe export block
    output_chart_path = f"{funct}/Regr_vec_PLS-Log_Multiclass_Named.png"
    plt.savefig(output_chart_path, dpi=300, bbox_inches="tight")
    plt.close()
    
    print(f"Named multiclass PLS regression coefficients chart successfully saved to: {output_chart_path}")
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
