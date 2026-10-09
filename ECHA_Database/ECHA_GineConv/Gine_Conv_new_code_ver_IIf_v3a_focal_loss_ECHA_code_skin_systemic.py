import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINEConv, global_mean_pool
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score, classification_report, confusion_matrix

# ============================================================
# 1. CONFIGURATION
# ============================================================
SEED = 42
BATCH_SIZE = 32
VALIDATION_SIZE = 0.20
LEARNING_RATE = 0.0005
WEIGHT_DECAY = 5e-6
MAX_EPOCHS = 250
HIDDEN_DIM = 64 # for ECHA, but for PubChem it should be 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)

# ============================================================
# 2. REPRODUCIBILITY
# ============================================================
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    


# ============================================================
# 3. ENDPOINT CONFIGURATION
# ============================================================
ENDPOINT_CONFIG = {
    "skin_local": {
        "target_column": "band_skin_local",
        "classes": ["n.a.", "A", "B", "C", "D", "E"]
    },
    "inhalation": {
        "target_column": "band_inhal",
        "classes": ["n.a.", "B", "C", "D", "E"]
    },
    "skin_systemic": {
        "target_column": "band_skin_sys",
        "classes": ["n.a.", "B", "C", "D", "E"]
    },
    "eye": {
        "target_column": "band_eye",
        "classes": ["B", "C", "D", "E"],
        "remove": ["n.a."]
    }
}
#CURRENT_ENDPOINT = "skin_local"
#CURRENT_ENDPOINT = "inhalation"
#CURRENT_ENDPOINT = "eye"
CURRENT_ENDPOINT = "skin_systemic"
endpoint = ENDPOINT_CONFIG[CURRENT_ENDPOINT]
class_names = endpoint["classes"]
number_of_classes = len(class_names)
print("Endpoint:", CURRENT_ENDPOINT)
print("Target column:", endpoint["target_column"])
print("Classes:", class_names)
print("Number of classes:", number_of_classes)


# ============================================================
# 4. LOAD MOLECULAR DATA
# ============================================================
df = pd.read_csv("With_Also_GHS_Classes_Sol_Phase_4_ready_for_II_regression_After_Curation_step_4_on_14_08_2026.csv")
df.drop_duplicates(subset=["CID"], inplace=True)
df.reset_index(drop=True, inplace=True)
print("Number of compounds:", len(df))


assert "standard_smiles" in df.columns
assert "CID" in df.columns


# ============================================================
# 5. LOAD ECHA TARGET DATA
# ============================================================
Yuk = pd.read_csv("2801_Yuk_ECHA.csv")
print("Yuk shape:", Yuk.shape)
print("Yuk columns:")
print(Yuk.columns.tolist())


# ============================================================
# 6. MERGE MOLECULAR DATA WITH ECHA TARGETS
# ============================================================
assert "CID" in Yuk.columns
target_column = endpoint["target_column"]
master = df[
        ["CID", "standard_smiles"]
    ].merge(
        Yuk[
            ["CID", target_column]
        ],
        on="CID",
        how="inner",
        validate="one_to_one")

print("Merged dataset:", master.shape)


assert len(master) == len(df)


# ============================================================
# 7. CONSTRUCT ENDPOINT-SPECIFIC TARGET
# ============================================================
assert target_column in master.columns
print("\nRaw endpoint distribution:")
print(master[target_column].value_counts(dropna=False))
if "remove" in endpoint:
    master = master[~master[target_column].isin(endpoint["remove"])].copy()
    master.reset_index(drop=True, inplace=True)

label_to_int = {
    label: i
    for i, label in enumerate(class_names)
}
int_to_label = {
    i: label
    for label, i in label_to_int.items()
}
print("\nLabel mapping:")
print(label_to_int)
master["target"] = master[target_column].map(label_to_int)
if master["target"].isna().any():
    print("Unexpected labels:")
    print(master.loc[master["target"].isna(), target_column].value_counts())
    raise ValueError("Target contains labels not defined in ENDPOINT_CONFIG.")

master["target"] = master["target"].astype(int)
print("\nFinal target distribution:")
print(master["target"].value_counts().sort_index())


# ============================================================
# 8. and 9. TRAIN-VAL-TEST SPLIT
# ============================================================

fold = 5
if CURRENT_ENDPOINT != "eye":
    optimal_AD_test_split = 4
else:
    optimal_AD_test_split = 1

print("Optimal AD test split:", optimal_AD_test_split)
all_indices = np.arange(len(master))
test_idx = all_indices[all_indices % fold == optimal_AD_test_split]
development_idx = all_indices[all_indices % fold != optimal_AD_test_split]
train_idx, val_idx = train_test_split(
    development_idx,
    test_size=VALIDATION_SIZE,
    random_state=SEED,
    stratify=master.loc[development_idx, "target"]
)


# ============================================================
# 10. SMILES → PYTORCH GEOMETRIC GRAPH (REPLACEMENT BLOCK)
# ============================================================
def smiles_to_pyg_data(smiles, target=None, cid=None):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    # Define standard vocabularies for one-hot mapping
    allowed_atoms = [6, 7, 8, 9, 15, 16, 17, 35, 53] # C, N, O, F, P, S, Cl, Br, I
    allowed_degrees = [0, 1, 2, 3, 4, 5]
    allowed_hybridizations = [
        Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3
    ]
    atom_features = []
    for atom in mol.GetAtoms():
        # 1. One-hot atomic number (plus 'Unknown' fallback)
        num = atom.GetAtomicNum()
        atom_type_oh = [int(num == x) for x in allowed_atoms]
        atom_type_oh.append(int(num not in allowed_atoms))
        # 2. One-hot degree
        deg = atom.GetDegree()
        deg_oh = [int(deg == x) for x in allowed_degrees]
        deg_oh.append(int(deg not in allowed_degrees))
        # 3. Structural and electronic indicators
        formal_charge = [atom.GetFormalCharge()]
        total_h = [atom.GetTotalNumHs()]
        is_aromatic = [int(atom.GetIsAromatic())]
        in_ring = [int(atom.IsInRing())]
        # 4. One-hot hybridization
        hyb = atom.GetHybridization()
        hyb_oh = [int(hyb == x) for x in allowed_hybridizations]
        hyb_oh.append(int(hyb not in allowed_hybridizations))
        # Combine into a single feature vector
        features = atom_type_oh + deg_oh + formal_charge + total_h + is_aromatic + in_ring + hyb_oh
        atom_features.append(features)
    x = torch.tensor(atom_features, dtype=torch.float)
    # Note: Ensure you update your input dimensions (num_node_features) in Section 13/16!
    # The new feature vector length will be 10 + 7 + 1 + 1 + 1 + 1 + 4 = 25 dimensions.
    edge_indices = []
    edge_features = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        bond_type = bond.GetBondType()
        bond_feature = [
            float(bond_type == Chem.BondType.SINGLE),
            float(bond_type == Chem.BondType.DOUBLE),
            float(bond_type == Chem.BondType.TRIPLE),
            float(bond_type == Chem.BondType.AROMATIC),
            float(bond.GetIsConjugated())
        ]
        edge_indices.append([i, j])
        edge_features.append(bond_feature)
        edge_indices.append([j, i])
        edge_features.append(bond_feature)
    if len(edge_indices) > 0:
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_features, dtype=torch.float)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 5), dtype=torch.float)
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    if target is not None:
        data.y = torch.tensor(target, dtype=torch.long)
    if cid is not None:
        data.cid = cid
    return data


# ============================================================
# 11. BUILD ALL GRAPHS
# ============================================================
all_graphs = {}
invalid_molecules = []
for idx, row in master.iterrows():
    graph = smiles_to_pyg_data(
        smiles=row["standard_smiles"],
        target=int(row["target"]),
        cid=row["CID"]
    )
    if graph is None:
        invalid_molecules.append({
            "index": idx,
            "CID": row["CID"],
            "standard_smiles": row["standard_smiles"]
        })
    else:
        all_graphs[idx] = graph

print(f"Successfully converted: {len(all_graphs)} / {len(master)}")
print(f"Invalid SMILES: {len(invalid_molecules)}")

assert len(all_graphs) == len(master)

# ============================================================
# 12. CLASS WEIGHTS & LOSS CONFIGURATION
# ============================================================
y_train = master.loc[train_idx, "target"].to_numpy()
class_counts = np.bincount(y_train, minlength=number_of_classes)
if np.any(class_counts == 0):
    missing_classes = np.where(class_counts == 0)[0]
    raise ValueError(f"Training set contains no samples for classes: {missing_classes}")

class_weights = len(y_train) / (number_of_classes * class_counts)
class_weights = np.sqrt(class_weights) ### as v3a, v3 does not contain this line! 
class_weights = torch.tensor(class_weights, dtype=torch.float, device=DEVICE)

print("Training class counts:", class_counts)
print("Class weights:", class_weights.cpu().numpy())

class FocalLoss(torch.nn.Module):
    def __init__(self, alpha=None, gamma=1.0, reduction="mean"): # For ECHA it is 1.0, while for PubChemit is 2.0
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    def forward(self, logits, targets):
        log_probs = F.log_softmax(logits, dim=1)
        # Safely extract the log probabilities of the true target classes
        log_pt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()
        # Core focal loss calculation (unweighted sample space)
        loss = -(1.0 - pt).pow(self.gamma) * log_pt
        # Apply class balancing weights scaling externally to protect pt calculations
        if self.alpha is not None:
            loss = loss * self.alpha[targets]
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss

criterion = FocalLoss(alpha=class_weights, gamma=1.0)  # For ECHA it is 1.0, while for PubChem it is 2.0


# ============================================================
# 13. GINE MODEL (STABILIZED FOR SMALLER DATASETS USING LAYERNORM) ################################################################## CRUCIAL FOR ECHA, AND NOT USABLE FOR PUBCHEM!!!
# ============================================================
from torch_geometric.nn import LayerNorm # Imported for small batch safety

class MoleculeClassifier(torch.nn.Module):
    def __init__(self, num_node_features, num_edge_features, num_classes, hidden_dim=HIDDEN_DIM, dropout_rate=0.3):
        super().__init__()        
        # GINE Conv 1 + LayerNorm
        self.conv1 = GINEConv(
            torch.nn.Sequential(
                torch.nn.Linear(num_node_features, hidden_dim),
                LayerNorm(hidden_dim), # Safe for small batch sizes
                torch.nn.ReLU(),
                torch.nn.Linear(hidden_dim, hidden_dim)
            ), edge_dim=num_edge_features
        )
        self.ln1 = LayerNorm(hidden_dim)        
        # GINE Conv 2 + LayerNorm
        self.conv2 = GINEConv(
            torch.nn.Sequential(
                torch.nn.Linear(hidden_dim, hidden_dim),
                LayerNorm(hidden_dim), # Safe for small batch sizes
                torch.nn.ReLU(),
                torch.nn.Linear(hidden_dim, hidden_dim)
            ), edge_dim=num_edge_features
        )
        self.ln2 = LayerNorm(hidden_dim)        
        self.dropout = torch.nn.Dropout(p=dropout_rate)
        self.classifier = torch.nn.Linear(hidden_dim, num_classes)
    def forward(self, x, edge_index, edge_attr, batch):
        # Layer 1
        x = self.conv1(x, edge_index, edge_attr)
        x = self.ln1(x)
        x = F.relu(x)
        x = self.dropout(x)        
        # Layer 2
        x = self.conv2(x, edge_index, edge_attr)
        x = self.ln2(x)
        x = F.relu(x)
        x = self.dropout(x)        
        # Pool to graph-level representation
        x = global_mean_pool(x, batch)
        return self.classifier(x)

############################################################################################################# CRUCIAL FOR ECHA, AND NOT USABLE FOR PUBCHEM!!!

# ============================================================
# 14. BUILD GRAPH DATASETS
# ============================================================
train_graphs = [all_graphs[idx] for idx in train_idx]
val_graphs = [all_graphs[idx] for idx in val_idx]
test_graphs = [all_graphs[idx] for idx in test_idx]
print("Training graphs:", len(train_graphs))
print("Validation graphs:", len(val_graphs))
print("External test graphs:", len(test_graphs))


# ============================================================
# 15. DATA LOADERS
# ============================================================
train_loader = DataLoader(train_graphs, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_graphs, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_graphs, batch_size=BATCH_SIZE, shuffle=False)
train_eval_loader = DataLoader(train_graphs, batch_size=BATCH_SIZE, shuffle=False)



# ============================================================
# 16. MODEL INITIALIZATION
# ============================================================
num_node_features = 25
num_edge_features = 5
model = MoleculeClassifier(
    num_node_features=num_node_features,
    num_edge_features=num_edge_features,
    num_classes=number_of_classes,
    hidden_dim=HIDDEN_DIM
).to(DEVICE)
print(model)



# ============================================================
# 17. FORWARD-PASS SANITY CHECK
# ============================================================
# Assertions suggested by external review to guarantee graph tensor data integrity
assert len(train_graphs) > 0, "Training graph list is empty!"
assert len(val_graphs) > 0, "Validation graph list is empty!"
assert len(test_graphs) > 0, "External test graph list is empty!"

batch = next(iter(train_loader)).to(DEVICE)

# Structural dimensions validation
assert batch.x.ndim == 2, "Node feature tensor must be 2D [Total Nodes x Features]"
assert batch.x.shape[1] == 25, f"Expected 25 node features, got {batch.x.shape[1]}"
assert batch.edge_attr.shape[1] == 5, f"Expected 5 edge features, got {batch.edge_attr.shape[1]}"
assert batch.y.ndim == 1, "Target tensor must be 1D"
assert batch.y.shape[0] == batch.num_graphs, "Target tensor row count must equal the number of graphs in batch"

with torch.no_grad():
    logits = model(
        batch.x,
        batch.edge_index,
        batch.edge_attr,
        batch.batch
    )

# Numeric and shape validation
print("Batch graphs:", batch.num_graphs)
print("Node tensor:", batch.x.shape)
print("Edge index:", batch.edge_index.shape)
print("Edge attributes:", batch.edge_attr.shape)
print("Logits:", logits.shape)

assert logits.shape == (batch.num_graphs, number_of_classes), f"Logits shape mismatch: {logits.shape}"
assert torch.isfinite(logits).all(), "Logits contain NaNs or infinite values! Check input data or initialization."

print("FORWARD PASS & DATA INTEGRITY SUCCESSFUL.")



# ============================================================
# 18. OPTIMIZER
# ============================================================
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY)



# ============================================================
# 19. TRAINING FUNCTION
# ============================================================
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    running_loss = 0.0
    total_graphs = 0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        logits = model(
            batch.x,
            batch.edge_index,
            batch.edge_attr,
            batch.batch
        )
        loss = criterion(logits, batch.y)
        loss.backward()
        optimizer.step()
        n = batch.num_graphs
        running_loss += loss.item() * n
        total_graphs += n
    return running_loss / total_graphs



# ============================================================
# 20. PREDICTION FUNCTION
# ============================================================
def predict_gcn(model, loader, device):
    model.eval()
    all_predictions = []
    all_probabilities = []
    all_true = []
    all_cids = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(
                batch.x,
                batch.edge_index,
                batch.edge_attr,
                batch.batch
            )
            probabilities = torch.softmax(logits, dim=1)
            predictions = torch.argmax(probabilities, dim=1)
            all_predictions.extend(predictions.cpu().numpy())
            all_probabilities.append(probabilities.cpu().numpy())
            all_true.extend(batch.y.cpu().numpy())
            if hasattr(batch, "cid"):
                all_cids.extend(batch.cid)
    all_probabilities = np.vstack(all_probabilities)
    return (
        np.asarray(all_true),
        np.asarray(all_predictions),
        all_probabilities,
        all_cids
    )



# ============================================================
# 21. TRAINING WITH VALIDATION & TRACKING
# ============================================================
from sklearn.metrics import roc_auc_score
import copy

num_epochs = 250
patience = 20
best_val_loss = float('inf') # Track loss to prevent probability distortion
best_val_auc = 0.0
patience_counter = 0
best_model_state = None
print("\n" + "=" * 70)
print("STARTING TRAINING LOOP WITH COMPREHENSIVE MONITORING")
print("=" * 70)

for epoch in range(1, num_epochs + 1):
    # 1. Train for one epoch (Using your Focal Loss criterion)
    train_loss = train_one_epoch(model, train_loader, optimizer, criterion, DEVICE)    
    # 2. Get predictions and probabilities from the validation set
    val_true, _, val_prob, _ = predict_gcn(model, val_loader, DEVICE)    
    # 3. Calculate validation loss manually to monitor Focal Loss convergence stability
    val_loss = 0.0
    total_val_graphs = 0
    model.eval()
    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(DEVICE)
            logits = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            # Re-evaluate using our exact custom criterion
            loss = criterion(logits, batch.y)
            val_loss += loss.item() * batch.num_graphs
            total_val_graphs += batch.num_graphs
    average_val_loss = val_loss / total_val_graphs
    # 4. Calculate Macro-averaged One-vs-Rest ROC AUC
    val_auc = roc_auc_score(
        val_true, 
        val_prob, 
        multi_class='ovr', 
        average='macro'
    )    
    # 5. Hybrid Early Stopping Logic: Prioritize Macro AUC, use loss as tie-breaker
    # This prevents early stopping on an overfitted model with artificial AUC rankings
    if val_auc > best_val_auc or (np.isclose(val_auc, best_val_auc, atol=1e-4) and average_val_loss < best_val_loss):
        best_val_auc = val_auc
        best_val_loss = average_val_loss
        best_model_state = copy.deepcopy(model.state_dict()) # Safe, deep duplication
        patience_counter = 0
    else:
        patience_counter += 1        
    # Log progress every 10 epochs or on the first/last steps
    if epoch % 10 == 0 or epoch == 1:
        print(f"Epoch {epoch:3d} | Train Loss: {train_loss:.5f} | Val Loss: {average_val_loss:.5f} | Val ROC-AUC: {val_auc:.4f}")        
    # Trigger early stop if validation performance plateaus
    if patience_counter >= patience:
        print(f"\n Early stopping triggered at epoch {epoch}. Best Val ROC-AUC attained: {best_val_auc:.4f}")
        break

# Restore the best performing model weights before evaluation
if best_model_state is not None:
    model.load_state_dict(best_model_state)
    print("\nBest validation model weights successfully restored.")
else:
    print("\nWarning: No model checkpoint was saved. Using final epoch weights.")

# Restore best weights before running final evaluation on External Test
model.to(DEVICE)



# ============================================================
# 22. MULTICLASS EVALUATION
# ============================================================
def evaluate_multiclass(y_true, y_pred, y_prob, dataset_name, class_names):
    labels = list(range(len(class_names)))
    results = {}
    results["Dataset"] = dataset_name
    results["Accuracy"] = accuracy_score(y_true, y_pred)
    results["Balanced Accuracy"] = balanced_accuracy_score(y_true, y_pred)
    results["Macro F1"] = f1_score(y_true, y_pred, average="macro", zero_division=0)
    results["Weighted F1"] = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    results["Macro Precision"] = precision_score(y_true, y_pred, average="macro", zero_division=0)
    results["Macro Recall"] = recall_score(y_true, y_pred, average="macro", zero_division=0)
    results["ROC-AUC OvR Macro"] = roc_auc_score(
        y_true,
        y_prob,
        multi_class="ovr",
        average="macro"
    )
    print("\n" + "=" * 70)
    print(dataset_name)
    print("=" * 70)
    for key, value in results.items():
        if key != "Dataset":
            print(f"{key}: {value:.4f}")
    print("\nClassification report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=class_names,
            digits=4,
            zero_division=0
        )
    )
    print("Confusion matrix:")
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    print(cm)
    return results, cm



# ============================================================
# 23. FINAL PREDICTIONS USING BEST VALIDATION MODEL
# ============================================================
# Clear any remaining GPU/CPU cache fragments before final evaluation
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# Explicitly re-run fresh evaluations using the restored model weights
y_train_gcn, prediction_train_gcn, prediction_train_gcn_prob, train_cids = predict_gcn(
    model, train_eval_loader, DEVICE
)
y_val_gcn, prediction_val_gcn, prediction_val_gcn_prob, val_cids = predict_gcn(
    model, val_loader, DEVICE
)
y_test_gcn, prediction_test_gcn, prediction_test_gcn_prob, test_cids = predict_gcn(
    model, test_loader, DEVICE
)


# ============================================================
# 24. EVALUATE TRAINING, VALIDATION AND EXTERNAL TEST SETS
# ============================================================
results_train_gcn, cm_train_gcn = evaluate_multiclass(
    y_train_gcn,
    prediction_train_gcn,
    prediction_train_gcn_prob,
    "GCN - TRAINING SET",
    class_names
)
results_val_gcn, cm_val_gcn = evaluate_multiclass(
    y_val_gcn,
    prediction_val_gcn,
    prediction_val_gcn_prob,
    "GCN - VALIDATION SET",
    class_names
)
results_test_gcn, cm_test_gcn = evaluate_multiclass(
    y_test_gcn,
    prediction_test_gcn,
    prediction_test_gcn_prob,
    "GCN - EXTERNAL TEST SET",
    class_names
)

# ============================================================
# 25. SAVE PREDICTIONS
# ============================================================
prob_columns = [
    f"Class_{i}_prob"
    for i in range(number_of_classes)
]
test_output_gcn = pd.DataFrame({
    "CID": test_cids,
    "y_true": y_test_gcn,
    "y_pred": prediction_test_gcn
})
test_output_gcn["y_true_label"] = [
    int_to_label[x]
    for x in y_test_gcn
]
test_output_gcn["y_pred_label"] = [
    int_to_label[x]
    for x in prediction_test_gcn
]
for i, col in enumerate(prob_columns):
    test_output_gcn[col] = prediction_test_gcn_prob[:, i]
test_output_gcn.to_csv(
    f"GCN_ECHA_FOCAL_LOSS_{CURRENT_ENDPOINT}_external_test_predictions_model_IIf_v3a.csv",
    index=False)


# ============================================================
# 26. SAVE EVALUATIONS
# ============================================================
results_summary_gcn = pd.DataFrame([
    results_train_gcn,
    results_val_gcn,
    results_test_gcn
])
print("\n" + "=" * 70)
print("GCN PERFORMANCE SUMMARY")
print("=" * 70)
print(results_summary_gcn.to_string(index=False))

output_file_path = f"gcn_ECHA_evaluation_report_FOCAL_LOSS_Model_IIf_for_{CURRENT_ENDPOINT}_v3a.txt"

with open(output_file_path, "w", encoding="utf-8") as f:
    f.write("============================================================\n")
    f.write("GCN MODEL FINAL EVALUATION REPORT\n")
    f.write("============================================================\n\n")
    f.write("### GCN PERFORMANCE SUMMARY ###\n")
    f.write(results_summary_gcn.to_string(index=False))
    f.write("\n\n")
    f.write("-" * 60 + "\n\n")
    # --- TRAINING SET ---
    f.write("### GCN - TRAINING SET ###\n")
    f.write(f"Results:\n{results_train_gcn}\n\n")
    f.write("Confusion Matrix (Rows=True, Columns=Predicted):\n")
    cm_train_df = pd.DataFrame(cm_train_gcn, index=class_names, columns=class_names)
    f.write(cm_train_df.to_string())
    f.write("\n\n" + "-" * 60 + "\n\n")
    # --- VALIDATION SET ---
    f.write("### GCN - VALIDATION SET ###\n")
    f.write(f"Results:\n{results_val_gcn}\n\n")
    f.write("Confusion Matrix (Rows=True, Columns=Predicted):\n")
    cm_val_df = pd.DataFrame(cm_val_gcn, index=class_names, columns=class_names)
    f.write(cm_val_df.to_string())
    f.write("\n\n" + "-" * 60 + "\n\n")
    # --- EXTERNAL TEST SET ---
    f.write("### GCN - EXTERNAL TEST SET ###\n")
    f.write(f"Results:\n{results_test_gcn}\n\n")
    f.write("Confusion Matrix (Rows=True, Columns=Predicted):\n")
    cm_test_df = pd.DataFrame(cm_test_gcn, index=class_names, columns=class_names)
    f.write(cm_test_df.to_string())
    f.write("\n\n============================================================\n")

print(f"Evaluation report successfully saved to {output_file_path}")


# ============================================================
# 30. SAVE MODEL (WITH FOCAL LOSS METADATA)
# ============================================================
model_file_path = f"ECHA_Molecule_GINE_multiclass_FOCAL_LOSS_model_IIf_for_{CURRENT_ENDPOINT}_v3a.pt"
torch.save(
    {
        "endpoint": CURRENT_ENDPOINT,
        "model_state_dict": model.state_dict(),
        "num_node_features": num_node_features,
        "num_edge_features": num_edge_features,
        "num_classes": number_of_classes,
        "hidden_dim": HIDDEN_DIM,
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "num_epochs": MAX_EPOCHS,
        "optimal_AD_test_split": optimal_AD_test_split,
        
        # --- NEW LOSS METADATA ---
        "loss_type": "FocalLoss",
        "focal_gamma": criterion.gamma,
        "class_weights": class_weights.cpu().numpy()  # Saved as NumPy array for easy reading later
    },
    model_file_path
)
print("\n" + "=" * 70)
print("GCN PIPELINE COMPLETE")
print("=" * 70)
print("Saved:")
print(f"  {f'GCN_ECHA_FOCAL_LOSS_{CURRENT_ENDPOINT}_external_test_predictions_model_IIf_v3a.csv'}")
print(f"  {output_file_path}")
print(f"  {model_file_path}")


# ============================================================
# 31. LOAD MODEL & RUN INFERENCE ON NEW SAMPLES
# ============================================================
def deploy_model_inference(model_path, new_smiles_list, device=DEVICE):
    """
    Loads a saved GCN checkpoint and predicts hazard bands for new SMILES strings.
    """
    print("\n" + "=" * 70)
    print("RUNNING INFERENCE DEPLOYMENT WORKFLOW")
    print("=" * 70)
    # 1. Load the dictionary metadata safely
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Saved model file not found at: {model_path}")
    checkpoint = torch.load(model_path, map_location=device)
    print(f"Successfully loaded checkpoint: {model_path}")
    print(f"Target Endpoint: {checkpoint['endpoint']}")
    print(f"Loss configuration: {checkpoint.get('loss_type', 'Standard')} (Gamma: {checkpoint.get('focal_gamma', 'N/A')})")
    # 2. Re-instantiate the model structure dynamically from metadata
    inference_model = MoleculeClassifier(
        num_node_features=checkpoint["num_node_features"],
        num_edge_features=checkpoint["num_edge_features"],
        num_classes=checkpoint["num_classes"],
        hidden_dim=checkpoint["hidden_dim"]
    ).to(device)
    # 3. Load the raw weights and set model to evaluation mode
    inference_model.load_state_dict(checkpoint["model_state_dict"])
    inference_model.eval()
    # 4. Convert your list of raw SMILES strings into graph structures
    inference_graphs = []
    valid_smiles_tracking = []
    for idx, smiles in enumerate(new_smiles_list):
        # Re-uses your graph translation method from Section 10
        graph_data = smiles_to_pyg_data(smiles, target=None, cid=idx)
        if graph_data is None:
            print(f" Warning: Skipping invalid SMILES at index {idx}: {smiles}")
            continue
        inference_graphs.append(graph_data)
        valid_smiles_tracking.append(smiles)
    if len(inference_graphs) == 0:
        print(" Error: No valid molecular structures found to run inference on.")
        return None
    # 5. Pack into a batch data loader (No shuffling needed)
    inference_loader = DataLoader(inference_graphs, batch_size=256, shuffle=False)
    # 6. Execute forward pass predictions
    all_predicted_ints = []
    all_probabilities = []
    with torch.no_grad():
        for batch in inference_loader:
            batch = batch.to(device)
            logits = inference_model(
                batch.x,
                batch.edge_index,
                batch.edge_attr,
                batch.batch
            )
            probabilities = torch.softmax(logits, dim=1)
            predictions = torch.argmax(probabilities, dim=1)
            all_predicted_ints.extend(predictions.cpu().numpy())
            all_probabilities.append(probabilities.cpu().numpy())
    all_probabilities = np.vstack(all_probabilities)
    # 7. Convert integer predictions back to original string classes (A, B, C, D, E, n.a.)
    # Map back dynamically based on saved class sizes using current endpoints format
    predicted_labels = [class_names[idx] for idx in all_predicted_ints]
    # 8. Organize cleanly into a final summary dataframe
    inference_results = pd.DataFrame({
        "SMILES": valid_smiles_tracking,
        "Predicted_Class_Int": all_predicted_ints,
        "Predicted_Hazard_Band": predicted_labels
    })
    # Append the respective prediction probability matrix details
    for i in range(checkpoint["num_classes"]):
        inference_results[f"Probability_Class_{class_names[i]}"] = all_probabilities[:, i]   
    print(f"Inference complete! Evaluated {len(inference_results)} compounds.")
    return inference_results


# --- EXAMPLE WORKFLOW USAGE ---
# To test your new pipeline out, uncomment the lines below:
# example_smiles = [
#     "CCO",                  # Ethanol
#     "CC(=O)Oc1ccccc1C(=O)O"  # Aspirin
# ]
# results_df = deploy_model_inference(model_file_path, example_smiles)
# print(results_df.head())

# ============================================================
# 50. AUTOMATIC POST-PROCESSING METRICS SHELL COMPILATION
# ============================================================
import subprocess

print("\nExecuting downstream balanced metric calculations script...")
try:
    subprocess.run([
        "python3", "update_report_metrics_3.py",
        os.path.join(output_directory, f"gcn_ECHA_evaluation_report_FOCAL_LOSS_Model_IIf_for_{CURRENT_ENDPOINT}_v3a.txt"),
        os.path.join(output_directory, "output_report_with_metrics_3.txt")
    ], check=True)
    print("✨ Post-processing success! Final metrics compiled at final_updated_summary.csv")
except Exception as e:
    print(f"❌ Automation shell failed to trigger: {str(e)}")

