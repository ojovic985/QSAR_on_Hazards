
# ============================================================
# ONE-STAGE GCN FOR PubChem HAZARD-BAND PREDICTION (UPDATED)
# ============================================================
import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
from rdkit import Chem
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINEConv, global_mean_pool
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

# ============================================================
# 2. CONFIGURATION (SCALED FOR 213K COMPONENT VOLUMES)
# ============================================================
SEED = 42
BATCH_SIZE = 32        # Expanded for full GPU vectorization pipeline speeds
VALIDATION_SIZE = 0.20
MAX_EPOCHS = 250         
LEARNING_RATE = 0.0005   
WEIGHT_DECAY = 1e-4      # Lowered decay matching large dataset footprint stabilization
HIDDEN_DIM = 256         # Deepened capacity to capture macro functional groups
DROPOUT_RATE = 0.30
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 70)
print("PRODUCTION ONE-STAGE PUBCHEM LARGE-SCALE PIPELINE")
print("=" * 70)
print("Device:", DEVICE)


# ============================================================
# 3. REPRODUCIBILITY
# ============================================================
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ============================================================
# 4. ENDPOINT CONFIGURATION
# ============================================================
ENDPOINT_CONFIG = {
    "skin_local": {"target_column": "band_skin_local"},
    "inhalation": {"target_column": "band_inhal"},
    "skin_systemic": {"target_column": "band_skin_sys"},
    "eye": {"target_column": "band_eye"}
}
CURRENT_ENDPOINT = "skin_systemic"
endpoint = ENDPOINT_CONFIG[CURRENT_ENDPOINT]
target_column = endpoint["target_column"]

print("\nEndpoint:", CURRENT_ENDPOINT)
print("Target column:", target_column)

# ============================================================
# 5. FILES
# ============================================================
MOLECULAR_FILE = "simplified_With_Also_GHS_Classes_Sol_Phase_4_ready_for_II_regression_After_Curation_step_4_on_14_08_2026.csv"
HAZARD_FILE = "2801_Yuk_ECHA.csv"

# ============================================================
# 6. LOAD DATA
# ============================================================
df = pd.read_csv(MOLECULAR_FILE)
Yuk = pd.read_csv(HAZARD_FILE)

print("\nMolecular dataset:", df.shape)
print("Hazard dataset:", Yuk.shape)

# ============================================================
# 7. IDENTIFY SMILES COLUMN
# ============================================================
expected_smiles_column = ["standard_smiles"]
smiles_column = None
for col in expected_smiles_column:
    if col in df.columns:
        smiles_column = col
        break
if smiles_column is None:
    raise ValueError("No SMILES column found.")

print("SMILES column:", smiles_column)

# ============================================================
# 8. REMOVE DUPLICATE CID
# ============================================================
if "CID" not in df.columns or "CID" not in Yuk.columns:
    raise ValueError("CID column not found.")

df["CID"] = df["CID"].astype(int)
Yuk["CID"] = Yuk["CID"].astype(int)
df = df.drop_duplicates(subset=["CID"]).reset_index(drop=True)

# ============================================================
# 9. MERGE MOLECULAR DATA + HAZARD TARGET
# ============================================================
master = df[["CID", smiles_column]].merge(
    Yuk[["CID", target_column]],
    on="CID",
    how="inner",
    validate="one_to_one"
)
print("\nMerged dataset:", master.shape)

# ============================================================
# 10. REMOVE INVALID / MISSING TARGETS
# ============================================================
master = master.dropna(subset=[smiles_column, target_column]).copy()
master.reset_index(drop=True, inplace=True)

# ============================================================
# 11. RAW HAZARD-BAND DISTRIBUTION
# ============================================================
print("\nRaw hazard-band distribution:")
print(master[target_column].value_counts(dropna=False).sort_index())

# ============================================================
# 12. EYE-ENDPOINT RULE (UPDATED: CONVERT n.a. TO B)
# ============================================================
if CURRENT_ENDPOINT == "eye":
    na_mask = master[target_column] == "n.a."
    n_swapped = na_mask.sum()
    master.loc[na_mask, target_column] = "B"
    print(f"\n👁️ Eye endpoint: Converted {n_swapped} 'n.a.' observations into class 'B'.")

all_possible_bands = ["n.a.", "A", "B", "C", "D", "E"]
class_names = [x for x in all_possible_bands if x in master[target_column].unique()]
number_of_classes = len(class_names)

print("\nEndpoint Configured Natively:")
print("Classes present for training:", class_names)
print("Number of target classes:", number_of_classes)

ordinal_classes = class_names
NUM_ORDINAL_CLASSES = number_of_classes

# ============================================================
# 15. MOLECULAR GRAPH CONSTRUCTION
# ============================================================
from rdkit.Chem import Crippen
from rdkit.Chem import Lipinski

def smiles_to_pyg_data(smiles, target=None, cid=None):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    # 1. COMPUTE ELECTRONIC & PHYSICAL PROPERTY ARRAYS
    try:
        Chem.rdPartialCharges.ComputeGasteigerCharges(mol)
    except Exception:
        pass
    # Atom-level contributions to Molar Refractivity and LogP
    try:
        logp_contribs = Crippen.getAtomLogPContribs(mol)
        mr_contribs = Crippen.getAtomMRContribs(mol)
    except Exception:
        logp_contribs = [(0.0, 0.0)] * mol.GetNumAtoms()
        mr_contribs = [(0.0, 0.0)] * mol.GetNumAtoms()
    # 2. IDENTIFY STEREOCENTERS DYNAMICALLY
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    chiral_centers = dict(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
    # 3. STATIC CHEMICAL VOCABULARIES
    allowed_atoms = [5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53] # B, C, N, O, F, Si, P, S, Cl, Br, I
    allowed_degrees = [0, 1, 2, 3, 4, 5, 6]
    allowed_hybridizations = [
        Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3,
        Chem.rdchem.HybridizationType.SP3D,
        Chem.rdchem.HybridizationType.SP3D2
    ]
    # Track global H-bond indices using the official, robust factory system
    from rdkit.Chem import ChemicalFeatures
    from rdkit import RDConfig
    fdef_file = os.path.join(RDConfig.RDDataDir, 'BaseFeatures.fdef')
    feat_factory = ChemicalFeatures.BuildFeatureFactory(fdef_file)
    feats = feat_factory.GetFeaturesForMol(mol)
    
    hb_donors = []
    for f in feats:
        if f.GetFamily() == 'Donor':
            hb_donors.extend(list(f.GetAtomIds()))
    hb_acceptors = []
    for f in feats:
        if f.GetFamily() == 'Acceptor':
            hb_acceptors.extend(list(f.GetAtomIds()))
            
    atom_features = []
    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        # --- node 1: Basic Encoded Arrays (12 + 9 = 21 dim) ---
        num = atom.GetAtomicNum()
        atom_type_oh = [int(num == x) for x in allowed_atoms]
        atom_type_oh.append(int(num not in allowed_atoms))
        deg = atom.GetDegree()
        deg_oh = [int(deg == x) for x in allowed_degrees]
        deg_oh.append(int(deg not in allowed_degrees))
        # --- node 2: Deep Electronic & Valence (8 dim) ---
        try:
            gasteiger_charge = float(atom.GetProp('_GasteigerCharge'))
            if np.isnan(gasteiger_charge) or np.isinf(gasteiger_charge):
                gasteiger_charge = 0.0
        except Exception:
            gasteiger_charge = 0.0
        formal_charge = [atom.GetFormalCharge()]
        total_h = [atom.GetTotalNumHs()]
        # Safe 2026 C++ Enum mappings for Valence
        implicit_valence = [atom.GetValence(Chem.ValenceType.IMPLICIT)]
        explicit_valence = [atom.GetValence(Chem.ValenceType.EXPLICIT)]
        valence_delta = [explicit_valence[0] - implicit_valence[0]]
        # Continuous physical metrics
        atom_logp = [logp_contribs[idx][0]]
        atom_mr = [mr_contribs[idx][0]]
        # --- node 3: Geometric, Shape & Chirality (20 dim) ---
        is_aromatic = [int(atom.GetIsAromatic())]
        in_ring = [int(atom.IsInRing())]
        is_spiro = [int(atom.HasProp('_Spiro'))] # Spiro atom check
        is_bridgehead = [int(atom.HasProp('_Bridgehead'))] # Bridgehead junction check
        # Hydrogen bond parameters
        is_donor = [int(idx in hb_donors)]
        is_acceptor = [int(idx in hb_acceptors)]
        # Stereochemistry profile
        chiral_type = chiral_centers.get(idx, "")
        is_chiral_r = [int(chiral_type == "R")]
        is_chiral_s = [int(chiral_type == "S")]
        is_chiral_unassigned = [int(chiral_type == "?")]
        # Ring environments (Strain flags)
        in_ring_3 = [int(atom.IsInRingSize(3))]
        in_ring_4 = [int(atom.IsInRingSize(4))]
        in_ring_5 = [int(atom.IsInRingSize(5))]
        in_ring_6 = [int(atom.IsInRingSize(6))]
        hyb = atom.GetHybridization()
        hyb_oh = [int(hyb == x) for x in allowed_hybridizations]
        hyb_oh.append(int(hyb not in allowed_hybridizations))
        # --- UNIFIED NODE DIMENSIONALITY = 55 ---
        features = (
            atom_type_oh + deg_oh + 
            [gasteiger_charge] + formal_charge + total_h + implicit_valence + explicit_valence + valence_delta + atom_logp + atom_mr +
            is_aromatic + in_ring + is_spiro + is_bridgehead + is_donor + is_acceptor +
            is_chiral_r + is_chiral_s + is_chiral_unassigned + in_ring_3 + in_ring_4 + in_ring_5 + in_ring_6 + hyb_oh
        )
        atom_features.append(features)
    x = torch.tensor(atom_features, dtype=torch.float)
    # --- EDGE/BOND MATRIX: EXTENDED RING STRAIN & STEREO ---
    edge_indices = []
    edge_features = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        bond_type = bond.GetBondType()
        # Stereo configuration arrays
        stereo = bond.GetStereo()
        is_stereo_E = float(stereo == Chem.BondStereo.STEREOE)
        is_stereo_Z = float(stereo == Chem.BondStereo.STEREOZ)
        bond_feature = [
            float(bond_type == Chem.BondType.SINGLE),
            float(bond_type == Chem.BondType.DOUBLE),
            float(bond_type == Chem.BondType.TRIPLE),
            float(bond_type == Chem.BondType.AROMATIC),
            float(bond.GetIsConjugated()),
            float(bond.IsInRing()),
            is_stereo_E,
            is_stereo_Z,
            float(bond.IsInRingSize(3) or bond.IsInRingSize(4)), # Severe structural strain
            float(bond.IsInRingSize(5) or bond.IsInRingSize(6))  # Normal structural resonance
        ]
        # Map undirected coordinates
        edge_indices.append([i, j])
        edge_features.append(bond_feature)
        edge_indices.append([j, i])
        edge_features.append(bond_feature)
    if len(edge_indices) > 0:
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_features, dtype=torch.float)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 10), dtype=torch.float) # Aligned to 10 edge descriptors
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    if target is not None:
        data.y = torch.tensor(target, dtype=torch.long)
    if cid is not None:
        data.cid = cid
    return data

# ============================================================
# 16. BUILD ALL GRAPHS
# ============================================================
all_graphs = {}
invalid_molecules = []
for idx, row in master.iterrows():
    graph = smiles_to_pyg_data(row[smiles_column], cid=row["CID"])
    if graph is None:
        invalid_molecules.append({"index": idx, "CID": row["CID"], "SMILES": row[smiles_column]})
    else:
        all_graphs[idx] = graph

print(f"\nSuccessfully converted: {len(all_graphs)} / {len(master)}")
if len(all_graphs) != len(master):
    raise ValueError("Some molecules could not be converted.")

# ============================================================
# 17. GCN ENCODER (OPTIMIZED WITH HIGH-SPEED BATCHNORM1D)
# ============================================================
class GINEEncoder(nn.Module):
    def __init__(self, num_node_features, num_edge_features, hidden_dim=HIDDEN_DIM, dropout_rate=DROPOUT_RATE):
        super().__init__()
        self.conv1 = GINEConv(
            nn.Sequential(
                nn.Linear(num_node_features, hidden_dim),
                nn.BatchNorm1d(hidden_dim), # Multi-atom statistical normalization
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
            ), edge_dim=num_edge_features)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        
        self.conv2 = GINEConv(
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
            ), edge_dim=num_edge_features)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.dropout = nn.Dropout(p=dropout_rate)
    def forward(self, x, edge_index, edge_attr, batch):
        x = self.conv1(x, edge_index, edge_attr)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.conv2(x, edge_index, edge_attr)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = global_mean_pool(x, batch)
        return x

# ============================================================
# 19. ORDINAL MODEL
# ============================================================
class OrdinalGINEClassifier(nn.Module):
    def __init__(self, num_node_features, num_edge_features, num_classes):
        super().__init__()
        self.num_classes = num_classes
        self.encoder = GINEEncoder(num_node_features, num_edge_features)
        self.score = nn.Linear(HIDDEN_DIM, 1)
        self.threshold_base = nn.Parameter(torch.tensor(0.0))
        self.threshold_increments = nn.Parameter(torch.zeros(num_classes - 2))
    def get_thresholds(self):
        increments = F.softplus(self.threshold_increments)
        thresholds = torch.cat([
            self.threshold_base.view(1),
            self.threshold_base + torch.cumsum(increments, dim=0)
        ])
        return thresholds
    def forward(self, x, edge_index, edge_attr, batch):
        z = self.encoder(x, edge_index, edge_attr, batch)
        score = self.score(z).squeeze(-1)
        thresholds = self.get_thresholds()
        cumulative_logits = score.unsqueeze(1) - thresholds.unsqueeze(0)
        return cumulative_logits



# ============================================================
# 20. ORDINAL LOGIC HELPERS (SHAPE & WEIGHT ALIGNED)
# ============================================================
def ordinal_targets(y, num_classes):
    thresholds = torch.arange(num_classes - 1, device=y.device).unsqueeze(0)
    return (y.unsqueeze(1) > thresholds).float()

def ordinal_loss(cumulative_logits, y, num_classes, class_weights=None):
    targets = ordinal_targets(y, num_classes)
    loss_matrix = F.binary_cross_entropy_with_logits(cumulative_logits, targets, reduction='none')
    per_sample_loss = loss_matrix.mean(dim=1)
    if class_weights is not None:
        per_sample_loss = per_sample_loss * class_weights[y]
    return per_sample_loss.mean()

def ordinal_predict(cumulative_logits):
    cumulative_probabilities = torch.sigmoid(cumulative_logits)
    predictions = (cumulative_probabilities >= 0.5).sum(dim=1)
    return predictions.long()

# ============================================================
# 22. GRAPH DATASET HELPERS
# ============================================================
def make_graph_dataset(indices, labels=None):
    dataset = []
    for position, idx in enumerate(indices):
        graph = all_graphs[idx]
        graph_copy = graph.clone()
        if labels is not None:
            graph_copy.y = torch.tensor(int(labels[position]), dtype=torch.long)
        dataset.append(graph_copy)
    return dataset

# ============================================================
# 17a. SYSTEM HARDWARE & FORWARD PASS INTEGRITY CHECK
# ============================================================
assert len(all_graphs) > 0, "No molecular graphs are present in memory."

# FIXED: Removed old reference to non-existent binary model variable check
test_enc = GINEEncoder(num_node_features=47, num_edge_features=10).to(DEVICE)
test_ord = OrdinalGINEClassifier(num_node_features=47, num_edge_features=10, num_classes=NUM_ORDINAL_CLASSES).to(DEVICE)

raw_sample = next(iter(all_graphs.values()))
sample_graph = raw_sample.clone().to(DEVICE)
sample_batch = torch.zeros(sample_graph.x.shape[0], dtype=torch.long, device=DEVICE)

with torch.no_grad():
    z_out = test_enc(sample_graph.x, sample_graph.edge_index, sample_graph.edge_attr, sample_batch)
    assert z_out.ndim == 2 and z_out.shape[1] == HIDDEN_DIM, "Encoder embedding output dimensions mismatched."
    
    ord_logits = test_ord(sample_graph.x, sample_graph.edge_index, sample_graph.edge_attr, sample_batch)
    assert ord_logits.shape == (1, NUM_ORDINAL_CLASSES - 1), f"Expected ordinal matrix shape (1, {NUM_ORDINAL_CLASSES - 1}), got {ord_logits.shape}"

print("FORWARD PASS INTEGRITY SESSIONS COMPLETED: TENSOR CONFIGURATIONS VALIDATED.")

# ============================================================
# 24. TRAINING & EARLY STOPPING FUNCTION — ORDINAL (STAGE)
# ============================================================
def train_ordinal_model_with_early_stopping(
    model, 
    train_loader, 
    val_loader, 
    epochs=MAX_EPOCHS, 
    patience=20,
    class_weights=None
):
    optimizer = torch.optim.Adam(
        model.parameters(), 
        lr=LEARNING_RATE, 
        weight_decay=WEIGHT_DECAY
    )
    model.to(DEVICE)
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None
    print("\n--- Training Stage 2 (Ordinal GCN) ---")
    for epoch in range(1, epochs + 1):
        model.train()
        total_train_loss = 0.0
        for batch in train_loader:
            batch = batch.to(DEVICE)
            optimizer.zero_grad()
            cumulative_logits = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            loss = ordinal_loss(cumulative_logits, batch.y.long(), NUM_ORDINAL_CLASSES, class_weights=class_weights)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item() * batch.num_graphs
        mean_train_loss = total_train_loss / len(train_loader.dataset)
        
        model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(DEVICE)
                cumulative_logits = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
                val_loss_item = ordinal_loss(cumulative_logits, batch.y.long(), NUM_ORDINAL_CLASSES, class_weights=class_weights)
                total_val_loss += val_loss_item.item() * batch.num_graphs
        mean_val_loss = total_val_loss / len(val_loader.dataset)
        if mean_val_loss < best_val_loss:
            best_val_loss = mean_val_loss
            best_model_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"Stage 2 | Epoch {epoch:3d}/{epochs} | Train Loss: {mean_train_loss:.4f} | Val Loss: {mean_val_loss:.4f}")
        if patience_counter >= patience:
            print(f"-> Early stopping triggered at epoch {epoch}. Best Val Ordinal Loss: {best_val_loss:.4f}")
            break
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print("Best Stage 2 weights successfully restored.")
    return model

# ============================================================
# 26. PREDICTION — ORDINAL
# ============================================================
@torch.no_grad()
def predict_ordinal(model, loader):
    model.eval()
    predictions, probabilities, true_labels = [], [], []
    have_labels = True
    for batch in loader:
        batch = batch.to(DEVICE)
        output = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        cumulative_prob = torch.sigmoid(output)
        pred_class = (cumulative_prob >= 0.5).sum(dim=1)
        predictions.extend(pred_class.cpu().numpy())
        probabilities.extend(cumulative_prob.cpu().numpy())
        if have_labels:
            if getattr(batch, "y", None) is not None:
                true_labels.extend(batch.y.cpu().numpy())
            else:
                have_labels = False
    predictions = np.asarray(predictions)
    probabilities = np.asarray(probabilities)
    if have_labels and len(true_labels) == len(predictions):
        true_labels = np.asarray(true_labels)
    else:
        true_labels = np.full(len(predictions), np.nan)
    return true_labels, predictions, probabilities

# ============================================================
# 31. TRAIN / VALIDATION / TEST SPLIT MANAGEMENT
# ============================================================
fold = 5
optimal_test_split = 1 if CURRENT_ENDPOINT == "eye" else 4

all_indices = np.arange(len(master))
test_idx = all_indices[all_indices % fold == optimal_test_split]
development_idx = all_indices[all_indices % fold != optimal_test_split]

development_labels = master.loc[development_idx, target_column]
train_idx, val_idx = train_test_split(
    development_idx, test_size=VALIDATION_SIZE, random_state=SEED, stratify=development_labels
)

example_graph = next(iter(all_graphs.values()))
NUM_NODE_FEATURES = example_graph.x.shape[1]
NUM_EDGE_FEATURES = example_graph.edge_attr.shape[1]

# ============================================================
# 36. EXECUTE STAGE TRAINING & PREDICTION WITH EARLY STOPPING
# ============================================================
ordinal_mapping = {band: i for i, band in enumerate(ordinal_classes)}

def get_ordinal_labels(indices):
    labels_raw = master.loc[indices, target_column]
    mask = labels_raw.isin(ordinal_classes)
    selected_indices = np.asarray(indices)[mask.to_numpy()]
    selected_labels = labels_raw[mask].map(ordinal_mapping).to_numpy()
    return selected_indices, selected_labels

train_ord_idx, y_ord_train = get_ordinal_labels(train_idx)
val_ord_idx, y_ord_val = get_ordinal_labels(val_idx)
test_ord_idx, y_ord_test = get_ordinal_labels(test_idx)

train_ordinal_loader = DataLoader(make_graph_dataset(train_ord_idx, y_ord_train), batch_size=BATCH_SIZE, shuffle=True)
val_ordinal_loader = DataLoader(make_graph_dataset(val_ord_idx, y_ord_val), batch_size=BATCH_SIZE, shuffle=False)
test_ordinal_loader = DataLoader(make_graph_dataset(test_ord_idx, y_ord_test), batch_size=BATCH_SIZE, shuffle=False)

NUM_ORDINAL_CLASSES = len(ordinal_classes) 

ord_class_counts = np.bincount(y_ord_train, minlength=NUM_ORDINAL_CLASSES) 
ord_weights = len(y_ord_train) / (NUM_ORDINAL_CLASSES * ord_class_counts) 
CLASS_WEIGHTS = torch.tensor(ord_weights, dtype=torch.float, device=DEVICE) 
print("Global Balanced Class Weights:", CLASS_WEIGHTS.cpu().numpy()) 

ordinal_model = OrdinalGINEClassifier(NUM_NODE_FEATURES, NUM_EDGE_FEATURES, NUM_ORDINAL_CLASSES)

PATIENCE_VALUE = 20
ordinal_model = train_ordinal_model_with_early_stopping(
    ordinal_model, 
    train_ordinal_loader, 
    val_ordinal_loader, 
    epochs=MAX_EPOCHS, 
    patience=PATIENCE_VALUE, 
    class_weights=CLASS_WEIGHTS
)

# ============================================================
# 41. INTEGRATED ONE STAGE PREDICTION SYSTEM
# ============================================================
def single_stage_ordinal_prediction(indices, ordinal_model):
    """Generates pure single-stage predictions, returning an export dictionary 
    structurally aligned with the summary table generators.
    """
    loader = DataLoader(make_graph_dataset(indices), batch_size=BATCH_SIZE, shuffle=False)
    _, pred_ord, prob_ord = predict_ordinal(ordinal_model, loader)
    final_labels = [ordinal_classes[int(p)] for p in pred_ord]
    return {
        "final_labels": np.asarray(final_labels),
        "ordinal_pred": pred_ord,
        "ordinal_prob": prob_ord
    }

final_train = single_stage_ordinal_prediction(train_idx, ordinal_model)
final_val = single_stage_ordinal_prediction(val_idx, ordinal_model)
final_test = single_stage_ordinal_prediction(test_idx, ordinal_model)


# ============================================================
# 44. FINAL EVALUATION CONFIGURATION
# ============================================================
print("\n" + "=" * 70)
print("FINAL EVALUATION CONFIGURATION")
print("=" * 70)
print("Stage 1: ACTIVE — Pure Single-Stage Ordinal GCN Mapping")

def final_metrics(indices, result):
    y_true_labels = master.loc[indices, target_column].to_numpy()
    y_pred_labels = result["final_labels"]
    
    if len(y_true_labels) != len(y_pred_labels):
        raise ValueError("Length mismatch in final evaluation.")
        
    classes = [c for c in all_possible_bands if (c in y_true_labels or c in y_pred_labels)]
    
    accuracy = accuracy_score(y_true_labels, y_pred_labels)
    balanced_accuracy = balanced_accuracy_score(y_true_labels, y_pred_labels)
    precision = precision_score(y_true_labels, y_pred_labels, labels=classes, average="macro", zero_division=0)
    recall = recall_score(y_true_labels, y_pred_labels, labels=classes, average="macro", zero_division=0)
    f1 = f1_score(y_true_labels, y_pred_labels, labels=classes, average="macro", zero_division=0)
    
    total_n = len(y_true_labels)
    ordinal_numeric = {band: i for i, band in enumerate(ordinal_classes)}
    within_1_flags = []
    
    for true_label, pred_label in zip(y_true_labels, y_pred_labels):
        true_numeric = ordinal_numeric[true_label]
        pred_numeric = ordinal_numeric[pred_label]
        within_1_flags.append(abs(true_numeric - pred_numeric) <= 1)
        
    within_1_flags = np.asarray(within_1_flags, dtype=bool)
    within_1_band_accuracy = np.mean(within_1_flags)
    
    return {
        "total_n": total_n,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
        "within_1_band_accuracy": within_1_band_accuracy,
        "y_true": y_true_labels,
        "y_pred": y_pred_labels,
        "classes": classes
    }

m_final_train = final_metrics(train_idx, final_train)
m_final_val = final_metrics(val_idx, final_val)
m_final_test = final_metrics(test_idx, final_test)

# ============================================================
# 46. FINAL ONE-STAGE EVALUATION REPORT
# ============================================================
def print_final_evaluation_report(split_name, indices, metrics_obj):
    print("\n" + "=" * 75)
    print(f"FINAL ONE-STAGE EVALUATION — {split_name}")
    print("=" * 75)
    print(f"Total processed samples: {metrics_obj['total_n']}")
    print("\nFINAL END-TO-END PERFORMANCE")
    print("-" * 75)
    print(f"Accuracy:                  {metrics_obj['accuracy']:.4f}")
    print(f"Balanced Accuracy:         {metrics_obj['balanced_accuracy']:.4f}")
    print(f"Within ±1 Band Accuracy:   {metrics_obj['within_1_band_accuracy']:.4f}")
    print(f"Macro Precision:            {metrics_obj['precision_macro']:.4f}")
    print(f"Macro Recall:               {metrics_obj['recall_macro']:.4f}")
    print(f"Macro F1:                   {metrics_obj['f1_macro']:.4f}")
    
    print("\nFINAL ONE-STAGE CONFUSION MATRIX")
    print("-" * 75)
    print("Class order:", metrics_obj["classes"])
    final_cm = confusion_matrix(metrics_obj["y_true"], metrics_obj["y_pred"], labels=metrics_obj["classes"])
    print(final_cm)
    
    print("\nFINAL ONE-STAGE CLASSIFICATION REPORT")
    print("-" * 75)
    print(classification_report(metrics_obj["y_true"], metrics_obj["y_pred"], labels=metrics_obj["classes"], zero_division=0))

print_final_evaluation_report("TRAIN", train_idx, m_final_train)
print_final_evaluation_report("VALIDATION", val_idx, m_final_val)
print_final_evaluation_report("EXTERNAL TEST", test_idx, m_final_test)

# ============================================================
# 47. FINAL SUMMARY TABLE
# ============================================================
summary = pd.DataFrame({
    "Dataset": ["Train", "Validation", "External Test"],
    "Total_N": [m_final_train["total_n"], m_final_val["total_n"], m_final_test["total_n"]],
    "Accuracy": [m_final_train["accuracy"], m_final_val["accuracy"], m_final_test["accuracy"]],
    "Balanced_Accuracy": [m_final_train["balanced_accuracy"], m_final_val["balanced_accuracy"], m_final_test["balanced_accuracy"]],
    #"Within_1_Band_Accuracy": [m_final_train["within_1_band_accuracy"], m_final_val["within_1_band_accuracy"], m_final_test["within_1_band_accuracy"]],
    "Macro_Precision": [m_final_train["precision_macro"], m_final_val["precision_macro"], m_final_test["precision_macro"]],
    "Macro_Recall": [m_final_train["recall_macro"], m_final_val["recall_macro"], m_final_test["recall_macro"]],
    "Macro_F1": [m_final_train["f1_macro"], m_final_val["f1_macro"], m_final_test["f1_macro"]]
})

print("\n" + "=" * 75)
print("COMPLETE FINAL ONE-STAGE SUMMARY")
print("=" * 75)
print(summary.to_string(index=False))

# ============================================================
# 48. FINAL CONFUSION MATRICES — NUMERIC OUTPUT
# ============================================================
final_confusion_matrices = {}
for split_name, metrics_obj in [
    ("Train", m_final_train),
    ("Validation", m_final_val),
    ("External Test", m_final_test)
]:
    cm = confusion_matrix(
        metrics_obj["y_true"],
        metrics_obj["y_pred"],
        labels=metrics_obj["classes"]
    )
    final_confusion_matrices[split_name] = cm

    print("\n" + "=" * 75)
    print(f"{split_name.upper()} — FINAL ONE-STAGE CONFUSION MATRIX")
    print("=" * 75)
    print("Rows = True class")
    print("Columns = Predicted class")
    print("Class order:", metrics_obj["classes"])
    print(cm)

# ============================================================
# 49. SAVE FINAL SUMMARY
# ============================================================
output_directory = f"ECHA_ONE_STAGE_GCN_{CURRENT_ENDPOINT}_vIII_class_weights_b32hd256_TEST"
os.makedirs(output_directory, exist_ok=True)

summary.to_csv(os.path.join(output_directory, "ONE_stage_GCN_summary.csv"), index=False)

df_list = []
for split_name, cm in final_confusion_matrices.items():
    classes = m_final_train["classes"]  
    df_cm = pd.DataFrame(cm, index=classes, columns=classes)
    df_cm.index.name = "True Class"
    df_cm = df_cm.reset_index()
    df_cm.insert(0, "Split", split_name)
    df_list.append(df_cm)

combined_df = pd.concat(df_list, ignore_index=True)
combined_df.to_csv(os.path.join(output_directory, "Confusion_matrices.csv"), index=False)

print(f"\nFinal summary metrics exported safely to directory.")
torch.save(ordinal_model.state_dict(), os.path.join(output_directory, "Stage_ordinal_GCN.pth"))

# ============================================================
# 50. AUTOMATIC POST-PROCESSING METRICS SHELL COMPILATION
# ============================================================
import subprocess

print("\nExecuting downstream balanced metric calculations script...")
try:
    subprocess.run([
        "python3", "NEW_Corr_abs_1_def_ONE_stage_CSV_update_report_metrics.py",
        os.path.join(output_directory, "Confusion_matrices.csv"),
        os.path.join(output_directory, "ONE_stage_GCN_summary.csv"),
        os.path.join(output_directory, "final_updated_summary_3.csv")
    ], check=True)
    print("✨ Post-processing success! Final metrics compiled at final_updated_summary.csv")
except Exception as e:
    print(f"❌ Automation shell failed to trigger: {str(e)}")

