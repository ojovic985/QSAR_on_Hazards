
# ============================================================# TWO-STAGE GCN FOR PubChem HAZARD-BAND PREDICTION (UPDATED)# ============================================================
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
BATCH_SIZE = 1024        # Expanded for full GPU vectorization pipeline speeds
VALIDATION_SIZE = 0.20
MAX_EPOCHS = 250         
LEARNING_RATE = 0.0005   
WEIGHT_DECAY = 5e-6      # Lowered decay matching large dataset footprint stabilization
HIDDEN_DIM = 128         # Deepened capacity to capture macro functional groups
DROPOUT_RATE = 0.30
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 70)
print("PRODUCTION TWO-STAGE PUBCHEM LARGE-SCALE PIPELINE")
print("=" * 70)
print("Device:", DEVICE)


# ============================================================# 3. REPRODUCIBILITY# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ============================================================# 4. ENDPOINT CONFIGURATION# ============================================================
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

# ============================================================# 5. FILES# ============================================================
MOLECULAR_FILE = "213801_GCN_ready_ie_with_Yuk_and_stand_smiles.csv"
HAZARD_FILE = "213801_Yuk_vals_from_27082026_Extracted_Hazard_bands.csv"

# ============================================================# 6. LOAD DATA# ============================================================
df = pd.read_csv(MOLECULAR_FILE)
Yuk = pd.read_csv(HAZARD_FILE)

print("\nMolecular dataset:", df.shape)
print("Hazard dataset:", Yuk.shape)

# ============================================================# 7. IDENTIFY SMILES COLUMN# ============================================================
expected_smiles_column = ["standard_smiles"]
smiles_column = None
for col in expected_smiles_column:
    if col in df.columns:
        smiles_column = col
        break
if smiles_column is None:
    raise ValueError("No SMILES column found.")

print("SMILES column:", smiles_column)

# ============================================================# 8. REMOVE DUPLICATE CID# ============================================================
if "CID" not in df.columns or "CID" not in Yuk.columns:
    raise ValueError("CID column not found.")

df["CID"] = df["CID"].astype(int)
Yuk["CID"] = Yuk["CID"].astype(int)
df = df.drop_duplicates(subset=["CID"]).reset_index(drop=True)

# ============================================================# 9. MERGE MOLECULAR DATA + HAZARD TARGET# ============================================================
master = df[["CID", smiles_column]].merge(
    Yuk[["CID", target_column]],
    on="CID",
    how="inner",
    validate="one_to_one"
)
print("\nMerged dataset:", master.shape)

# ============================================================# 10. REMOVE INVALID / MISSING TARGETS# ============================================================
master = master.dropna(subset=[smiles_column, target_column]).copy()
master.reset_index(drop=True, inplace=True)

# ============================================================# 11. RAW HAZARD-BAND DISTRIBUTION# ============================================================

print("\nRaw hazard-band distribution:")
print(master[target_column].value_counts(dropna=False).sort_index())

# ============================================================# 12. EYE-ENDPOINT RULE# ============================================================
#if CURRENT_ENDPOINT == "eye":
#    n_before = len(master)
#    master = master[master[target_column] != "n.a."].copy()
#    master.reset_index(drop=True, inplace=True)
#    print(f"\nEye endpoint: removed {n_before - len(master)} n.a. observations.")
#else:
#    print("\nEndpoint contains n.a.; n.a. will be handled by Stage 1.")

# ============================================================# 13. AVAILABLE CLASSES# ============================================================
all_possible_bands = ["n.a.", "A", "B", "C", "D", "E"]
present_classes = [x for x in all_possible_bands if x in master[target_column].unique()]
print("\nClasses present:", present_classes)

# ============================================================# 14. CHECK ORDINAL CLASSES# ============================================================
ordinal_classes = [x for x in ["A", "B", "C", "D", "E"] if x in master[target_column].unique()]
if len(ordinal_classes) < 2:
    raise ValueError("At least two ordinal hazard bands are required for Stage 2.")

print("Ordinal classes:", ordinal_classes)

# ============================================================# 15. MOLECULAR GRAPH CONSTRUCTION# ============================================================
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
    # Track global H-bond indices using the official factory system
    from rdkit.Chem import ChemicalFeatures
    from rdkit import RDConfig
    fdef_file = os.path.join(RDConfig.RDDataDir, 'BaseFeatures.fdef')
    feat_factory = ChemicalFeatures.BuildFeatureFactory(fdef_file)
    feats = feat_factory.GetFeaturesForMol(mol)
    # --- FIXED: Use nested loops to flatten atom ID tuples into standard list arrays ---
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

# ============================================================# 16. BUILD ALL GRAPHS# ============================================================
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
# 18. STAGE 1 — BINARY MODEL
# ============================================================

class BinaryGINEClassifier(nn.Module):
    def __init__(self, num_node_features, num_edge_features):
        super().__init__()
        self.encoder = GINEEncoder(num_node_features, num_edge_features)
        self.classifier = nn.Linear(HIDDEN_DIM, 1)
    def forward(self, x, edge_index, edge_attr, batch):
        z = self.encoder(x, edge_index, edge_attr, batch)
        logits = self.classifier(z)
        return logits.squeeze(-1)


# ============================================================
# 19. STAGE 2 — ORDINAL MODEL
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
def ordinal_targets(y, num_classes): ### Changed significantly (below)!!!
    thresholds = torch.arange(num_classes - 1, device=y.device).unsqueeze(0)
    return (y.unsqueeze(1) > thresholds).float()

def ordinal_loss(cumulative_logits, y, num_classes, class_weights=None):
    targets = ordinal_targets(y, num_classes)
    # Calculate raw unreduced per-sample loss matrix
    loss_matrix = F.binary_cross_entropy_with_logits(cumulative_logits, targets, reduction='none')
    # Average across the thresholds (columns) to get per-sample loss
    per_sample_loss = loss_matrix.mean(dim=1)
    # If weights are provided, multiply each molecule's loss by its true class weight
    if class_weights is not None:
        per_sample_loss = per_sample_loss * class_weights[y]
    return per_sample_loss.mean()  ### Changed significantly (above)!!!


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

# Initialize temporary model instances for verification
test_enc = GINEEncoder(num_node_features=47, num_edge_features=10).to(DEVICE)
test_bin = BinaryGINEClassifier(num_node_features=47, num_edge_features=10).to(DEVICE)
test_ord = OrdinalGINEClassifier(num_node_features=47, num_edge_features=10, num_classes=5).to(DEVICE)

# Pull a temporary data sample from your dictionary mapping
sample_graph = next(iter(all_graphs.values())).to(DEVICE)
sample_batch = torch.zeros(sample_graph.x.shape[0], dtype=torch.long, device=DEVICE)

with torch.no_grad():
    # 1. Test standard encoder dimensions
    z_out = test_enc(sample_graph.x, sample_graph.edge_index, sample_graph.edge_attr, sample_batch)
    assert z_out.ndim == 2 and z_out.shape[1] == HIDDEN_DIM, "Encoder embedding output dimensions mismatched."
    # 2. Test Stage 1 binary output structure
    bin_logits = test_bin(sample_graph.x, sample_graph.edge_index, sample_graph.edge_attr, sample_batch)
    assert bin_logits.ndim == 1, "Stage 1 output tensor must flatten to 1D."
    # 3. Test Stage 2 ordinal dimensional thresholds
    ord_logits = test_ord(sample_graph.x, sample_graph.edge_index, sample_graph.edge_attr, sample_batch)
    assert ord_logits.shape == (1, 4), f"Expected ordinal score shape (1, 4), got {ord_logits.shape}"

print("FORWARD PASS INTEGRITY SESSIONS COMPLETED: TENSOR CONFIGURATIONS VALIDATED.")


# ============================================================
# 23. TRAINING & EARLY STOPPING FUNCTION — BINARY (STAGE 1 SCHEDULING)
# ============================================================
import copy

def train_binary_model_with_early_stopping(
    model, 
    train_loader, 
    val_loader, 
    epochs=MAX_EPOCHS, 
    patience=20,
    pos_weight=None ### Added now as a new change!
):
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight) ## ### Added now as a new change!
    optimizer = torch.optim.Adam(
        model.parameters(), 
        lr=LEARNING_RATE, 
        weight_decay=WEIGHT_DECAY
    )
    model.to(DEVICE)
    # Using Validation Loss for stable early stopping tracking
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None
    print("\n--- Training Stage 1 (Binary GCN) ---")
    for epoch in range(1, epochs + 1):
        model.train()
        total_train_loss = 0.0
        for batch in train_loader:
            batch = batch.to(DEVICE)
            optimizer.zero_grad()
            logits = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            loss = criterion(logits, batch.y.float())
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item() * batch.num_graphs
        mean_train_loss = total_train_loss / len(train_loader.dataset)
        # Calculate Validation Loss explicitly to prevent metrics skew
        model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(DEVICE)
                logits = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
                val_loss_item = criterion(logits, batch.y.float())
                total_val_loss += val_loss_item.item() * batch.num_graphs
        mean_val_loss = total_val_loss / len(val_loader.dataset)
        # Continuous tracking loop mapping absolute convergence
        if mean_val_loss < best_val_loss:
            best_val_loss = mean_val_loss
            best_model_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"Stage 1 | Epoch {epoch:3d}/{epochs} | Train Loss: {mean_train_loss:.4f} | Val Loss: {mean_val_loss:.4f}")
        if patience_counter >= patience:
            print(f"-> Early stopping triggered at epoch {epoch}. Best Val Loss attained: {best_val_loss:.4f}")
            break
            
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print("Best Stage 1 weights successfully restored.")
    return model


# ============================================================
# 24. TRAINING & EARLY STOPPING FUNCTION — ORDINAL (STAGE 2)
# ============================================================
def train_ordinal_model_with_early_stopping(
    model, 
    train_loader, 
    val_loader, 
    epochs=MAX_EPOCHS, 
    patience=20,
    class_weights=None  # Added to accept the STAGE2_CLASS_WEIGHTS array safely
):
    optimizer = torch.optim.Adam(
        model.parameters(), 
        lr=LEARNING_RATE, 
        weight_decay=WEIGHT_DECAY
    )
    model.to(DEVICE)
    # Track continuous loss instead of flat integer calculations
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
        # Continuous validation tracking evaluation
        model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(DEVICE)
                cumulative_logits = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
                # Pass class_weights into the validation block as well to ensure alignment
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
# 25. PREDICTION — BINARY
# ============================================================

@torch.no_grad()
def predict_binary(model, loader):
    model.eval()
    probabilities, predictions, true_labels = [], [], []
    for batch in loader:
        batch = batch.to(DEVICE)
        logits = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        probs = torch.sigmoid(logits)
        preds = (probs >= 0.5).long()
        probabilities.extend(probs.cpu().numpy())
        predictions.extend(preds.cpu().numpy())
        true_labels.extend(batch.y.cpu().numpy())
    return np.asarray(true_labels), np.asarray(predictions), np.asarray(probabilities)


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
# 27. DISPLAY FUNCTIONS FOR INDEPENDENT STAGES
# ============================================================

def calculate_binary_metrics(y_true, y_pred, y_prob):
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0)
    }
    metrics["roc_auc"] = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) == 2 else np.nan
    return metrics

def print_binary_results(name, y_true, y_pred, y_prob):
    m = calculate_binary_metrics(y_true, y_pred, y_prob)
    print("\n" + "=" * 70)
    print("STAGE 1 —", name)
    print("=" * 70)
    print(f"Accuracy:             {m['accuracy']:.4f}")
    print(f"Balanced Accuracy:    {m['balanced_accuracy']:.4f}")
    print(f"Precision:            {m['precision']:.4f}")
    print(f"Recall:               {m['recall']:.4f}")
    print(f"F1:                   {m['f1']:.4f}")
    print(f"ROC-AUC:              {m['roc_auc']:.4f}")


# ============================================================
# 31. TRAIN / VALIDATION / TEST SPLIT MANAGEMENT
# ============================================================

fold = 5
optimal_test_split = 1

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
# 35. EXECUTE STAGE 1 TRAINING & PREDICTION WITH EARLY STOPPING
# ============================================================
has_na = "n.a." in master[target_column].values
PATIENCE_VALUE = 20  

if has_na:
    print("\nStage 1 is ACTIVE: n.a. vs applicable")
    def binary_label(indices):
        return master.loc[indices, target_column].apply(lambda x: 0 if x == "n.a." else 1).to_numpy()
    y_train_binary = binary_label(train_idx)
    y_val_binary = binary_label(val_idx)
    y_test_binary = binary_label(test_idx)
    # --- ADDED: Calculate Stage 1 Binary Positive Weight ---
    num_neg = np.sum(y_train_binary == 0)
    num_pos = np.sum(y_train_binary == 1)
    binary_pos_weight = torch.tensor([num_neg / num_pos], dtype=torch.float, device=DEVICE)
    print(f"Stage 1 Binary Positive Weight Multiplier: {binary_pos_weight.item():.4f}")
    train_binary_loader = DataLoader(make_graph_dataset(train_idx, y_train_binary), batch_size=BATCH_SIZE, shuffle=True)
    val_binary_loader = DataLoader(make_graph_dataset(val_idx, y_val_binary), batch_size=BATCH_SIZE, shuffle=False)
    test_binary_loader = DataLoader(make_graph_dataset(test_idx, y_test_binary), batch_size=BATCH_SIZE, shuffle=False)
    binary_model = BinaryGINEClassifier(NUM_NODE_FEATURES, NUM_EDGE_FEATURES)
    # Pass the binary_pos_weight directly into the training hook
    binary_model = train_binary_model_with_early_stopping(
        binary_model, train_binary_loader, val_binary_loader, epochs=MAX_EPOCHS, patience=PATIENCE_VALUE, pos_weight=binary_pos_weight
    )
    y_binary_train, pred_binary_train, prob_binary_train = predict_binary(binary_model, train_binary_loader)
    y_binary_val, pred_binary_val, prob_binary_val = predict_binary(binary_model, val_binary_loader)
    y_binary_test, pred_binary_test, prob_binary_test = predict_binary(binary_model, test_binary_loader)
    print_binary_results("TRAIN", y_binary_train, pred_binary_train, prob_binary_train)
    print_binary_results("VALIDATION", y_binary_val, pred_binary_val, prob_binary_val)
    print_binary_results("EXTERNAL TEST", y_binary_test, pred_binary_test, prob_binary_test)
else:
    print("\nStage 1 SKIPPED: endpoint contains no n.a. class.")
    binary_model = None

# ============================================================
# 36. EXECUTE STAGE 2 TRAINING & PREDICTION WITH EARLY STOPPING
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

# --- TRACKING DEFINITIONS SEQUENCED CORRECTLY --- 
NUM_ORDINAL_CLASSES = len(ordinal_classes) 

# --- Calculate Stage 2 Ordinal Class Weights --- 
ord_class_counts = np.bincount(y_ord_train, minlength=NUM_ORDINAL_CLASSES) 
ord_weights = len(y_ord_train) / (NUM_ORDINAL_CLASSES * ord_class_counts) 
STAGE2_CLASS_WEIGHTS = torch.tensor(ord_weights, dtype=torch.float, device=DEVICE) 
print("Stage 2 Ordinal Class Weights:", STAGE2_CLASS_WEIGHTS.cpu().numpy()) 

ordinal_model = OrdinalGINEClassifier(NUM_NODE_FEATURES, NUM_EDGE_FEATURES, NUM_ORDINAL_CLASSES)

# Pass STAGE2_CLASS_WEIGHTS down to our training loop
ordinal_model = train_ordinal_model_with_early_stopping(
    ordinal_model, 
    train_ordinal_loader, 
    val_ordinal_loader, 
    epochs=MAX_EPOCHS, 
    patience=PATIENCE_VALUE, 
    class_weights=STAGE2_CLASS_WEIGHTS
)



# ============================================================
# 41. INTEGRATED TWO-STAGE PREDICTION SYSTEM
# ============================================================

def final_two_stage_prediction(indices, binary_model, ordinal_model):
    if binary_model is None:
        loader = DataLoader(make_graph_dataset(indices), batch_size=BATCH_SIZE, shuffle=False)
        _, pred_ord, prob_ord = predict_ordinal(ordinal_model, loader)
        final_labels = [ordinal_classes[int(p)] for p in pred_ord]
        return {
            "final_labels": np.asarray(final_labels),
            "stage1_pred": np.ones(len(indices), dtype=int),
            "stage1_prob_na": np.zeros(len(indices)),
            "stage1_prob_applicable": np.ones(len(indices)),
            "ordinal_pred": pred_ord,
            "ordinal_prob": prob_ord
        }
    y_binary = np.array([0 if master.loc[idx, target_column] == "n.a." else 1 for idx in indices])
    loader_binary = DataLoader(make_graph_dataset(indices, y_binary), batch_size=BATCH_SIZE, shuffle=False)
    _, binary_pred, binary_prob = predict_binary(binary_model, loader_binary)
    loader_ordinal = DataLoader(make_graph_dataset(indices), batch_size=BATCH_SIZE, shuffle=False)
    _, ordinal_pred, ordinal_prob = predict_ordinal(ordinal_model, loader_ordinal)
    final_labels = []
    for i in range(len(indices)):
        if binary_pred[i] == 0:
            final_labels.append("n.a.")
        else:
            final_labels.append(ordinal_classes[int(ordinal_pred[i])]) 
    return {
        "final_labels": np.asarray(final_labels),
        "stage1_pred": binary_pred,
        "stage1_prob_na": 1.0 - binary_prob,
        "stage1_prob_applicable": binary_prob,
        "ordinal_pred": ordinal_pred,
        "ordinal_prob": ordinal_prob
    }

final_train = final_two_stage_prediction(train_idx, binary_model, ordinal_model)
final_val = final_two_stage_prediction(val_idx, binary_model, ordinal_model)
final_test = final_two_stage_prediction(test_idx, binary_model, ordinal_model)


# ============================================================
# 44. FINAL EVALUATION CONFIGURATION
# ============================================================

STAGE1_ACTIVE = has_na

print("\n" + "=" * 70)
print("FINAL EVALUATION CONFIGURATION")
print("=" * 70)

if STAGE1_ACTIVE:
    print("Stage 1: ACTIVE — n.a. vs applicable")
    print("Stage 2: ACTIVE — ordinal hazard-band classification")
else:
    print("Stage 1: SKIPPED — endpoint contains no n.a.")
    print("Stage 2: ACTIVE — ordinal hazard-band classification")

# ============================================================
# 45. FINAL EVALUATION METRICS ENGINE
# ============================================================

def final_metrics(indices, result):
    # --------------------------------------------------------
    # True and predicted final labels
    # --------------------------------------------------------
    y_true_labels = master.loc[indices, target_column].to_numpy()
    y_pred_labels = result["final_labels"]
    # Safety check
    if len(y_true_labels) != len(y_pred_labels):
        raise ValueError(
            f"Length mismatch in final evaluation: "
            f"{len(y_true_labels)} true labels vs "
            f"{len(y_pred_labels)} predictions."
        )
    # --------------------------------------------------------
    # Classes represented in this split
    # --------------------------------------------------------
    classes = [
        c for c in all_possible_bands
        if (c in y_true_labels or c in y_pred_labels)
    ]
    # --------------------------------------------------------
    # Standard classification metrics
    # --------------------------------------------------------
    accuracy = accuracy_score(
        y_true_labels,
        y_pred_labels
    )
    balanced_accuracy = balanced_accuracy_score(
        y_true_labels,
        y_pred_labels
    )
    precision = precision_score(
        y_true_labels,
        y_pred_labels,
        labels=classes,
        average="macro",
        zero_division=0
    )
    recall = recall_score(
        y_true_labels,
        y_pred_labels,
        labels=classes,
        average="macro",
        zero_division=0
    )
    f1 = f1_score(
        y_true_labels,
        y_pred_labels,
        labels=classes,
        average="macro",
        zero_division=0
    )
    # --------------------------------------------------------
    # Sample counts
    # --------------------------------------------------------
    total_n = len(y_true_labels)
    n_na_true = np.sum(
        y_true_labels == "n.a."
    )
    n_applicable_true = np.sum(
        y_true_labels != "n.a."
    )
    # --------------------------------------------------------
    # Within ±1 hazard-band accuracy
    #
    # IMPORTANT:
    #
    # n.a. is NOT an ordinal hazard band.
    #
    # Therefore:
    #
    #   n.a. -> n.a.       = within ±1 (exact match)
    #   n.a. -> B-E        = NOT within ±1
    #   B-E  -> n.a.       = NOT within ±1
    #   B-E  -> B-E        = ordinal distance <= 1
    #
    # Thus n.a. is included in the OVERALL metric denominator,
    # but is never treated as adjacent to band B.
    # --------------------------------------------------------
    ordinal_numeric = {
        band: i
        for i, band in enumerate(ordinal_classes)
    }
    within_1_flags = []
    for true_label, pred_label in zip(
        y_true_labels,
        y_pred_labels
    ):
        # Both are n.a.
        if (
            true_label == "n.a."
            and pred_label == "n.a."
        ):
            within_1_flags.append(True)
        # One is n.a. and the other is an ordinal band
        elif (
            (true_label == "n.a.")
            != (pred_label == "n.a.")
        ):
            within_1_flags.append(False)
        # Both are ordinal hazard bands
        else:
            true_numeric = ordinal_numeric[true_label]
            pred_numeric = ordinal_numeric[pred_label]
            within_1_flags.append(
                abs(true_numeric - pred_numeric) <= 1
            )
    within_1_flags = np.asarray(
        within_1_flags,
        dtype=bool
    )
    # Overall: n.a. included
    within_1_band_accuracy = np.mean(
        within_1_flags
    )
    # Applicable-only: excludes true n.a.
    applicable_mask = (
        y_true_labels != "n.a."
    )
    if np.any(applicable_mask):
        within_1_band_accuracy_applicable = np.mean(
            within_1_flags[applicable_mask]
        )
    else:
        within_1_band_accuracy_applicable = np.nan
    # --------------------------------------------------------
    # Return all final metrics
    # --------------------------------------------------------
    return {
        # Sample counts
        "total_n": total_n,
        "n_na_true": n_na_true,
        "n_applicable_true": n_applicable_true,

        # Standard metrics
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
        # Ordinal-distance metrics
        "within_1_band_accuracy":
            within_1_band_accuracy,
        "within_1_band_accuracy_applicable":
            within_1_band_accuracy_applicable,
        # Labels
        "y_true": y_true_labels,
        "y_pred": y_pred_labels,
        "classes": classes
    }

# ------------------------------------------------------------
# Calculate final metrics for all three datasets
# ------------------------------------------------------------

m_final_train = final_metrics(
    train_idx,
    final_train
)

m_final_val = final_metrics(
    val_idx,
    final_val
)

m_final_test = final_metrics(
    test_idx,
    final_test
)


# ============================================================
# 46. FINAL TWO-STAGE EVALUATION REPORT
# ============================================================

def print_final_evaluation_report(
    split_name,
    indices,
    metrics_obj
):
    print("\n" + "=" * 75)
    print(
        f"FINAL TWO-STAGE EVALUATION — {split_name}"
    )
    print("=" * 75)
    # --------------------------------------------------------
    # Sample sizes
    # --------------------------------------------------------
    print("\nSAMPLE COUNTS")
    print("-" * 75)
    print(
        f"Total samples:             "
        f"{metrics_obj['total_n']}"
    )
    if STAGE1_ACTIVE:
        print(
            f"True n.a. samples:        "
            f"{metrics_obj['n_na_true']}"
        )
        print(
            f"True applicable samples:   "
            f"{metrics_obj['n_applicable_true']}"
        )
        print(
            f"Stage 1 samples:           "
            f"{metrics_obj['total_n']}"
        )
        print(
            f"Stage 2 samples:           "
            f"{metrics_obj['n_applicable_true']}"
        )
    else:
        print(
            "Stage 1:                   SKIPPED"
        )
        print(
            f"Stage 2 samples:           "
            f"{metrics_obj['total_n']}"
        )
    # --------------------------------------------------------
    # Final end-to-end performance
    # --------------------------------------------------------

    print("\nFINAL END-TO-END PERFORMANCE")
    print("-" * 75)
    print(
        f"Accuracy:                  "
        f"{metrics_obj['accuracy']:.4f}"
    )
    print(
        f"Balanced Accuracy:         "
        f"{metrics_obj['balanced_accuracy']:.4f}"
    )
    print(
        f"Within ±1 Band Accuracy:   "
        f"{metrics_obj['within_1_band_accuracy']:.4f}"
    )
    print(
        f"Within ±1 Band Accuracy "
        f"(Applicable only):        "
        f"{metrics_obj['within_1_band_accuracy_applicable']:.4f}"
    )
    print(
        f"Macro Precision:            "
        f"{metrics_obj['precision_macro']:.4f}"
    )
    print(
        f"Macro Recall:               "
        f"{metrics_obj['recall_macro']:.4f}"
    )
    print(
        f"Macro F1:                   "
        f"{metrics_obj['f1_macro']:.4f}"
    )
    # --------------------------------------------------------
    # Final confusion matrix
    #
    # THIS IS THE MERGED / END-TO-END TWO-STAGE MATRIX.
    # --------------------------------------------------------
    print("\nFINAL TWO-STAGE CONFUSION MATRIX")
    print("-" * 75)
    print(
        "Class order:"
    )
    print(
        metrics_obj["classes"]
    )
    final_cm = confusion_matrix(
        metrics_obj["y_true"],
        metrics_obj["y_pred"],
        labels=metrics_obj["classes"]
    )
    print(final_cm)
    # --------------------------------------------------------
    # Classification report
    # --------------------------------------------------------
    print(
        "\nFINAL TWO-STAGE CLASSIFICATION REPORT"
    )
    print("-" * 75)

    print(
        classification_report(
            metrics_obj["y_true"],
            metrics_obj["y_pred"],
            labels=metrics_obj["classes"],
            zero_division=0
        )
    )


# ------------------------------------------------------------
# Print complete reports for ALL three datasets
# ------------------------------------------------------------

print_final_evaluation_report(
    "TRAIN",
    train_idx,
    m_final_train
)

print_final_evaluation_report(
    "VALIDATION",
    val_idx,
    m_final_val
)

print_final_evaluation_report(
    "EXTERNAL TEST",
    test_idx,
    m_final_test
)


# ============================================================
# 47. FINAL SUMMARY TABLE
# ============================================================

summary = pd.DataFrame({
    "Dataset": [
        "Train",
        "Validation",
        "External Test"
    ],
    "Total_N": [
        m_final_train["total_n"],
        m_final_val["total_n"],
        m_final_test["total_n"]
    ],
    "n_a_N": [
        m_final_train["n_na_true"],
        m_final_val["n_na_true"],
        m_final_test["n_na_true"]
    ],
    "Applicable_N": [
        m_final_train["n_applicable_true"],
        m_final_val["n_applicable_true"],
        m_final_test["n_applicable_true"]
    ],
    "Stage1_N": [
        m_final_train["total_n"]
        if STAGE1_ACTIVE else 0,

        m_final_val["total_n"]
        if STAGE1_ACTIVE else 0,

        m_final_test["total_n"]
        if STAGE1_ACTIVE else 0
    ],
    "Stage2_N": [
        m_final_train["n_applicable_true"]
        if STAGE1_ACTIVE
        else m_final_train["total_n"],

        m_final_val["n_applicable_true"]
        if STAGE1_ACTIVE
        else m_final_val["total_n"],

        m_final_test["n_applicable_true"]
        if STAGE1_ACTIVE
        else m_final_test["total_n"]
    ],
    "Accuracy": [
        m_final_train["accuracy"],
        m_final_val["accuracy"],
        m_final_test["accuracy"]
    ],
    "Balanced_Accuracy": [
        m_final_train["balanced_accuracy"],
        m_final_val["balanced_accuracy"],
        m_final_test["balanced_accuracy"]
    ],
    "Macro_Precision": [
        m_final_train["precision_macro"],
        m_final_val["precision_macro"],
        m_final_test["precision_macro"]
    ],
    "Macro_Recall": [
        m_final_train["recall_macro"],
        m_final_val["recall_macro"],
        m_final_test["recall_macro"]
    ],
    "Macro_F1": [
        m_final_train["f1_macro"],
        m_final_val["f1_macro"],
        m_final_test["f1_macro"]
    ]
})


print("\n" + "=" * 75)
print("COMPLETE FINAL TWO-STAGE SUMMARY")
print("=" * 75)

print(
    summary.to_string(index=False)
)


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
    print(
        f"{split_name.upper()} — FINAL TWO-STAGE CONFUSION MATRIX"
    )
    print("=" * 75)

    print(
        "Rows = True class"
    )

    print(
        "Columns = Predicted class"
    )
    print(
        "Class order:",
        metrics_obj["classes"]
    )
    print(cm)


# ============================================================
# 49. SAVE FINAL SUMMARY
# ============================================================

output_directory = f"PubChem_TWO_STAGE_GCN_{CURRENT_ENDPOINT}_vIII_class_weights"

os.makedirs(
    output_directory,
    exist_ok=True
)

summary.to_csv(
    os.path.join(
        output_directory,
        "Two_stage_GCN_summary.csv"
    ),
    index=False
)

#### Output confusion matrices
# 1. Create an empty list to store the DataFrames
df_list = []

# 2. Convert each dictionary matrix into a formatted DataFrame
for split_name, cm in final_confusion_matrices.items():
    classes = m_final_train["classes"]  # Assumes all splits share the same classes
    # Create the DataFrame for this specific matrix
    df_cm = pd.DataFrame(cm, index=classes, columns=classes)
    df_cm.index.name = "True Class"
    df_cm = df_cm.reset_index()
    # Add a column to identify if it is Train, Val, or Test
    df_cm.insert(0, "Split", split_name)
    df_list.append(df_cm)

# 3. Combine them and save to a single CSV
combined_df = pd.concat(df_list, ignore_index=True)
combined_df.to_csv(
    os.path.join(output_directory, "Confusion_matrices.csv"),
    index=False)

print(
    f"\nFinal summary saved to: "
    f"{os.path.join(output_directory, 'Two_stage_GCN_summary.csv')}"
)

if binary_model is not None: 
    torch.save(binary_model.state_dict(), os.path.join(output_directory, "Stage1_binary_GCN.pth"))
torch.save(ordinal_model.state_dict(), os.path.join(output_directory, "Stage2_ordinal_GCN.pth"))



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



