import os
import torch
import numpy as np
import pandas as pd
from torch_geometric.loader import DataLoader
from rdkit import Chem

# 1. SET HARDWARE DEVICE AND CONSTANTS
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CURRENT_ENDPOINT = "skin_systemic"  # Set to your active target endpoint folder

# 2. COPY THE ARCHITECTURE CLASS EXACTLY (So PyTorch can reconstruct the network map)
class MoleculeClassifier(torch.nn.Module):
    def __init__(self, num_node_features, num_edge_features, num_classes, hidden_dim=128, dropout_rate=0.3):
        super().__init__()        
        from torch_geometric.nn import GINEConv
        self.conv1 = GINEConv(
            torch.nn.Sequential(
                torch.nn.Linear(num_node_features, hidden_dim),
                torch.nn.BatchNorm1d(hidden_dim),
                torch.nn.ReLU(),
                torch.nn.Linear(hidden_dim, hidden_dim)
            ), edge_dim=num_edge_features
        )
        self.bn1 = torch.nn.BatchNorm1d(hidden_dim)        
        self.conv2 = GINEConv(
            torch.nn.Sequential(
                torch.nn.Linear(hidden_dim, hidden_dim),
                torch.nn.BatchNorm1d(hidden_dim),
                torch.nn.ReLU(),
                torch.nn.Linear(hidden_dim, hidden_dim)
            ), edge_dim=num_edge_features
        )
        self.bn2 = torch.nn.BatchNorm1d(hidden_dim)        
        self.dropout = torch.nn.Dropout(p=dropout_rate)
        self.classifier = torch.nn.Linear(hidden_dim, num_classes)
    def forward(self, x, edge_index, edge_attr, batch):
        from torch_geometric.nn import global_mean_pool
        x = self.conv1(x, edge_index, edge_attr)
        x = self.bn1(x)
        x = torch.nn.functional.relu(x)
        x = self.dropout(x)        
        x = self.conv2(x, edge_index, edge_attr)
        x = self.bn2(x)
        x = torch.nn.functional.relu(x)
        x = self.dropout(x)        
        x = global_mean_pool(x, batch)
        return self.classifier(x)

# 3. REUSE YOUR VERIFIED PATTERNS (Paste deploy_model_inference and smiles_to_pyg_data functions here)
# ... [Keep your deploy_model_inference and smiles_to_pyg_data code exactly as defined in Chapter 31] ...

# ============================================================
# PRODUCTION EXECUTION WORKFLOW
# ============================================================
if __name__ == "__main__":
    # Load your new, unseen chemical list
    input_csv = "text.csv"
    if not os.path.exists(input_csv):
        raise FileNotFoundError(f"Missing input target chemical CSV file: {input_csv}")
    df = pd.read_csv(input_csv)
    print(f"Loaded {len(df)} lines from {input_csv}")
    # Map the model path straight to your endpoint directory layout
    target_checkpoint_path = os.path.join(
        f"PubChem_GCN_Output_{CURRENT_ENDPOINT}",
        f"PubChem_Molecule_GINE_multiclass_model_IIf_v2a_for_{CURRENT_ENDPOINT}_with_weights.pt"
    )
    # Pass everything to the vectorized prediction loader loop
    new_smiles_list = df["smiles"].tolist()
    predictions_df = deploy_model_inference(
        model_path=target_checkpoint_path, 
        new_smiles_list=new_smiles_list, 
        device=DEVICE
    )
    # Merge results seamlessly and export to your system path
    if predictions_df is not None:
        df = df.merge(predictions_df, left_on="smiles", right_on="SMILES", how="inner").drop(columns=["SMILES"])
        output_csv = "text_classified_results.csv"
        df.to_csv(output_csv, index=False)
        print(f"\n Predictions written successfully to: {output_csv}")

