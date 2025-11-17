# Save as protein_gnn_pipeline.py
import os
import math
import torch
import numpy as np
from Bio import PDB
from Bio.PDB.DSSP import DSSP
import warnings

# Suppress a noisy Biopython warning where it attempts to parse a PDB file as mmCIF
# during DSSP processing. This warning is benign in our pipeline when DSSP runs,
# but it can be very noisy for many files.
warnings.filterwarnings(
    "ignore",
    message=r".*does not seem to be an mmCIF file",
    category=UserWarning,
    module=r"Bio\.PDB\.DSSP",
)
import warnings
import shutil
from torch_geometric.data import Data, Dataset
from torch_geometric.loader import DataLoader
import torch.nn.functional as F
from torch import nn, optim
from torch_geometric.nn import GCNConv, global_mean_pool, GINConv

# -------------------------
# Helpers: AA mapping, max ASA (for RSA)
# -------------------------
AA_LIST = [
 'ALA','ARG','ASN','ASP','CYS','GLN','GLU','GLY','HIS','ILE',
 'LEU','LYS','MET','PHE','PRO','SER','THR','TRP','TYR','VAL'
]
aa_to_idx = {aa:i for i,aa in enumerate(AA_LIST)}

# Maximum solvent-accessible surface area (ASA) per residue (in Å^2).
# These values are commonly used for computing relative solvent accessibility (RSA).
# Source: widely-used empirical maxima (Tien et al. / Miller-style tables).
MAX_ASA = {
    'ALA': 129, 'ARG': 274, 'ASN': 195, 'ASP': 193, 'CYS': 167,
    'GLN': 223, 'GLU': 223, 'GLY': 104, 'HIS': 224, 'ILE': 197,
    'LEU': 201, 'LYS': 236, 'MET': 224, 'PHE': 240, 'PRO': 159,
    'SER': 155, 'THR': 172, 'TRP': 285, 'TYR': 263, 'VAL': 174
}

# -------------------------
# Parse PDB, run DSSP, create residue graph
# -------------------------
# We'll choose the parser per-file (PDB vs mmCIF) inside structure_to_graph to avoid
# warnings when the file format doesn't match the parser.


def structure_to_graph(pdb_path, model_id=0, dssp_exe=None, r_cutoff=8.0, chain_id=None):
    """
    Parse PDB, compute DSSP, build residue-level PyG Data object.
    Returns Data(x, edge_index, edge_attr, y_secondary, y_rsa)
    """
    # Heuristic: inspect the first non-empty line to decide parser (mmCIF files start with
    # data_ or loop_ whereas PDB files use record names like "ATOM", "HEADER", etc.).
    first_line = ""
    try:
        with open(pdb_path, 'r') as fh:
            for line in fh:
                s = line.strip()
                if s:
                    first_line = s
                    break
    except Exception:
        first_line = ""

    if first_line.lower().startswith('data_') or first_line.lower().startswith('loop_'):
        parser = PDB.MMCIFParser(QUIET=True)
    else:
        parser = PDB.PDBParser(QUIET=True)
    structure = parser.get_structure(os.path.basename(pdb_path), pdb_path)
    model = structure[model_id]
    # choose chain (if chain_id given) or first chain
    chains = [c for c in model.get_chains()]
    if chain_id:
        chain = model[chain_id]
    else:
        chain = chains[0]

    # Build mapping: residue -> index
    residues = [res for res in chain.get_residues() if PDB.is_aa(res)]
    n = len(residues)
    coords = []
    aa_idx = []
    for res in residues:
        ca = res['CA'] if 'CA' in res else None
        if ca is None:
            # skip residues without CA
            coords.append(np.array([np.nan, np.nan, np.nan]))
        else:
            coords.append(ca.get_coord())
        resname = res.get_resname()
        aa_idx.append(aa_to_idx.get(resname, -1))

    coords = np.array(coords, dtype=float)

    # Run DSSP for labels
    # Biopython DSSP can be invoked with a model + file path
    # Requires DSSP program installed for full functionality OR use Biopython's internal parser if DSSP output exists.
    # Only attempt to run external DSSP if an executable is available.
    dssp = None
    dssp_prog = dssp_exe or shutil.which('mkdssp') or shutil.which('dssp')
    if dssp_prog:
        try:
            # suppress a known Biopython parse warning where it attempts to parse
            # a PDB file as mmCIF; this warning is noisy but benign when DSSP runs.
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=r".*does not seem to be an mmCIF file")
                dssp = DSSP(model, pdb_path, dssp=dssp_prog)
        except Exception as e:
            # Only print an error if we tried to run a real program and it failed
            print("DSSP failed:", e)
            dssp = None

    sec_labels = []  # H, E, C mapped to ints
    rsa_labels = []  # relative solvent accessibility [0,1]
    for i, res in enumerate(residues):
        key = (chain.get_id(), res.get_id())
        if dssp and key in dssp:
            ss = dssp[key][2]  # secondary structure letter
            asa = dssp[key][3] # absolute ASA
            resname = res.get_resname()
            max_asa = MAX_ASA.get(resname, 200)
            rsa = min(asa / max_asa, 1.0)
        else:
            ss = 'C'
            rsa = 0.0
        # map ss to classes: H (helix), E (strand), others -> coil
        if ss == 'H' or ss == 'G' or ss == 'I':
            sclass = 0
        elif ss == 'E' or ss == 'B':
            sclass = 1
        else:
            sclass = 2
        sec_labels.append(sclass)
        rsa_labels.append(rsa)

    # Node features: one-hot aa + normalized CA coords + positional index
    x_aa = np.zeros((n, len(AA_LIST)), dtype=float)
    for i, idx in enumerate(aa_idx):
        if idx >= 0:
            x_aa[i, idx] = 1.0
    # replace nan coords by zeros (rare)
    coords[np.isnan(coords)] = 0.0
    # normalized coords: subtract mean
    centroid = coords.mean(axis=0)
    coords_norm = coords - centroid
    pos_idx = np.arange(n)[:,None] / max(1, n-1)
    x = np.concatenate([x_aa, coords_norm, pos_idx], axis=1)
    x = torch.tensor(x, dtype=torch.float)

    # Build edges by distance cutoff
    edge_index = []
    edge_attr = []
    for i in range(n):
        for j in range(i+1, n):
            d = np.linalg.norm(coords[i] - coords[j])
            if d <= r_cutoff:
                edge_index.append([i,j])
                edge_index.append([j,i])
                edge_attr.append([d])
                edge_attr.append([d])
    if len(edge_index) == 0:
        # fallback: connect sequential residues
        for i in range(n-1):
            edge_index.append([i,i+1]); edge_index.append([i+1,i])
            edge_attr.append([1.0]); edge_attr.append([1.0])

    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    edge_attr = torch.tensor(edge_attr, dtype=torch.float)

    y_sec = torch.tensor(sec_labels, dtype=torch.long)    # classification
    y_rsa = torch.tensor(rsa_labels, dtype=torch.float).unsqueeze(1)  # regression

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y_sec=y_sec, y_rsa=y_rsa)
    data.num_nodes = n
    data.protein_id = os.path.basename(pdb_path)
    return data

# -------------------------
# Simple Dataset wrapper
# -------------------------
class ProteinDataset(Dataset):
    def __init__(self, pdb_paths, transform=None):
        super().__init__()
        self.pdb_paths = pdb_paths
    def len(self):
        return len(self.pdb_paths)
    def get(self, idx):
        return structure_to_graph(self.pdb_paths[idx])

# -------------------------
# Example GNN model: per-residue classification + regression heads
# -------------------------
class ResidueGNN(torch.nn.Module):
    def __init__(self, in_dim, hidden=128, num_classes=3):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden)
        self.conv2 = GCNConv(hidden, hidden)
        self.lin_cls = nn.Linear(hidden, num_classes)  # secondary structure
        self.lin_reg = nn.Linear(hidden, 1)            # RSA

    def forward(self, x, edge_index, batch):
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        # node-level predictions: apply per-node linear layers
        out_cls = self.lin_cls(x)
        out_reg = torch.sigmoid(self.lin_reg(x))  # RSA in [0,1]
        return out_cls, out_reg

# -------------------------
# Training loop (node-level)
# -------------------------
def train_epoch(model, loader, opt, device):
    model.train()
    total_loss = 0.0
    for data in loader:
        data = data.to(device)
        opt.zero_grad()
        out_cls, out_reg = model(data.x, data.edge_index, getattr(data, 'batch', None))
        # compute loss per node
        loss_cls = F.cross_entropy(out_cls, data.y_sec)
        loss_reg = F.mse_loss(out_reg.squeeze(), data.y_rsa.squeeze())
        loss = loss_cls + loss_reg
        loss.backward()
        opt.step()
        total_loss += loss.item() * data.num_nodes
    return total_loss / sum(d.num_nodes for d in loader.dataset)

def eval_epoch(model, loader, device, verbose=False):
    """Evaluate model on loader.

    If verbose=True, print class distribution, a small sample of true vs pred labels,
    and a confusion matrix to help debug always-1.0 accuracy.
    """
    model.eval()
    ys_sec = []
    preds_sec = []
    ys_rsa = []
    preds_rsa = []
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            out_cls, out_reg = model(data.x, data.edge_index, getattr(data, 'batch', None))
            pred_cls = out_cls.argmax(dim=1).cpu().numpy()
            ys_sec.append(data.y_sec.cpu().numpy())
            preds_sec.append(pred_cls)
            ys_rsa.append(data.y_rsa.cpu().numpy().squeeze())
            preds_rsa.append(out_reg.squeeze().cpu().numpy())
    ys_sec = np.concatenate(ys_sec)
    preds_sec = np.concatenate(preds_sec)
    ys_rsa = np.concatenate(ys_rsa)
    preds_rsa = np.concatenate(preds_rsa)
    acc = (ys_sec == preds_sec).mean()
    mae = np.mean(np.abs(ys_rsa - preds_rsa))

    if verbose:
        # print("[eval] total nodes:", ys_sec.shape[0])
        unique, counts = np.unique(ys_sec, return_counts=True)
        # print("[eval] class distribution (label:count):", dict(zip(unique.tolist(), counts.tolist())))
        # sample first 20 labels
        n_sample = min(20, ys_sec.shape[0])
        # print("[eval] sample true -> pred:")
        # for i in range(n_sample):
        #     print(f"  {i}: {ys_sec[i]} -> {preds_sec[i]}")
        # confusion matrix (only if sklearn is available)
        try:
            import importlib.util
            if importlib.util.find_spec('sklearn.metrics'):
                import sklearn.metrics as skm
                cm = skm.confusion_matrix(ys_sec, preds_sec, labels=sorted(list(set(list(unique) + list(preds_sec)))))
                # print("[eval] confusion matrix:\n", cm)
                # print("[eval] classification report:\n", skm.classification_report(ys_sec, preds_sec, zero_division=0))
            else:
                print("[eval] sklearn not available; skipping confusion matrix and classification report")
        except Exception as e:
            print("[eval] couldn't compute confusion matrix:", e)

    return {"acc": acc, "mae": mae}

# -------------------------
# Example usage
# -------------------------
if __name__ == "__main__":
    # Auto-discover PDB/CIF files inside the local `pdb_data` folder next to this script.
    base_dir = os.path.dirname(os.path.abspath(__file__))
    pdb_dir = os.path.join(base_dir, "pdb_data")
    # support common extensions
    exts = ("*.pdb", "*.ent", "*.cif")
    pdb_files = []
    # Only list directory if it exists
    if os.path.isdir(pdb_dir):
        for e in exts:
            suffix = e.replace("*", "").lower()
            pdb_files.extend(sorted([os.path.join(pdb_dir, p) for p in os.listdir(pdb_dir) if p.lower().endswith(suffix)]))

    # Fallback: if directory missing or empty, warn and exit gracefully
    if len(pdb_files) == 0:
        print(f"No PDB/CIF files found in {pdb_dir}. Please add files or update the path.")
        raise SystemExit(0)

    dataset = ProteinDataset(pdb_files)
    loader = DataLoader(dataset, batch_size=1, shuffle=True)
    device = torch.device("mps" if torch.mps.is_available() else "cpu")
    # infer input dim from first sample
    sample = dataset.get(0)
    in_dim = sample.x.shape[1]
    model = ResidueGNN(in_dim).to(device)
    opt = optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(300):
        train_loss = train_epoch(model, loader, opt, device)
        # enable verbose eval to diagnose perfect accuracy
        metrics = eval_epoch(model, loader, device, verbose=True)
        print(f"Epoch {epoch}: loss={train_loss:.4f} acc={metrics['acc']:.3f} mae={metrics['mae']:.4f}")
