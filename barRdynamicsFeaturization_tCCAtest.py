import warnings
import numpy as np
import mdtraj as md
import pyemma
import matplotlib.pyplot as plt
from deeptime.decomposition import VAMP
from scipy.ndimage import uniform_filter1d
import re


# --- CONFIG & PATCHES ---
warnings.filterwarnings("ignore")
# Patch for older mdtraj/numpy compatibility
np.bool = np.bool_
md.version = type('Mock', (object,), {'version': '1.9.7'})()
warnings.filterwarnings("ignore")
np.bool = np.bool_



#Use sin/cos PyEMMA featurizer
def parse_pyemma_features(descriptions):
    mapping = {}
    pattern = re.compile(r'(\d+):\s+(COS|SIN)\((PHI|PSI).*?\s(\d+)\)')
    for desc in descriptions:
        match = pattern.search(desc)
        if match:
            col_idx, trig, res = int(match.group(1)), match.group(2).lower(), int(match.group(4))
            dih = match.group(3)
            mapping.setdefault((res, dih), {})[trig] = col_idx
    return mapping


#Sliding window logic, remains artifacted at start and end of traj 
def compute_r_sliding(data, mapping, window=100):
    n_frames = data.shape[0]
    keys = sorted(mapping.keys())
    r_matrix = np.zeros((n_frames, len(keys)), dtype=np.float32)
    for i, key in enumerate(keys):
        cols = mapping[key]
        if 'cos' in cols and 'sin' in cols:
            m_cos = uniform_filter1d(data[:, cols['cos']], size=window, axis=0, mode='nearest')
            m_sin = uniform_filter1d(data[:, cols['sin']], size=window, axis=0, mode='nearest')
            r_matrix[:, i] = np.sqrt(m_cos**2 + m_sin**2)
    return r_matrix


def plot_fes(projection, bins=100):
    """Generates a Free Energy Surface plot from the projection."""
    x = projection[:, 0]
    y = projection[:, 1]

    # 1. Compute 2D Histogram for probability density P
    z, x_edges, y_edges = np.histogram2d(x, y, bins=bins, density=True)
    
    # 2. Convert to Free Energy: G = -ln(P). 
    # Add a tiny epsilon to avoid log(0)
    free_energy = -np.log(z + 1e-8)
    
    # 3. Shift so the global minimum is at 0
    free_energy -= np.min(free_energy)
    
    # Grid for plotting
    xx, yy = np.meshgrid(x_edges[:-1], y_edges[:-1])

    plt.figure(figsize=(10, 8))
    # 'nipy_spectral' or 'viridis_r' are great for FES
    contour = plt.contourf(xx, yy, free_energy.T, levels=20, cmap='RdBu')
    
    cbar = plt.colorbar(contour)
    cbar.set_label('Free Energy ($k_BT$)', rotation=270, labelpad=15)
    
    plt.title("Free Energy Surface (VAMP Projection of R)")
    plt.xlabel("VAMP 1")
    plt.ylabel("VAMP 2")
    
    plt.savefig("vamp_fes_plot.png", dpi=300)
    print(">> FES plot saved to vamp_fes_plot.png")

def run_fes_pipeline(pdb_path, traj_path, window=100, lag=600):
    print(">> Extracting kinetic features...")
    feat = pyemma.coordinates.featurizer(pdb_path)
    feat.add_backbone_torsions(periodic=False, cossin=True)
    
    dih_raw = pyemma.coordinates.load(traj_path, features=feat)
    if isinstance(dih_raw, list): dih_raw = dih_raw[0]
    
    dih_map = parse_pyemma_features([f"{i}: {d}" for i, d in enumerate(feat.describe())])
    r_feats = compute_r_sliding(dih_raw, dih_map, window=window)
    
    print(f">> Projecting into VAMP space (Lag={lag})...")
    vamp_model = VAMP(lagtime=lag, dim=2).fit(r_feats).fetch_model()
    projection = vamp_model.transform(r_feats)
    
    print(">> Calculating Free Energy Surface...")
    plot_fes(projection)

if __name__ == "__main__":
    PDB = "HP_IDR_ref.pdb"
    XTC = "HP_IDR_T7.xtc" 
    run_fes_pipeline(PDB, XTC)
