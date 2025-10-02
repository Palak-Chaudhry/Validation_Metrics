from rdkit import Chem
import chembl_downloader
import pandas as pd
import re
import numpy as np
from rdkit.Chem import DataStructs,rdFingerprintGenerator, AllChem
import pickle 
from sklearn.cluster import AgglomerativeClustering
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, fcluster


def load_molecules_from_sdf(sdf_path):
    supplier = Chem.SDMolSupplier(sdf_path)
    molecules = [mol for mol in supplier if mol is not None]
    return molecules

### Similarity to Nearest Neighbor (SNN) / Precision
def tanimoto_similarity(mol1, mol2, radius=2, nBits=1024):
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    fp1 = mfpgen.GetFingerprint(mol1)
    fp2 = mfpgen.GetFingerprint(mol2)
    return DataStructs.TanimotoSimilarity(fp1, fp2)

def calculate_snn_precision(reference_mols, generated_mols):
    max_similarities = []
    for gen_mol in generated_mols:
        similarities = [tanimoto_similarity(gen_mol, ref_mol) for ref_mol in reference_mols]
        max_sim = max(similarities) if similarities else 0
        max_similarities.append(max_sim)
    precision = np.mean(max_similarities) if max_similarities else 0
    return precision

### Internal Diversity
def compute_internal_diversity(molecules, p=1, radius=2, nBits=1024):
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    fps = [mfpgen.GetFingerprint(mol) for mol in molecules if mol is not None]
    # Compute fingerprints for all molecules
    n = len(fps)
    if n == 0:
        return 0.0
    # Compute average of Tanimoto similarity^p over all pairs (including diagonal)
    sim_sum = 0.0
    for i in range(n):
        for j in range(n):
            sim = DataStructs.TanimotoSimilarity(fps[i], fps[j])
            sim_sum += sim**p
    avg_sim_p = sim_sum / (n**2)
    # Calculate internal diversity IntDiv_p
    int_div = 1 - avg_sim_p**(1/p)
    return int_div

### Fragment Similarity
def count_fragments_frequency(molecules, fragment_smiles_list):
    # Precompile fragment SMARTS patterns
    frags = [Chem.MolFromSmiles(s) for s in fragment_smiles_list]
    freq = np.zeros(len(frags))
    for mol in molecules:
        for i, frag in enumerate(frags):
            matches = mol.GetSubstructMatches(frag)
            freq[i] += len(matches)
    return freq

def fragment_similarity(reference_molecules, generated_molecules, fragment_smiles_list):
    freq_ref = count_fragments_frequency(reference_molecules, fragment_smiles_list)
    freq_gen = count_fragments_frequency(generated_molecules, fragment_smiles_list)
    numerator = np.dot(freq_gen, freq_ref)
    denominator = (np.linalg.norm(freq_gen) * np.linalg.norm(freq_ref))
    if denominator == 0:
        return 0.0
    frag_sim = numerator / denominator
    return frag_sim

def get_clusters_children(linkage_matrix, distance_threshold):
    # Find cluster assignments for each original data point
    flat_clusters = fcluster(linkage_matrix, distance_threshold, criterion='distance')
    # Create a mapping from cluster label to indices of samples in that cluster
    clusters = {}
    for idx, label in enumerate(flat_clusters):
        clusters.setdefault(int(label), []).append(idx)
    return clusters

def get_functional_groups(molecule, fg_smiles_list, clusters, df):
    mol = Chem.MolFromSmiles(molecule)
    fg_mols = [Chem.MolFromSmiles(s) for s in fg_smiles_list]
    
    # Precompute SMILES --> cluster_id lookup
    smiles_to_cluster = {}
    for cluster_id, leaf_nodes in clusters.items():
        for s in df.iloc[leaf_nodes]['New_smiles']:
            smiles_to_cluster.setdefault(s, []).append(cluster_id)
            
    matched_fgs = []
    for fg_mol, fg_smiles in zip(fg_mols, fg_smiles_list):
        if mol.HasSubstructMatch(fg_mol):
            # Check if fg_smiles is present in the aggregated lookup
            cluster_ids = smiles_to_cluster.get(fg_smiles, [])
            for cid in cluster_ids:
                matched_fgs.append((fg_smiles, cid))
    return matched_fgs
