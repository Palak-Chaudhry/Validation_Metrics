# import glob
# import os

# # Define your base and leaf folders
# X = "/net/galaxy/home/koes/icd3/moldiff/OMTRA/local/mlsb_runs_backup"
# # glob pattern to match the structure X/*/*/Y
# pattern = os.path.join(X, "*", "*", "samples_fixed_protein_ligand_denovo_condensed_*")

# # Get all matching paths
# for path in glob.glob(pattern):
#     print("Found folder:", path)

import glob
import os
import pandas as pd
from concurrent.futures import ThreadPoolExecutor

# Define your base folder and glob pattern
X = "./Data/ZINC/"
pattern = os.path.join(X, "*", "*", "*.smi")

# Function to read a single .smi file
def read_smi(path):
    try:
        df = pd.read_csv(path, sep=' ', header=0, names=['smiles', 'zinc_id'])
        return df
    except Exception as e:
        print(f"Failed to read {path}: {e}")
        return None

# Get all matching paths
all_paths = glob.glob(pattern)
print(all_paths)

# Use ThreadPoolExecutor to parallelize file reading
dfs = []
with ThreadPoolExecutor() as executor:
    for df in executor.map(read_smi, all_paths):
        if df is not None:
            dfs.append(df)

# Concatenate all DataFrames
zinc_db = pd.concat(dfs, ignore_index=True)

# Save the combined DataFrame to CSV
zinc_db.to_csv("./Data/ZINC/zinc_smiles.csv", index=False)

