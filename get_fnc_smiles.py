import sys
import argparse
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem,rdFingerprintGenerator
from multiprocessing import Pool, cpu_count
from functools import partial

#fpgen = rdFingerprintGenerator.GetMorganGenerator()
def extract_fg_for_smiles_chunk(smi_list, fg_smarts):
    """Extract unique functional group SMILES and fingerprints from chunk of SMILES."""
    print(f"Processing chunk of {len(smi_list)} molecules...")
    fg_dict = {}
    fg_mols = [Chem.MolFromSmarts(str(s)) for s in fg_smarts]
    for mol_smiles in smi_list:
        mol = Chem.MolFromSmiles(mol_smiles)
        if mol is None:
            continue
        for fg_mol in fg_mols:
            if fg_mol is None:
                continue
            matches = mol.GetSubstructMatches(fg_mol)
            for match in matches:
                fg_sub_smiles = Chem.MolFragmentToSmiles(mol, match)
                if fg_sub_smiles not in fg_dict:
                    # mol_sub = Chem.MolFromSmiles(fg_sub_smiles)
                    # if mol_sub is None:
                    #     fp = [-1]*2048
                    # else:
                    #     fp = np.array(fpgen.GetFingerprintAsNumPy(mol_sub, radius = 2))
                    fg_dict[fg_sub_smiles] = Chem.MolToSmarts(fg_mol)
    return fg_dict



def extract_fg_serial(molecules_df, fg_smarts):
    print("Starting serial extraction of functional groups...")
    fg_dict = extract_fg_for_smiles_chunk(molecules_df['smiles'].tolist(), fg_smarts)
    print("Serial extraction complete.")
    return fg_dict


def chunks(lst, n):
    """Yield successive n-sized chunks from list or pd.Series."""
    for i in range(0, len(lst), n):
        yield lst[i:i + n]


def extract_fg_parallel(molecules_df, fg_smarts, num_procs, chunk_size):
    print(f"Starting parallel extraction using {num_procs} processes with chunk size {chunk_size}...")
    smiles_list = molecules_df['smiles'].tolist()
    chunked_smiles = list(chunks(smiles_list, chunk_size))
    print(f"Divided molecules into {len(chunked_smiles)} chunks.")
    with Pool(num_procs) as pool:
        func = partial(extract_fg_for_smiles_chunk, fg_smarts=fg_smarts)
        chunk_results = pool.map(func, chunked_smiles)

    print("All chunks processed, merging unique functional groups...")
    merged_dict = {}
    for d in chunk_results:
        for k, v in d.items():
            if k not in merged_dict:
                merged_dict[k] = v
    print("Merging complete.")
    return merged_dict


def build_df_from_dict(fg_dict):
    rows = []
    for fg_sub_smiles, fg_smarts in fg_dict.items():
        rows.append({
            'functional_group_smarts': fg_smarts,
            'functional_group_smiles': fg_sub_smiles,
            #'fingerprint': fp
        })
    df = pd.DataFrame(rows)
    return df



def main(molecules_df, fg_smarts, num_processes, chunk_size, output_file):
    print(f"Extracting functional groups with {num_processes} process(es), chunk size: {chunk_size}...")
    if num_processes == 1:
        fg_dict = extract_fg_serial(molecules_df, fg_smarts)
    else:
        fg_dict = extract_fg_parallel(molecules_df, fg_smarts, num_processes, chunk_size)
    print("Building dataframe from extracted functional groups.")
    fg_df = build_df_from_dict(fg_dict)
    fg_df.to_csv(output_file, index=False)
    print("Extraction & saving complete. Sample output:")
    print(fg_df.shape)
    print(fg_df.head())


if __name__ == "__main__":
    print("Starting script...")
    parser = argparse.ArgumentParser(description="Functional group extraction script.")
    parser.add_argument('--num_processes', type=int, default=1,
                        help='Number of parallel processes to use (1 for serial)')
    parser.add_argument('--chunk_size', type=int, default=10000,
                        help='Number of molecules per chunk for each worker in parallel mode')
    parser.add_argument('--fg_file', type=str, default="./Data/FG/combined.csv",
                        help='File path for functional groups CSV')
    parser.add_argument('--output_file', type=str, default="./Data/FG_Results/functional_group_smiles_new.csv",
                        help='Output file path for extraction results CSV')
    args = parser.parse_args()

    max_procs = cpu_count()
    if args.num_processes < 1 or args.num_processes > max_procs:
        print(f"Error: num_processes must be between 1 and {max_procs}")
        sys.exit(1)

    if args.chunk_size < 1:
        print("Error: chunk_size must be a positive integer")
        sys.exit(1)

    print("Loading molecules from CSV...")
    molecules = pd.read_csv('./Data/Chembl/chembl_molecules.csv')
    print(f"Loaded {len(molecules)} molecules.")

    print("Loading functional groups SMARTS patterns...")
    fg_df = pd.read_csv(args.fg_file)
    fg_smarts = fg_df['smarts']
    print(f"Loaded {len(fg_smarts)} functional group SMARTS patterns.")

    main(molecules, fg_smarts, args.num_processes, args.chunk_size, args.output_file)
    print("Script finished.")
