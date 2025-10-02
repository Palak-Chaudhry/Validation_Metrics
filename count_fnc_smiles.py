import sys
import argparse
import numpy as np
import pandas as pd
from rdkit import Chem
from multiprocessing import Pool, cpu_count
from functools import partial


def count_fgs_for_molecules(smi_list,fg_mols):
    """Count functional groups for a list (chunk) of SMILES strings."""
    print(f"Processing chunk of {len(smi_list)} molecules...")
    total_count = np.zeros(len(fg_mols), dtype=int)
    for idx, smi in enumerate(smi_list, 1):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            counts = np.zeros(len(fg_mols), dtype=int)
            continue
        counts = np.array([len(mol.GetSubstructMatches(fg)) if fg is not None else 0 for fg in fg_mols])
        total_count += counts
        if idx % 500 == 0:
            print(f"  Processed {idx} molecules in this chunk...")
    print(f"Finished processing chunk of {len(smi_list)} molecules.")
    return np.array(total_count, dtype=int)

def count_fgs_serial(molecules_df,fg_mols,fg_names):
    print("Starting serial counting of functional groups...")
    df = pd.DataFrame(
        count_fgs_for_molecules(molecules_df['smiles'],fg_mols),
        columns=fg_names)
    print("Serial counting complete.")
    return df

def chunks(lst, n):
    """Yield successive n-sized chunks from list (or pd.Series)."""
    for i in range(0, len(lst), n):
        yield lst[i:i + n]

def count_fgs_parallel(molecules_df,fg_mols,fg_names, num_procs, chunk_size):
    print(f"Starting parallel counting using {num_procs} processes with chunk size {chunk_size}...")
    smiles = molecules_df['smiles'].tolist()
    chunks_to_process = list(chunks(smiles, chunk_size))
    print(f"Divided molecules into {len(chunks_to_process)} chunks.")
    with Pool(num_procs) as pool:
        func = partial(count_fgs_for_molecules, fg_mols=fg_mols)  # fg_mols fixed as argument
        chunk_results = pool.map(func, chunks_to_process)

    print("All chunks processed, combining results...")
    full_matrix = np.vstack(chunk_results)
    print("Results combined.")
    return pd.DataFrame(full_matrix, columns=fg_names)

def main(molecules,fg_mols,fg_names, num_processes, chunk_size, output_file):
    print(f"Counting functional groups with {num_processes} process(es), chunk size: {chunk_size}...")
    if num_processes == 1:
        count_df = count_fgs_serial(molecules,fg_mols,fg_names)
    else:
        count_df = count_fgs_parallel(molecules,fg_mols,fg_names, num_processes, chunk_size)
    count_df.to_csv(output_file)
    print("Counting & saving complete. Sample output:")
    print(count_df.shape)
    print(count_df.head())

if __name__ == "__main__":
    print("Starting script...")
    parser = argparse.ArgumentParser(description="Functional group counting script.")
    parser.add_argument('--num_processes', type=int, default=1,
                        help='Number of parallel processes to use (1 for serial)')
    parser.add_argument('--chunk_size', type=int, default=10000,
                        help='Number of molecules per chunk for each worker in parallel mode')
    parser.add_argument('--fg_file', type=str, default="./Data/FG/combined.csv",
                        help='File path for functional groups CSV')
    parser.add_argument('--output_file', type=str, default="./Data/Results/output.csv",
                        help='Output file path for combined matrix CSV')
    args = parser.parse_args()
    print(f"Arguments: {args}")
    max_procs = cpu_count()
    if args.num_processes < 1 or args.num_processes > max_procs:
        print(f"Error: num_processes must be between 1 and {max_procs}")
        sys.exit(1)

    if args.chunk_size < 1:
        print("Error: chunk_size must be a positive integer")
        sys.exit(1)

    print("Loading molecules from CSV...")
    #molecules = pd.read_csv('./Data/Mol/chembl_molecules.csv')
    molecules = pd.read_csv('./Data/ZINC/zinc_smiles.csv')
    print(f"Loaded {len(molecules)} molecules.")

    print("Loading functional groups SMARTS patterns...")
    x = pd.read_csv(args.fg_file)
    fg_smarts = x['New_smiles']
    fg_mols = [Chem.MolFromSmiles(s) for s in fg_smarts]
    
    main(molecules,fg_mols,fg_smarts.tolist(), args.num_processes, args.chunk_size, args.output_file)
    print("Script finished.")
