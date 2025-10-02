import sys
import argparse
import numpy as np
import pandas as pd
from rdkit import Chem
from multiprocessing import Pool, cpu_count
from functools import partial
from utils import *
import os
import pickle
import subprocess
import glob

if __name__ == "__main__":
    print("Starting script...")
    parser = argparse.ArgumentParser(description="Script to compare generated set with reference set")
    parser.add_argument('--input_folder', type=str, default="./Data/FG_Results/functional_group_smiles_fingerprints_frequency_no_duplicates.csv",
                        help='folder containing location of generated and reference set')
    parser.add_argument('--fg_file', type=str, default="./Data/FG_Results/functional_group_smiles_fingerprints_frequency_no_duplicates.csv",
                        help='File path for functional groups CSV')
    parser.add_argument('--output_folder', type=str, default="./Data/denovo_prot_val_results/",
                        help='Output file path for results CSV')
    args = parser.parse_args()
    print(f"Arguments: {args}")

    # Load fragment SMILES from CSV
    df = pd.read_csv(args.fg_file)
    fragment_smiles_list = df['New_smiles'].tolist()
    with open('./Data/FG_Results/Z_rdkit.pkl', 'rb') as f:
        Z = pickle.load(f)

    print("data loaded")
    print("Found folder:", args.input_folder)
    file_count = subprocess.check_output(f'ls "{args.input_folder}" | wc -l', shell=True, text=True)
    print("Number of files:", int(file_count.strip()))

    results = []
    for i in range(int(file_count)):
        sys_folder = args.input_folder + f"/sys_{i}_gt"
        if os.path.isdir(sys_folder):
            reference_sdf_path = f"{sys_folder}/ligand.sdf"
            generated_sdf_path = f"{sys_folder}/gen_ligands.sdf"
                
            reference_molecules = load_molecules_from_sdf(reference_sdf_path)
            generated_molecules = load_molecules_from_sdf(generated_sdf_path)
            print(f"no of generated molecules: {len(generated_molecules)}")
            print(f"no of reference molecules: {len(reference_molecules)}")
            print(f"Processing sys_{i}")
            print(f"Reference molecules: {reference_molecules}")
                
            precision_score = calculate_snn_precision(reference_molecules, generated_molecules)
            diversity = compute_internal_diversity(generated_molecules, p=2)
            frag_similarity = fragment_similarity(reference_molecules, generated_molecules, fragment_smiles_list)

            final1 = []
            final2 = []
            for j in [0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]:
                print(j)
                results_list1 = []
                results_list2 = []
                clusters = get_clusters_children(Z, j)
                    #print(f"Clusters at threshold {i}: {clusters}")
                for ref_mol in reference_molecules:
                    ref_smi = Chem.MolToSmiles(ref_mol)
                    ref_fgs = get_functional_groups(ref_smi, fragment_smiles_list, clusters,df)
                    ref_fg_clusters = [tup[1] for tup in ref_fgs]
                    #print(f"Reference functional groups dictionary: {ref_dict}")
                for gen_mol in generated_molecules:
                    gen_smi = Chem.MolToSmiles(gen_mol)
                    gen_fgs = get_functional_groups(gen_smi, fragment_smiles_list, clusters,df)
                    gen_fg_clusters = [tup[1] for tup in gen_fgs]
                        #print(f"Generated molecule: {gen_smi}, Functional Groups and Clusters: {gen_fgs}")
                    all_keys = sorted(set(k for k in ref_fg_clusters).union(set(k for k in gen_fg_clusters)))
                        # 2. Build aligned count vectors
                    ref_vec = np.array([ref_fg_clusters.count(key) for key in all_keys]).astype(float)
                    gen_vec = np.array([gen_fg_clusters.count(key) for key in all_keys]).astype(float)
                        # print(ref_vec,gen_vec)
                        # what fraction of all functional groups in ref and gen molecules are present in both?
                    result1 = np.sum(np.abs(ref_vec - gen_vec))/len(all_keys) 
                    result2 = len(list(set(ref_fg_clusters) & set(gen_fg_clusters)))/len(all_keys)
                    results_list1.append(result1)
                    results_list2.append(result2)
                final1.append(np.sum(results_list1)/len(generated_molecules))
                final2.append(np.sum(results_list2)/len(generated_molecules))
                        

            results.append({
                'System': f'sys_{i}',
                'Similarity_NN': precision_score,
                'Int_Diversity': diversity,
                'cosine_Sim_0': frag_similarity,
                'WS_Sim_0': final1[0],
                'WS_Sim_0.1': final1[1],
                'WS_Sim_0.2': final1[2],
                'WS_Sim_0.3': final1[3],
                'WS_Sim_0.4': final1[4],
                'WS_Sim_0.5': final1[5],
                'WS_Sim_0.6': final1[6],
                'WS_Sim_0.7': final1[7],
                'WS_Sim_0.8': final1[8],
                'WS_Sim_0.9': final1[9],
                'Frag_Sim_0': final2[0],
                'Frag_Sim_0.1': final2[1],
                'Frag_Sim_0.2': final2[2],
                'Frag_Sim_0.3': final2[3],
                'Frag_Sim_0.4': final2[4],
                'Frag_Sim_0.5': final2[5],
                'Frag_Sim_0.6': final2[6],
                'Frag_Sim_0.7': final2[7],
                'Frag_Sim_0.8': final2[8],
                'Frag_Sim_0.9': final2[9]})
            
        result_df = pd.DataFrame(results)
        print(result_df)

        input_folder_name = os.path.basename(os.path.normpath(args.input_folder))

            # Create the new output path by joining the output folder and the input folder name
        output_file_path = os.path.join(args.output_folder, input_folder_name)
        os.makedirs(output_file_path, exist_ok=True)

        # Save the result as result.csv within the new output path
        result_df.to_csv(os.path.join(output_file_path, "result.csv"), index=False)
        print(f"Results saved to {output_file_path + "/result.csv"}")



    # pattern = os.path.join(args.input_folder, "*", "*", "samples_fixed_protein_ligand_denovo_condensed_*")

    # Get all matching paths
#    for input_folder in glob.glob(pattern):
        # print("Found folder:", input_folder)
        # file_count = subprocess.check_output(f'ls "{input_folder}" | wc -l', shell=True, text=True)
        # print("Number of files:", int(file_count.strip()))

        # results = []
        # for i in range(int(file_count)):
        #     sys_folder = input_folder + f"/sys_{i}_gt"
        #     reference_sdf_path = f"{sys_folder}/ligand.sdf"
        #     generated_sdf_path = f"{sys_folder}/gen_ligands.sdf"
            
        #     reference_molecules = load_molecules_from_sdf(reference_sdf_path)
        #     generated_molecules = load_molecules_from_sdf(generated_sdf_path)
            
        #     print(f"Processing sys_{i}")
        #     print(f"Reference molecules: {reference_molecules}")
            
        #     precision_score = calculate_snn_precision(reference_molecules, generated_molecules)
        #     diversity = compute_internal_diversity(generated_molecules, p=2)
        #     frag_similarity = fragment_similarity(reference_molecules, generated_molecules, fragment_smiles_list)

        #     final1 = []
        #     final2 = []
        #     for j in [0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]:
        #         print(j)
        #         results_list1 = []
        #         results_list2 = []
        #         clusters = get_clusters_children(Z, j)
        #         #print(f"Clusters at threshold {i}: {clusters}")
        #         for ref_mol in reference_molecules:
        #             ref_smi = Chem.MolToSmiles(ref_mol)
        #             ref_fgs = get_functional_groups(ref_smi, fragment_smiles_list, clusters,df)
        #             ref_fg_clusters = [tup[1] for tup in ref_fgs]
        #         #print(f"Reference functional groups dictionary: {ref_dict}")
        #         for gen_mol in generated_molecules:
        #             gen_smi = Chem.MolToSmiles(gen_mol)
        #             gen_fgs = get_functional_groups(gen_smi, fragment_smiles_list, clusters,df)
        #             gen_fg_clusters = [tup[1] for tup in gen_fgs]
        #             #print(f"Generated molecule: {gen_smi}, Functional Groups and Clusters: {gen_fgs}")
        #             all_keys = sorted(set(k for k in ref_fg_clusters).union(set(k for k in gen_fg_clusters)))
        #             # 2. Build aligned count vectors
        #             ref_vec = np.array([ref_fg_clusters.count(key) for key in all_keys]).astype(float)
        #             gen_vec = np.array([gen_fg_clusters.count(key) for key in all_keys]).astype(float)
        #             # print(ref_vec,gen_vec)
        #             # what fraction of all functional groups in ref and gen molecules are present in both?
        #             result1 = np.sum(np.abs(ref_vec - gen_vec))/len(all_keys) 
        #             result2 = len(list(set(ref_fg_clusters) & set(gen_fg_clusters)))/len(all_keys)
        #             results_list1.append(result1)
        #             results_list2.append(result2)
        #         final1.append(np.sum(results_list1)/len(generated_molecules))
        #         final2.append(np.sum(results_list2)/len(generated_molecules))
                    

        #     results.append({
        #         'System': f'sys_{i}',
        #         'Similarity_NN': precision_score,
        #         'Int_Diversity': diversity,
        #         'cosine_Sim_0': frag_similarity,
        #         'WS_Sim_0': final1[0],
        #         'WS_Sim_0.1': final1[1],
        #         'WS_Sim_0.2': final1[2],
        #         'WS_Sim_0.3': final1[3],
        #         'WS_Sim_0.4': final1[4],
        #         'WS_Sim_0.5': final1[5],
        #         'WS_Sim_0.6': final1[6],
        #         'WS_Sim_0.7': final1[7],
        #         'WS_Sim_0.8': final1[8],
        #         'WS_Sim_0.9': final1[9],
        #         'Frag_Sim_0': final2[0],
        #         'Frag_Sim_0.1': final2[1],
        #         'Frag_Sim_0.2': final2[2],
        #         'Frag_Sim_0.3': final2[3],
        #         'Frag_Sim_0.4': final2[4],
        #         'Frag_Sim_0.5': final2[5],
        #         'Frag_Sim_0.6': final2[6],
        #         'Frag_Sim_0.7': final2[7],
        #         'Frag_Sim_0.8': final2[8],
        #         'Frag_Sim_0.9': final2[9]})
        
        # result_df = pd.DataFrame(results)
        # print(result_df)

        # input_folder_name = os.path.basename(os.path.normpath(input_folder))

        # # Create the new output path by joining the output folder and the input folder name
        # output_file_path = os.path.join(args.output_folder, input_folder_name)
        # os.makedirs(output_file_path, exist_ok=True)

        # # Save the result as result.csv within the new output path
        # result_df.to_csv(os.path.join(output_file_path, "result.csv"), index=False)
        # print(f"Results saved to {output_file_path + "/result.csv"}")

