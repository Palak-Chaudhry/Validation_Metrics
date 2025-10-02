# Functional Group Analysis for De Novo Molecular Design (Protein-Conditioned & unconditioned)

This repository provides a set of scripts, data, and workflows to analyze functional group prevalence in chemical datasets (e.g., ChEMBL, generated compounds) and to perform validation of **protein-conditioned and unconditional de novo molecular design** using similarity-based metrics. It supports functional group frequency analysis, fingerprint-based clustering, and similarity evaluation between generated compounds and reference ligands.  

***

## Repository Structure  

### Notebooks  
- **Processing.ipynb**  
  Tutorial/notebook with the general workflow including:  
  - Validation metrics calculation and visualization  
  - Example plots and analysis routines  

### Python Scripts  
- ** zinc_smile.py** 
  Accumulates all SMILES representation of molecules from Zinc database assuming you have it downloaded. You can download the tranches using wget on zinc website and then unpack them using bash. Run this file once you've unpacked.
  
- **get_fnc_smiles.py**  
  Generates fragment SMILES representations from functional group SMARTS patterns matched against molecules (e.g., ChEMBL).  

- **count_fnc_smiles.py**  
  Counts the frequency of functional groups present in molecules for a given dataset. Produces a functional group–molecule incidence matrix.  

- **run.py**  
  Computes similarity scores between generated molecules and reference ligands in protein-conditioned de novo design tasks.  

- **run_parallel.py**  
  Parallelized version of `run.py` for faster computation.  

- **utils.py**  
  functional modules required for `run.py` and `run_parallel.py` 

### Data  
- **Chembl**
  - **Chembl_molecules.csv**  
    Source dataset of ChEMBL molecule SMILES.  

  - **fg_frequencies_chembl.csv**  
    Precomputed frequencies of each functional group across ChEMBL molecules.  

  - **mol_fg_matrix.csv**  
    Functional group incidence matrix (molecules × functional groups).  

- **gen_data/**  
  Same analysis outputs as above but applied to *generated datasets* (e.g., FM3, ADIT).  

### Functional Group Definitions  
- **FG/combined.csv**  
  Final curated list of functional group SMARTS patterns (from RDKit and Pat Walters).  
- Other files in `FG/` contain individual sets of functional group definitions.  

### Clustering and Fingerprints  
- **FG_Results/dist_matrix_morgan.pkl**  
  Tanimoto distance matrix of functional group fragment fingerprints using Morgan fingerprints.  

- **FG_Results/dist_matrix_rdkit.pkl**  
  Same as above but using RDKit fingerprints.  

- **FG_Results/Z_morgan.pkl**  
  Linkage matrix from hierarchical clustering of functional groups (Morgan fingerprints).  

- **FG_Results/Z_rdkit.pkl**  
  Linkage matrix for clustering using RDKit fingerprints.  

- **FG_Results/functional_group_smiles_fingerprints_frequency_no_duplicate.csv**  
  Final dataframe containing:  
  - Functional group fragment SMILES  
  - Fingerprints (Morgan and RDKit)  
  - Frequencies across different datasets  

### Protein-Conditioned De Novo Validation  
- **denovo_prot_val_results/samples_fixed_protein_ligand_denovo_***  
  Results from `run_parallel.py`, containing similarity score outputs for each protein–ligand system tested.  

***

## Usage Guide  

1. **Functional Group Analysis**  
   - Run `get_fnc_smiles.py` on a dataset to extract fragment SMILES.  
   - Use `count_fnc_smiles.py` to count functional group frequencies across molecules.  
   - Results are saved as frequency tables and functional group–molecule incidence matrices.  

2. **Fingerprint-Based Clustering**  
   - Use the pickle files in `FG_Results/` for downstream clustering or similarity analysis.  
   - Distance matrices (`dist_matrix_*.pkl`) can be loaded directly with `pandas`/`numpy`.  
   - Linkage matrices (`Z_*.pkl`) can be visualized for dendrogram construction.  

3. **De Novo Protein-Conditioned Validation**  
   - Run `run.py` or `run_parallel.py` to compute similarity scores between generated molecules and reference ligands for a protein target.  
   - Results are stored in `denovo_prot_val_results/`.  

***

## Outputs  

- Functional group frequencies (global statistics per dataset)  
- Functional group–molecule incidence matrices  
- Clustered functional group similarity trees (Morgan and RDKit fingerprints)  
- Protein-conditioned de novo design evaluation results (gen vs. reference similarity metrics)  
