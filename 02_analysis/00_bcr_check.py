import scanpy as sc
import pandas as pd
import numpy as np
import os

def analyze_bcr_criteria(file_path, version_label):
    print(f"\n--- Analyzing {version_label} ---")
    if not os.path.exists(file_path):
        print(f"❌ Error: File not found at {file_path}")
        return None
    
    # Load metadata
    adata = sc.read_h5ad(file_path, backed='r')
    
    # 1. Stats
    n_cells = adata.n_obs
    n_genes = adata.n_vars
    
    # 2. Identify BCR-related metadata columns
    bcr_cols = [col for col in adata.obs.columns if any(x in col.lower() for x in ['bcr', 'clone', 'chain', 'igh', 'igl', 'igk'])]
    
    # 3. Quantify B Cell populations
    cell_type_col = next((col for col in ['cell_type', 'author_cell_type', 'cell_type_ontology_term_id'] if col in adata.obs.columns), None)
    
    b_cell_count = 0
    if cell_type_col:
        b_cell_mask = adata.obs[cell_type_col].str.contains('B cell|plasma', case=False, na=False)
        b_cell_count = b_cell_mask.sum()
    
    # 4. Check for Clonal Information
    has_clones = any('clone' in col.lower() for col in bcr_cols)
    clone_stats = "N/A"
    if has_clones:
        clone_col = next(col for col in bcr_cols if 'clone' in col.lower())
        clone_stats = adata.obs[clone_col].nunique()

    # 5. Check Immunoglobulin Gene Expression (in .var)
    ig_genes = [g for g in adata.var_names if g.startswith(('IGH', 'IGK', 'IGL'))]
    
    summary = {
        "Version": version_label,
        "Total Cells": n_cells,
        "Total Genes": n_genes,
        "B Cells Identified": b_cell_count,
        "BCR Metadata Cols": len(bcr_cols),
        "Unique Clonotypes": clone_stats,
        "IG Genes Found": len(ig_genes)
    }
    
    return summary, bcr_cols

# Paths
path_v1 = "/mnt/18T/chibao/atlas/data/00_raw_data/AIDAv1DataFreezeCT.h5ad"
path_v2 = "/mnt/18T/chibao/atlas/data/00_raw_data/AIDAv2DataFreezeCT_cell_gene.h5ad"

# Run
res_v1, cols_v1 = analyze_bcr_criteria(path_v1, "AIDA v1")
res_v2, cols_v2 = analyze_bcr_criteria(path_v2, "AIDA v2")

# Table
if res_v1 and res_v2:
    df_comp = pd.DataFrame([res_v1, res_v2]).set_index("Version")
    print("\n==================================================")
    print("        AIDA BCR COMPARISON SUMMARY")
    print("==================================================")
    print(df_comp.T)
    
    print("\n[V1 BCR Columns]:", cols_v1)
    print("[V2 BCR Columns]:", cols_v2)
    
    # Specific Logic: Check if V2 added more specific chain info
    new_cols = set(cols_v2) - set(cols_v1)
    if new_cols:
        print(f"\n✨ New BCR metadata found in V2: {new_cols}")