#!/usr/bin/env python3
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Iterable

import anndata as ad
import numpy as np
import pandas as pd

# ===================== CONFIG =====================
INPUT_H5AD = Path("/mnt/18T/chibao/atlas/data/00_raw_data/AIDAv2DataFreezeCT.h5ad")
OUT_DIR = Path("/mnt/18T/chibao/atlas/data/00_phase0")

# Defaults
MIN_TOTAL_CELLS_STEP1 = 500
MIN_B_CELLS_STEP2 = 100
MIN_BCR_CELLS_STEP3 = 30

AGE_GROUP2_CUTOFF = 50
AGE_BINS = [19, 32, 40, 49, 77]
AGE_LABELS = ["19-32", "33-40", "41-49", "50-77"]

# B-cell labels
B_CELL_LABELS = {
    "naive_B",
    "memory_B_IGHMhi",
    "memory_B_IGHMlo",
    "memory_B_unknown",
    "atypical_B",
    "B_unknown",
}

REQUIRED_CORE_COLS = [
    "donor_id",
    "development_stage",
    "sex",
    "self_reported_ethnicity",
    "author_cell_type",
]

OPTIONAL_METADATA_COLS = [
    "Country",
    "population_group",
    "ancestry",
    "cohort",
    "study",
    "sample_id",
    "batch",
]

# Different names
COLUMN_ALIASES = {
    "donor_id": ["donor_id", "donor", "donorID", "patient_id", "participant_id"],
    "development_stage": ["development_stage", "age", "age_group", "developmental_stage"],
    "sex": ["sex", "gender"],
    "self_reported_ethnicity": [
        "self_reported_ethnicity",
        "ethnicity",
        "population",
        "self_reported_population",
    ],
    "author_cell_type": ["author_cell_type", "cell_type", "celltype", "annotation", "cell_type_author"],
    "Country": ["Country", "country"],
}

NULL_LIKE = {
    "",
    "na",
    "n/a",
    "nan",
    "none",
    "null",
    "unknown",
    "unk",
    "not available",
    "missing",
}

BCR_REGEX = re.compile(
    r"(bcr|vdj|clono|cdr3|isotype|productive|high.?conf|chain|heavy|light|igh|igk|igl|v_gene|j_gene)",
    flags=re.IGNORECASE,
)


# ===================== HELPERS =====================
def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def first_non_null(x: pd.Series):
    x = x.dropna()
    return x.iloc[0] if not x.empty else pd.NA


def normalize_string_series(s: pd.Series) -> pd.Series:
    out = s.astype("string").str.strip()
    lowered = out.str.lower()
    out = out.mask(lowered.isin(NULL_LIKE), pd.NA)
    return out


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Input H5AD does not exist: {path}")


def resolve_column(obs_columns: Iterable[str], canonical_name: str) -> str | None:
    aliases = COLUMN_ALIASES.get(canonical_name, [canonical_name])
    obs_set = set(obs_columns)
    for cand in aliases:
        if cand in obs_set:
            return cand
    return None


def build_column_map(obs_columns: Iterable[str]) -> dict[str, str | None]:
    mapping: dict[str, str | None] = {}
    for canonical in set(REQUIRED_CORE_COLS + OPTIONAL_METADATA_COLS):
        mapping[canonical] = resolve_column(obs_columns, canonical)
    return mapping


def extract_age_years(stage_series: pd.Series) -> pd.Series:
    # Works for values like "19 years", "50-77", "adult_32", etc.
    age = stage_series.astype("string").str.extract(r"(\d+(?:\.\d+)?)")[0]
    return pd.to_numeric(age, errors="coerce")


def add_age_metadata(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "age_years" in df.columns and df["age_years"].notna().any():
        df["age_years"] = pd.to_numeric(df["age_years"], errors="coerce")
    else:
        df["age_years"] = extract_age_years(df["development_stage"])

    df["age_group2"] = pd.Series(pd.NA, index=df.index, dtype="object")
    has_age = df["age_years"].notna()
    df.loc[has_age & (df["age_years"] < AGE_GROUP2_CUTOFF), "age_group2"] = "young_under50"
    df.loc[has_age & (df["age_years"] >= AGE_GROUP2_CUTOFF), "age_group2"] = "old_50plus"

    df["age_group4"] = pd.cut(
        df["age_years"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
        include_lowest=True,
    )
    return df


def infer_major_cell_type(label: str | pd.NA) -> str:
    if pd.isna(label):
        return "Unknown"

    s = str(label).strip().lower()

    # Keep B-cell rules first because several labels contain generic immune words.
    if s in {x.lower() for x in B_CELL_LABELS} or re.search(r"\bb[_-]|\bb cell|naive_b|memory_b|atypical_b", s):
        return "B_cell"
    if re.search(r"plasma|plasmablast", s):
        return "Plasma"
    if re.search(r"treg|tfh|cd4|cd8|naive_t|memory_t|cytotoxic_t|t_cell|^t$|\bt\b", s):
        return "T_cell"
    if re.search(r"\bnk\b|natural killer", s):
        return "NK_cell"
    if re.search(r"pdc|plasmacytoid dendritic", s):
        return "pDC"
    if re.search(r"\bdc\b|dendritic", s):
        return "DC"
    if re.search(r"monocyte|macrophage|myeloid|neutrophil|mast|c1qc|spp1|osteoclast", s):
        return "Myeloid"
    if re.search(r"eryth|rbc|red blood", s):
        return "Erythroid"
    if re.search(r"megakary|platelet", s):
        return "Megakaryocyte"
    if re.search(r"stem|progenitor|hsc", s):
        return "Progenitor"
    return "Other_or_review"


def donor_consistency_report(df: pd.DataFrame) -> pd.DataFrame:
    group = df.groupby("donor_id", dropna=False, observed=False)
    report = group.agg(
        total_cells=("cell_id", "size"),
        n_development_stage=("development_stage", "nunique"),
        n_age_years=("age_years", "nunique"),
        n_age_group2=("age_group2", "nunique"),
        n_age_group4=("age_group4", "nunique"),
        n_sex=("sex", "nunique"),
        n_ethnicity=("self_reported_ethnicity", "nunique"),
        n_country=("Country", "nunique") if "Country" in df.columns else ("cell_id", lambda x: 0),
        n_cell_types=("author_cell_type", "nunique"),
        n_major_cell_types=("major_cell_type", "nunique"),
    ).reset_index()

    consistency_cols = [
        "n_development_stage",
        "n_age_years",
        "n_age_group2",
        "n_age_group4",
        "n_sex",
        "n_ethnicity",
    ]
    if "Country" in df.columns:
        consistency_cols.append("n_country")

    report["has_metadata_inconsistency"] = report[consistency_cols].gt(1).any(axis=1)
    return report


def detect_bcr_columns(obs: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in obs.columns if BCR_REGEX.search(c)]
    rows = []
    for col in cols:
        s = obs[col]
        non_null = int(s.notna().sum())
        dtype = str(s.dtype)
        n_unique = int(s.nunique(dropna=True))
        example_values = s.dropna().astype("string").head(5).tolist()
        rows.append(
            {
                "column": col,
                "dtype": dtype,
                "non_null_cells": non_null,
                "non_null_fraction": round(non_null / len(obs), 6),
                "n_unique_non_null": n_unique,
                "example_values": " | ".join(map(str, example_values)),
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=[
                "column",
                "dtype",
                "non_null_cells",
                "non_null_fraction",
                "n_unique_non_null",
                "example_values",
            ]
        )

    return pd.DataFrame(rows).sort_values(["non_null_cells", "column"], ascending=[False, True])


def guess_bcr_presence(obs: pd.DataFrame, audit_df: pd.DataFrame) -> pd.Series:
    if audit_df.empty:
        return pd.Series(False, index=obs.index, name="has_bcr_metadata")

    priority_patterns = [
        r"clonotype",
        r"cdr3",
        r"productive",
        r"isotype",
        r"high.?conf",
        r"vdj",
        r"bcr",
    ]
    priority_cols: list[str] = []

    for patt in priority_patterns:
        matched = [c for c in audit_df["column"].tolist() if re.search(patt, c, flags=re.IGNORECASE)]
        for m in matched:
            if m not in priority_cols:
                priority_cols.append(m)

    if not priority_cols:
        priority_cols = audit_df["column"].tolist()

    present = pd.Series(False, index=obs.index)
    for col in priority_cols:
        present = present | obs[col].notna()
    present.name = "has_bcr_metadata"
    return present


def save_table(df: pd.DataFrame, out_base: Path) -> Path:
    """
    Prefer parquet for large tables, fall back to compressed CSV.
    Returns the actual saved path.
    """
    try:
        parquet_path = out_base.with_suffix(".parquet")
        df.to_parquet(parquet_path, index=False)
        return parquet_path
    except Exception:
        csv_path = out_base.with_suffix(".csv.gz")
        df.to_csv(csv_path, index=False)
        return csv_path


def main() -> None:
    setup_logging()
    require_file(INPUT_H5AD)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    logging.info("Loading H5AD in backed mode: %s", INPUT_H5AD)
    adata = ad.read_h5ad(INPUT_H5AD, backed="r")
    n_cells, n_genes = adata.shape
    logging.info("Atlas shape: %s cells x %s genes", f"{n_cells:,}", f"{n_genes:,}")

    obs = adata.obs.copy()
    obs.insert(0, "cell_id", obs.index.astype("string"))

    column_map = build_column_map(obs.columns)
    missing_required = [k for k in REQUIRED_CORE_COLS if column_map.get(k) is None]
    if missing_required:
        raise KeyError(
            "Missing required metadata columns in obs. "
            f"Required canonical names not found: {missing_required}.\n"
            f"Available columns include: {list(obs.columns[:50])} ..."
        )

    # Standardized metadata frame.
    keep_cols: dict[str, pd.Series] = {"cell_id": obs["cell_id"]}
    for canonical in REQUIRED_CORE_COLS + OPTIONAL_METADATA_COLS:
        source_col = column_map.get(canonical)
        if source_col is not None:
            keep_cols[canonical] = obs[source_col]

    meta = pd.DataFrame(keep_cols)

    # Normalize string-like columns.
    for col in meta.columns:
        if col != "cell_id":
            meta[col] = normalize_string_series(meta[col])

    meta = add_age_metadata(meta)
    meta["is_bcell"] = meta["author_cell_type"].isin(B_CELL_LABELS)
    meta["major_cell_type"] = meta["author_cell_type"].map(infer_major_cell_type)

    # BCR audit and provisional cell-level flag.
    bcr_audit = detect_bcr_columns(obs)
    if not bcr_audit.empty:
        logging.info("Detected %d candidate BCR/VDJ-related columns in obs.", len(bcr_audit))
        has_bcr = guess_bcr_presence(obs, bcr_audit)
        meta["has_bcr_metadata"] = has_bcr.values
    else:
        logging.info("No candidate BCR/VDJ-related columns detected in obs. External join is likely required.")
        meta["has_bcr_metadata"] = False

    # Unique fine labels table.
    celltype_counts = (
        meta.groupby("author_cell_type", dropna=False, observed=False)
        .agg(
            n_cells=("cell_id", "size"),
            n_donors=("donor_id", pd.Series.nunique),
            major_cell_type=("major_cell_type", first_non_null),
        )
        .reset_index()
        .sort_values("n_cells", ascending=False)
    )

    unresolved_celltypes = celltype_counts[celltype_counts["major_cell_type"] == "Other_or_review"].copy()

    # Donor consistency + donor master table.
    consistency = donor_consistency_report(meta)

    donor_meta = (
        meta.groupby("donor_id", dropna=False, as_index=False, observed=False)
        .agg(
            development_stage=("development_stage", first_non_null),
            age_years=("age_years", first_non_null),
            age_group2=("age_group2", first_non_null),
            age_group4=("age_group4", first_non_null),
            sex=("sex", first_non_null),
            self_reported_ethnicity=("self_reported_ethnicity", first_non_null),
            Country=("Country", first_non_null) if "Country" in meta.columns else ("cell_id", lambda x: pd.NA),
            total_cells=("cell_id", "size"),
            total_b_cells=("is_bcell", "sum"),
            total_bcr_cells=("has_bcr_metadata", "sum"),
            n_major_cell_types=("major_cell_type", "nunique"),
            n_fine_cell_types=("author_cell_type", "nunique"),
        )
    )

    donor_master = donor_meta.merge(consistency, on="donor_id", how="left", suffixes=("", "_consistency"))
    donor_master["b_cell_fraction_of_total"] = donor_master["total_b_cells"] / donor_master["total_cells"]
    donor_master["bcr_fraction_of_total"] = donor_master["total_bcr_cells"] / donor_master["total_cells"]
    donor_master["bcr_fraction_of_b"] = np.where(
        donor_master["total_b_cells"] > 0,
        donor_master["total_bcr_cells"] / donor_master["total_b_cells"],
        np.nan,
    )

    donor_master["metadata_complete"] = (
        donor_master["donor_id"].notna()
        & donor_master["age_years"].notna()
        & donor_master["age_group2"].notna()
        & donor_master["sex"].notna()
        & donor_master["self_reported_ethnicity"].notna()
        & ~donor_master["has_metadata_inconsistency"]
    )
    if "Country" in donor_master.columns:
        donor_master["metadata_complete"] = donor_master["metadata_complete"] & donor_master["Country"].notna()

    donor_master["step1_ready"] = donor_master["metadata_complete"] & (
        donor_master["total_cells"] >= MIN_TOTAL_CELLS_STEP1
    )
    donor_master["step2_ready"] = donor_master["step1_ready"] & (
        donor_master["total_b_cells"] >= MIN_B_CELLS_STEP2
    )
    donor_master["step3_ready"] = donor_master["step2_ready"] & (
        donor_master["total_bcr_cells"] >= MIN_BCR_CELLS_STEP3
    )

    donor_master = donor_master.sort_values(
        ["step3_ready", "step2_ready", "step1_ready", "self_reported_ethnicity", "donor_id"],
        ascending=[False, False, False, True, True],
    ).reset_index(drop=True)

    # Precompute donor-level count matrices
    donor_major_counts = (
        meta.groupby(["donor_id", "major_cell_type"], dropna=False, observed=False)
        .size()
        .rename("n_cells")
        .reset_index()
        .pivot(index="donor_id", columns="major_cell_type", values="n_cells")
        .fillna(0)
        .astype(int)
        .reset_index()
    )

    donor_fine_counts_long = (
        meta.groupby(["donor_id", "author_cell_type"], dropna=False, observed=False)
        .size()
        .rename("n_cells")
        .reset_index()
        .sort_values(["donor_id", "n_cells"], ascending=[True, False])
    )

    # Save
    logging.info("Saving Phase 0 outputs to %s", OUT_DIR)
    saved_paths = {}
    saved_paths["cell_metadata"] = str(save_table(meta, OUT_DIR / "phase0_cell_metadata_enriched"))
    saved_paths["donor_master"] = str(save_table(donor_master, OUT_DIR / "phase0_donor_master_table"))
    saved_paths["donor_consistency"] = str(save_table(consistency, OUT_DIR / "phase0_donor_consistency_report"))
    saved_paths["unique_celltypes"] = str(save_table(celltype_counts, OUT_DIR / "phase0_unique_fine_celltypes"))
    saved_paths["unresolved_celltypes"] = str(save_table(unresolved_celltypes, OUT_DIR / "phase0_celltypes_needing_manual_review"))
    saved_paths["donor_major_counts"] = str(save_table(donor_major_counts, OUT_DIR / "phase0_donor_major_cell_counts"))
    saved_paths["donor_fine_counts_long"] = str(save_table(donor_fine_counts_long, OUT_DIR / "phase0_donor_fine_cell_counts_long"))

    if not bcr_audit.empty:
        saved_paths["bcr_column_audit"] = str(save_table(bcr_audit, OUT_DIR / "phase0_bcr_column_audit"))

    column_map_df = pd.DataFrame(
        {"canonical_name": list(column_map.keys()), "source_column": list(column_map.values())}
    ).sort_values("canonical_name")
    saved_paths["column_map"] = str(save_table(column_map_df, OUT_DIR / "phase0_column_map"))

    summary = {
        "input_h5ad": str(INPUT_H5AD),
        "n_cells": int(n_cells),
        "n_genes": int(n_genes),
        "n_donors_total": int(meta["donor_id"].nunique(dropna=True)),
        "n_donors_metadata_complete": int(donor_master["metadata_complete"].sum()),
        "n_donors_step1_ready": int(donor_master["step1_ready"].sum()),
        "n_donors_step2_ready": int(donor_master["step2_ready"].sum()),
        "n_donors_step3_ready": int(donor_master["step3_ready"].sum()),
        "n_b_cells_total": int(meta["is_bcell"].sum()),
        "n_bcr_cells_total": int(meta["has_bcr_metadata"].sum()),
        "age_group2_counts": meta["age_group2"].value_counts(dropna=False).to_dict(),
        "age_group4_counts": meta["age_group4"].astype("string").value_counts(dropna=False).to_dict(),
        "major_cell_type_counts": meta["major_cell_type"].value_counts(dropna=False).to_dict(),
        "required_core_columns": REQUIRED_CORE_COLS,
        "column_map": column_map,
        "thresholds": {
            "MIN_TOTAL_CELLS_STEP1": MIN_TOTAL_CELLS_STEP1,
            "MIN_B_CELLS_STEP2": MIN_B_CELLS_STEP2,
            "MIN_BCR_CELLS_STEP3": MIN_BCR_CELLS_STEP3,
        },
        "saved_paths": saved_paths,
    }

    summary_path = OUT_DIR / "phase0_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    saved_paths["summary_json"] = str(summary_path)

    logging.info("Phase 0 complete.")
    logging.info("Total donors: %s", f"{summary['n_donors_total']:,}")
    logging.info("Step 1 ready donors: %s", f"{summary['n_donors_step1_ready']:,}")
    logging.info("Step 2 ready donors: %s", f"{summary['n_donors_step2_ready']:,}")
    logging.info("Step 3 ready donors: %s", f"{summary['n_donors_step3_ready']:,}")
    logging.info("Total B cells: %s", f"{summary['n_b_cells_total']:,}")
    logging.info("Total BCR-linked candidate cells: %s", f"{summary['n_bcr_cells_total']:,}")
    logging.info("Key output: %s", saved_paths["donor_master"])
    logging.info("Key output: %s", saved_paths["cell_metadata"])


if __name__ == "__main__":
    main()