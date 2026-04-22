#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_INPUT_DIR = Path("/mnt/18T/chibao/atlas/data/05_phase2_bcell_aim1_abundance")
DEFAULT_OUTPUT_DIR = Path("/mnt/18T/chibao/atlas/data/05_phase2_bcell_aim1_abundance/tables")

AGE2_ORDER = ["young_under50", "old_50plus"]
AGE4_ORDER = ["19_32", "33_40", "41_49", "50_77"]


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required JSON not found: {path}")
    return json.loads(path.read_text())



def load_table(input_dir: Path, stem: str) -> pd.DataFrame:
    pq = input_dir / f"{stem}.parquet"
    csv = input_dir / f"{stem}.csv.gz"
    csv_plain = input_dir / f"{stem}.csv"
    if pq.exists():
        return pd.read_parquet(pq)
    if csv.exists():
        return pd.read_csv(csv)
    if csv_plain.exists():
        return pd.read_csv(csv_plain)
    raise FileNotFoundError(f"Could not find {pq} or {csv} or {csv_plain}")



def write_csv(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)



def canonicalize_categories(donor_df: pd.DataFrame) -> pd.DataFrame:
    out = donor_df.copy()
    for col in ["age_group2", "age_group4", "sex", "self_reported_ethnicity", "Country"]:
        if col in out.columns:
            out[col] = out[col].astype("string").str.strip()
    return out



def fmt_range(min_val: Any, max_val: Any) -> str:
    if pd.isna(min_val) or pd.isna(max_val):
        return "NA"
    try:
        return f"{int(float(min_val))}-{int(float(max_val))}"
    except Exception:
        return f"{min_val}-{max_val}"



def safe_get(df: pd.DataFrame, col: str, default=np.nan):
    return df[col] if col in df.columns else pd.Series([default] * len(df), index=df.index)



def value_or_na(df: pd.DataFrame, col: str, row: int = 0):
    if col not in df.columns or len(df) <= row:
        return np.nan
    return df.iloc[row][col]



def build_s8(summary: dict[str, Any], donor_df: pd.DataFrame) -> pd.DataFrame:
    cohort = summary.get("cohort_summary", {})
    rows: list[dict[str, Any]] = []

    rows.append({"panel": "A_cohort_overview", "metric": "n_donors_total", "group": "all", "value": cohort.get("n_donors", np.nan)})
    rows.append({"panel": "A_cohort_overview", "metric": "median_total_cells_all", "group": "all", "value": cohort.get("median_total_cells_all", np.nan)})
    rows.append({"panel": "A_cohort_overview", "metric": "median_total_b_cells", "group": "all", "value": cohort.get("median_total_b_cells", np.nan)})
    rows.append({"panel": "A_cohort_overview", "metric": "median_b_prop_all", "group": "all", "value": cohort.get("median_b_prop_all", np.nan)})
    rows.append({"panel": "A_cohort_overview", "metric": "n_donors_b_zero_cells", "group": "all", "value": cohort.get("n_donors_b_zero_cells", np.nan)})
    rows.append({"panel": "A_cohort_overview", "metric": "n_donors_b_lt10_cells", "group": "all", "value": cohort.get("n_donors_b_lt10_cells", np.nan)})
    rows.append({"panel": "A_cohort_overview", "metric": "n_donors_b_lt20_cells", "group": "all", "value": cohort.get("n_donors_b_lt20_cells", np.nan)})
    rows.append({"panel": "A_cohort_overview", "metric": "total_b_cells_included_cohort", "group": "all", "value": cohort.get("total_b_cells_included_cohort", np.nan)})

    for group, n in cohort.get("age_group2_counts", {}).items():
        sub = donor_df[donor_df["age_group2"] == group].copy()
        rows.append({
            "panel": "B_age_group2",
            "metric": "n_donors",
            "group": group,
            "value": n,
            "median_age_years": sub["age_years"].median() if len(sub) else np.nan,
            "age_range": fmt_range(sub["age_years"].min() if len(sub) else np.nan, sub["age_years"].max() if len(sub) else np.nan),
            "median_total_cells_all": sub["total_cells_all"].median() if len(sub) else np.nan,
            "median_total_b_cells": sub["total_b_cells"].median() if len(sub) else np.nan,
            "median_b_prop_all": sub["b_prop_all"].median() if len(sub) else np.nan,
        })

    for group, n in cohort.get("age_group4_counts", {}).items():
        sub = donor_df[donor_df["age_group4"] == group].copy()
        rows.append({
            "panel": "C_age_group4",
            "metric": "n_donors",
            "group": group,
            "value": n,
            "median_age_years": sub["age_years"].median() if len(sub) else np.nan,
            "age_range": fmt_range(sub["age_years"].min() if len(sub) else np.nan, sub["age_years"].max() if len(sub) else np.nan),
            "median_total_cells_all": sub["total_cells_all"].median() if len(sub) else np.nan,
            "median_total_b_cells": sub["total_b_cells"].median() if len(sub) else np.nan,
            "median_b_prop_all": sub["b_prop_all"].median() if len(sub) else np.nan,
        })

    for group, n in cohort.get("sex_counts", {}).items():
        sub = donor_df[donor_df["sex"] == group].copy()
        rows.append({
            "panel": "D_sex",
            "metric": "n_donors",
            "group": group,
            "value": n,
            "median_age_years": sub["age_years"].median() if len(sub) else np.nan,
            "age_range": fmt_range(sub["age_years"].min() if len(sub) else np.nan, sub["age_years"].max() if len(sub) else np.nan),
            "median_total_b_cells": sub["total_b_cells"].median() if len(sub) else np.nan,
            "median_b_prop_all": sub["b_prop_all"].median() if len(sub) else np.nan,
        })

    for group, n in cohort.get("ethnicity_counts", {}).items():
        sub = donor_df[donor_df["self_reported_ethnicity"] == group].copy()
        rows.append({
            "panel": "E_ethnicity",
            "metric": "n_donors",
            "group": group,
            "value": n,
            "median_age_years": sub["age_years"].median() if len(sub) else np.nan,
            "age_range": fmt_range(sub["age_years"].min() if len(sub) else np.nan, sub["age_years"].max() if len(sub) else np.nan),
            "median_total_b_cells": sub["total_b_cells"].median() if len(sub) else np.nan,
            "median_b_prop_all": sub["b_prop_all"].median() if len(sub) else np.nan,
        })

    return pd.DataFrame(rows)



def build_s9(donor_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for grp in AGE2_ORDER:
        sub = donor_df[donor_df["age_group2"] == grp].copy()
        if len(sub) == 0:
            continue
        rows.append({
            "panel": "A_age_group2",
            "group": grp,
            "n_donors": int(sub["donor_id"].nunique()),
            "median_b_prop_all": float(sub["b_prop_all"].median()),
            "iqr25_b_prop_all": float(sub["b_prop_all"].quantile(0.25)),
            "iqr75_b_prop_all": float(sub["b_prop_all"].quantile(0.75)),
            "mean_b_prop_all": float(sub["b_prop_all"].mean()),
            "sd_b_prop_all": float(sub["b_prop_all"].std(ddof=1)),
            "min_b_prop_all": float(sub["b_prop_all"].min()),
            "max_b_prop_all": float(sub["b_prop_all"].max()),
            "median_total_b_cells": float(sub["total_b_cells"].median()),
            "mean_total_b_cells": float(sub["total_b_cells"].mean()),
            "median_total_cells_all": float(sub["total_cells_all"].median()),
        })

    for grp in AGE4_ORDER:
        sub = donor_df[donor_df["age_group4"] == grp].copy()
        if len(sub) == 0:
            continue
        rows.append({
            "panel": "B_age_group4",
            "group": grp,
            "n_donors": int(sub["donor_id"].nunique()),
            "median_b_prop_all": float(sub["b_prop_all"].median()),
            "iqr25_b_prop_all": float(sub["b_prop_all"].quantile(0.25)),
            "iqr75_b_prop_all": float(sub["b_prop_all"].quantile(0.75)),
            "mean_b_prop_all": float(sub["b_prop_all"].mean()),
            "sd_b_prop_all": float(sub["b_prop_all"].std(ddof=1)),
            "min_b_prop_all": float(sub["b_prop_all"].min()),
            "max_b_prop_all": float(sub["b_prop_all"].max()),
            "median_total_b_cells": float(sub["total_b_cells"].median()),
            "mean_total_b_cells": float(sub["total_b_cells"].mean()),
            "median_total_cells_all": float(sub["total_cells_all"].median()),
        })

    return pd.DataFrame(rows)



def build_s10(age2: pd.DataFrame, age4: pd.DataFrame, cont: pd.DataFrame, extreme: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    if len(age2):
        r = age2.iloc[0]
        rows.append({
            "panel": "A_binary_age_model",
            "outcome": r.get("value_col", "log10_b_prop_all"),
            "analysis": r.get("analysis"),
            "n_donors": r.get("n_donors"),
            "n_young": r.get("n_young"),
            "n_old": r.get("n_old"),
            "median_young": r.get("median_young"),
            "median_old": r.get("median_old"),
            "delta_median_old_minus_young": r.get("delta_median_old_minus_young"),
            "mw_pvalue": r.get("mw_pvalue"),
            "mw_fdr_bh": r.get("mw_fdr_bh"),
            "model_formula": r.get("model_formula"),
            "coefficient": r.get("coef_old_vs_young"),
            "standard_error": r.get("se_old_vs_young"),
            "t_statistic": r.get("t_old_vs_young"),
            "p_value": r.get("pvalue_old_vs_young"),
            "fdr_bh": r.get("model_fdr_bh"),
            "model_r2": r.get("model_r2"),
            "direction": r.get("direction"),
            "model_status": r.get("model_status"),
        })

    if len(age4):
        r = age4.iloc[0]
        rows.append({
            "panel": "B_agegroup4_overall_model",
            "outcome": r.get("value_col", "log10_b_prop_all"),
            "analysis": r.get("analysis"),
            "n_donors": r.get("n_donors"),
            "median_19_32": r.get("median_19_32"),
            "median_33_40": r.get("median_33_40"),
            "median_41_49": r.get("median_41_49"),
            "median_50_77": r.get("median_50_77"),
            "kruskal_pvalue": r.get("kruskal_pvalue"),
            "kruskal_fdr_bh": r.get("kruskal_fdr_bh"),
            "model_formula": r.get("model_formula"),
            "overall_agegroup4_pvalue": r.get("overall_agegroup4_pvalue"),
            "overall_agegroup4_fdr_bh": r.get("overall_agegroup4_fdr_bh"),
            "oldest_vs_youngest_coef": r.get("oldest_vs_youngest_coef"),
            "oldest_vs_youngest_se": r.get("oldest_vs_youngest_se"),
            "oldest_vs_youngest_t": r.get("oldest_vs_youngest_t"),
            "oldest_vs_youngest_pvalue": r.get("oldest_vs_youngest_pvalue"),
            "oldest_vs_youngest_fdr_bh": r.get("oldest_vs_youngest_fdr_bh"),
            "direction_oldest_vs_youngest": r.get("direction_oldest_vs_youngest"),
            "model_r2": r.get("model_r2"),
            "model_status": r.get("model_status"),
        })

    if len(extreme):
        r = extreme.iloc[0]
        rows.append({
            "panel": "C_extreme_bin_50_77_vs_19_32",
            "outcome": r.get("value_col", "log10_b_prop_all"),
            "analysis": r.get("analysis"),
            "n_donors": r.get("n_donors"),
            "n_19_32": r.get("n_19_32"),
            "n_50_77": r.get("n_50_77"),
            "median_19_32": r.get("median_19_32"),
            "median_50_77": r.get("median_50_77"),
            "delta_median_50_77_minus_19_32": r.get("delta_median_50_77_minus_19_32"),
            "mw_pvalue": r.get("mw_pvalue"),
            "mw_fdr_bh": r.get("mw_fdr_bh"),
            "model_formula": r.get("model_formula"),
            "coefficient": r.get("coef_50_77_vs_19_32"),
            "standard_error": r.get("se_50_77_vs_19_32"),
            "t_statistic": r.get("t_50_77_vs_19_32"),
            "p_value": r.get("pvalue_50_77_vs_19_32"),
            "fdr_bh": r.get("fdr_50_77_vs_19_32"),
            "model_r2": r.get("model_r2"),
            "direction": r.get("direction"),
            "model_status": r.get("model_status"),
        })

    if len(cont):
        r = cont.iloc[0]
        rows.append({
            "panel": "D_continuous_age_model",
            "outcome": r.get("value_col", "log10_b_prop_all"),
            "analysis": r.get("analysis"),
            "n_donors": r.get("n_donors"),
            "median_19_32": r.get("median_19_32"),
            "median_33_40": r.get("median_33_40"),
            "median_41_49": r.get("median_41_49"),
            "median_50_77": r.get("median_50_77"),
            "spearman_r": r.get("spearman_r"),
            "spearman_pvalue": r.get("spearman_pvalue"),
            "spearman_fdr_bh": r.get("spearman_fdr_bh"),
            "model_formula": r.get("model_formula"),
            "coefficient": r.get("age_years_coef"),
            "standard_error": r.get("age_years_se"),
            "t_statistic": r.get("age_years_t"),
            "p_value": r.get("age_years_pvalue"),
            "fdr_bh": r.get("model_age_years_fdr_bh"),
            "model_r2": r.get("model_r2"),
            "direction": r.get("direction"),
            "model_status": r.get("model_status"),
        })

    return pd.DataFrame(rows)



def build_s11(interaction: pd.DataFrame, sex_strat: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    if len(interaction):
        r = interaction.iloc[0]
        rows.append({
            "panel": "A_age_by_sex_interaction",
            "outcome": r.get("value_col", "log10_b_prop_all"),
            "analysis": r.get("analysis"),
            "n_donors": r.get("n_donors"),
            "model_formula": r.get("model_formula"),
            "interaction_term": r.get("interaction_term"),
            "interaction_coefficient": r.get("interaction_coef"),
            "standard_error": r.get("interaction_se"),
            "t_statistic": r.get("interaction_t"),
            "p_value": r.get("interaction_pvalue"),
            "fdr_bh": r.get("interaction_fdr_bh"),
            "model_r2": r.get("model_r2"),
            "interpretation": r.get("interpretation"),
            "model_status": r.get("model_status"),
        })

    if len(sex_strat):
        for _, r in sex_strat.iterrows():
            rows.append({
                "panel": f"B_{r.get('sex')}_continuous_age_model",
                "outcome": r.get("value_col", "log10_b_prop_all"),
                "analysis": r.get("analysis"),
                "sex": r.get("sex"),
                "n_donors": r.get("n_donors"),
                "age_range": r.get("age_range"),
                "model_formula": r.get("model_formula"),
                "coefficient": r.get("age_years_coef"),
                "standard_error": r.get("age_years_se"),
                "t_statistic": r.get("age_years_t"),
                "p_value": r.get("age_years_pvalue"),
                "fdr_bh": r.get("model_age_years_fdr_bh"),
                "model_r2": r.get("model_r2"),
                "direction": r.get("direction"),
                "model_status": r.get("model_status"),
            })

    return pd.DataFrame(rows)



def build_s12(age2_np: pd.DataFrame, age4_np: pd.DataFrame, cont_np: pd.DataFrame, extreme_np: pd.DataFrame, ev_np: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    if len(age2_np):
        r = age2_np.iloc[0]
        rows.append({
            "panel": "A_binary_no_platelet",
            "analysis": r.get("analysis"),
            "denominator": "total_cells_no_platelet",
            "coefficient": r.get("coef_old_vs_young"),
            "standard_error": r.get("se_old_vs_young"),
            "p_value": r.get("pvalue_old_vs_young"),
            "fdr_bh": r.get("model_fdr_bh"),
            "direction": r.get("direction"),
            "model_status": r.get("model_status"),
        })
    if len(age4_np):
        r = age4_np.iloc[0]
        rows.append({
            "panel": "B_agegroup4_no_platelet",
            "analysis": r.get("analysis"),
            "denominator": "total_cells_no_platelet",
            "overall_agegroup4_pvalue": r.get("overall_agegroup4_pvalue"),
            "overall_agegroup4_fdr_bh": r.get("overall_agegroup4_fdr_bh"),
            "oldest_vs_youngest_coef": r.get("oldest_vs_youngest_coef"),
            "oldest_vs_youngest_pvalue": r.get("oldest_vs_youngest_pvalue"),
            "oldest_vs_youngest_fdr_bh": r.get("oldest_vs_youngest_fdr_bh"),
            "direction": r.get("direction_oldest_vs_youngest"),
            "model_status": r.get("model_status"),
        })
    if len(cont_np):
        r = cont_np.iloc[0]
        rows.append({
            "panel": "C_continuous_no_platelet",
            "analysis": r.get("analysis"),
            "denominator": "total_cells_no_platelet",
            "spearman_r": r.get("spearman_r"),
            "spearman_pvalue": r.get("spearman_pvalue"),
            "spearman_fdr_bh": r.get("spearman_fdr_bh"),
            "coefficient": r.get("age_years_coef"),
            "standard_error": r.get("age_years_se"),
            "p_value": r.get("age_years_pvalue"),
            "fdr_bh": r.get("model_age_years_fdr_bh"),
            "direction": r.get("direction"),
            "model_status": r.get("model_status"),
        })
    if len(extreme_np):
        r = extreme_np.iloc[0]
        rows.append({
            "panel": "D_extreme_50_77_vs_19_32_no_platelet",
            "analysis": r.get("analysis"),
            "denominator": "total_cells_no_platelet",
            "coefficient": r.get("coef_50_77_vs_19_32"),
            "standard_error": r.get("se_50_77_vs_19_32"),
            "p_value": r.get("pvalue_50_77_vs_19_32"),
            "fdr_bh": r.get("fdr_50_77_vs_19_32"),
            "direction": r.get("direction"),
            "model_status": r.get("model_status"),
        })
    if len(ev_np):
        r = ev_np.iloc[0]
        rows.append({
            "panel": "E_cross_model_evidence_no_platelet",
            "analysis": r.get("analysis"),
            "binary_direction": r.get("binary_direction"),
            "binary_fdr": r.get("binary_fdr"),
            "continuous_direction": r.get("continuous_direction"),
            "continuous_fdr": r.get("continuous_fdr"),
            "oldest_vs_youngest_direction": r.get("oldest_vs_youngest_direction"),
            "oldest_vs_youngest_fdr": r.get("oldest_vs_youngest_fdr"),
            "agegroup4_oldest_vs_youngest_direction": r.get("agegroup4_oldest_vs_youngest_direction"),
            "agegroup4_oldest_vs_youngest_fdr": r.get("agegroup4_oldest_vs_youngest_fdr"),
            "age_sex_interaction_fdr": r.get("age_sex_interaction_fdr"),
            "direction_concordance_across_age_lenses": r.get("direction_concordance_across_age_lenses"),
            "summary_interpretation": r.get("summary_interpretation"),
            "possible_sex_modified_pattern": r.get("possible_sex_modified_pattern"),
        })

    return pd.DataFrame(rows)



def build_manifest(files: list[tuple[str, str, str]]) -> pd.DataFrame:
    return pd.DataFrame(files, columns=["file_name", "label", "description"])



def build_readme_text() -> str:
    return (
        "B-cell Aim 1 supplementary tables\n"
        "================================\n\n"
        "This directory contains manuscript-oriented CSV tables for the analysis:\n"
        "Total B-cell abundance is preserved across adulthood but shows sex-modified age trajectories.\n\n"
        "Table mapping\n"
        "- Supplementary_Table_S8_bcell_aim1_cohort_and_qc.csv\n"
        "  Cohort composition and donor-level B-cell QC summary.\n"
        "- Supplementary_Table_S9_bcell_aim1_descriptives_by_age_groups.csv\n"
        "  Donor-level descriptive statistics of total B-cell abundance across age groups.\n"
        "- Supplementary_Table_S10_bcell_aim1_primary_inferential_models.csv\n"
        "  Primary binary, ordered/extreme-bin, and continuous-age inferential models.\n"
        "- Supplementary_Table_S11_bcell_aim1_age_sex_interaction_and_stratified_models.csv\n"
        "  Age-by-sex interaction model and sex-stratified continuous-age models.\n"
        "- Supplementary_Table_S12_bcell_aim1_no_platelet_sensitivity.csv\n"
        "  Sensitivity analyses under the no-platelet denominator.\n"
        "- Supplementary_Table_manifest.csv\n"
        "  Manifest describing each file.\n"
    )



def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Create manuscript-oriented supplementary CSV tables for B-cell Aim 1 abundance analysis.")
    p.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR, help="Directory containing Aim 1 analysis outputs.")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory to save supplementary CSV tables.")
    return p.parse_args()



def main() -> None:
    setup_logging()
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    logging.info("Loading Aim 1 B-cell abundance outputs from %s", args.input_dir)
    summary = load_json(args.input_dir / "bcell_age_abundance_summary.json")
    donor_df = canonicalize_categories(load_table(args.input_dir, "bcell_age_abundance_donor_table"))

    age2_primary = load_table(args.input_dir, "bcell_age_abundance_stats_agegroup2_primary_all_cells")
    age4_primary = load_table(args.input_dir, "bcell_age_abundance_stats_agegroup4_primary_all_cells")
    cont_primary = load_table(args.input_dir, "bcell_age_abundance_stats_continuous_primary_all_cells")
    extreme_primary = load_table(args.input_dir, "bcell_age_abundance_stats_extreme_19_32_vs_50_77_primary_all_cells")
    interaction_primary = load_table(args.input_dir, "bcell_age_abundance_stats_age_sex_interaction_primary_all_cells")
    sex_strat_primary = load_table(args.input_dir, "bcell_age_abundance_stats_stratified_by_sex_primary_all_cells")

    # Sensitivity tables are expected from the workflow; fail loudly if absent.
    age2_no_platelet = load_table(args.input_dir, "bcell_age_abundance_stats_agegroup2_no_platelet")
    age4_no_platelet = load_table(args.input_dir, "bcell_age_abundance_stats_agegroup4_no_platelet")
    cont_no_platelet = load_table(args.input_dir, "bcell_age_abundance_stats_continuous_no_platelet")
    extreme_no_platelet = load_table(args.input_dir, "bcell_age_abundance_stats_extreme_19_32_vs_50_77_no_platelet")
    evidence_no_platelet = load_table(args.input_dir, "bcell_age_abundance_evidence_summary_no_platelet")

    s8 = build_s8(summary, donor_df)
    s9 = build_s9(donor_df)
    s10 = build_s10(age2_primary, age4_primary, cont_primary, extreme_primary)
    s11 = build_s11(interaction_primary, sex_strat_primary)
    s12 = build_s12(age2_no_platelet, age4_no_platelet, cont_no_platelet, extreme_no_platelet, evidence_no_platelet)

    out_s8 = args.output_dir / "Supplementary_Table_S8_bcell_aim1_cohort_and_qc.csv"
    out_s9 = args.output_dir / "Supplementary_Table_S9_bcell_aim1_descriptives_by_age_groups.csv"
    out_s10 = args.output_dir / "Supplementary_Table_S10_bcell_aim1_primary_inferential_models.csv"
    out_s11 = args.output_dir / "Supplementary_Table_S11_bcell_aim1_age_sex_interaction_and_stratified_models.csv"
    out_s12 = args.output_dir / "Supplementary_Table_S12_bcell_aim1_no_platelet_sensitivity.csv"
    out_manifest = args.output_dir / "Supplementary_Table_manifest.csv"
    out_readme = args.output_dir / "README_bcell_aim1_supplementary_tables.txt"

    write_csv(s8, out_s8)
    write_csv(s9, out_s9)
    write_csv(s10, out_s10)
    write_csv(s11, out_s11)
    write_csv(s12, out_s12)

    manifest = build_manifest([
        (out_s8.name, "Supplementary Table S8", "Cohort composition and donor-level B-cell abundance QC summary."),
        (out_s9.name, "Supplementary Table S9", "Donor-level descriptive statistics of total B-cell abundance across age groups."),
        (out_s10.name, "Supplementary Table S10", "Primary binary, ordered/extreme-bin, and continuous-age inferential models for total B-cell abundance."),
        (out_s11.name, "Supplementary Table S11", "Age-by-sex interaction model and sex-stratified continuous-age models for total B-cell abundance."),
        (out_s12.name, "Supplementary Table S12", "Sensitivity analyses using the no-platelet denominator, including cross-model evidence summary."),
    ])
    write_csv(manifest, out_manifest)
    out_readme.write_text(build_readme_text())

    logging.info("Created supplementary tables in %s", args.output_dir)
    logging.info("Wrote %s", out_s8)
    logging.info("Wrote %s", out_s9)
    logging.info("Wrote %s", out_s10)
    logging.info("Wrote %s", out_s11)
    logging.info("Wrote %s", out_s12)
    logging.info("Wrote %s", out_manifest)
    logging.info("Wrote %s", out_readme)


if __name__ == "__main__":
    main()