#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import math
import re
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from scipy.stats import mannwhitneyu, kruskal, spearmanr
    SCIPY_AVAILABLE = True
except Exception:
    SCIPY_AVAILABLE = False

try:
    import statsmodels.formula.api as smf
    from statsmodels.stats.multitest import multipletests
    STATSMODELS_AVAILABLE = True
except Exception:
    STATSMODELS_AVAILABLE = False

# ===================== DEFAULT PATHS =====================
DEFAULT_INPUT_H5AD = Path("/mnt/18T/chibao/atlas/data/00_raw_data/AIDAv2DataFreezeCT.h5ad")
DEFAULT_PHASE0_5_DIR = Path("/mnt/18T/chibao/atlas/data/02_phase0_5")
DEFAULT_OUT_DIR = Path("/mnt/18T/chibao/atlas/data/05_phase2_bcell_aim1_abundance")

# ===================== ANALYSIS LOCK =====================
AGE2_ORDER = ["young_under50", "old_50plus"]
AGE4_ORDER = ["19_32", "33_40", "41_49", "50_77"]
EXTREME_BINS = ["19_32", "50_77"]

PRIMARY_BCELL_MAJOR = "B_cell"
PRIMARY_DENOMINATOR = "total_cells_all"
SENSITIVITY_DENOMINATOR = "total_cells_no_platelet"
SMOOTHING_COUNT = 0.5
MIN_DONORS_PER_GROUP_FOR_MODEL = 8
MIN_DONORS_PER_ETHNICITY_STRATIFIED_MODEL = 20
MIN_AGE_RANGE_YEARS_FOR_ETHNICITY_STRATIFIED_MODEL = 10

# locked refined fine labels for optional QC / reporting
B_FINE_LABELS = {
    "naive_B",
    "memory_B_IGHMhi",
    "memory_B_IGHMlo",
    "memory_B_unknown",
    "atypical_B",
    "B_unknown",
}

LYMPHOID_MAJOR_LABELS = {"B_cell", "T_cell", "NK_cell", "Plasma"}


# ===================== HELPERS =====================
def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def save_table(df: pd.DataFrame, path_no_suffix: Path) -> Path:
    path_no_suffix.parent.mkdir(parents=True, exist_ok=True)
    try:
        out = path_no_suffix.with_suffix(".parquet")
        df.to_parquet(out, index=False)
        return out
    except Exception:
        out = path_no_suffix.with_suffix(".csv.gz")
        df.to_csv(out, index=False, compression="gzip")
        return out


def load_table(path_no_suffix: Path) -> pd.DataFrame:
    pq = path_no_suffix.with_suffix(".parquet")
    csv = path_no_suffix.with_suffix(".csv.gz")
    if pq.exists():
        return pd.read_parquet(pq)
    if csv.exists():
        return pd.read_csv(csv)
    raise FileNotFoundError(f"Could not find {pq} or {csv}")


def normalize_string_series(s: pd.Series) -> pd.Series:
    return s.astype("string").str.strip()


def normalize_dash_string_series(s: pd.Series) -> pd.Series:
    return (
        normalize_string_series(s)
        .str.replace(r"[\u2010\u2011\u2012\u2013\u2014\u2212]", "-", regex=True)
        .str.replace(r"\s+", "", regex=True)
    )


def canonicalize_age_group2(s: pd.Series) -> pd.Series:
    out = normalize_dash_string_series(s).str.lower()
    mapping = {
        "young_under50": "young_under50",
        "young-under50": "young_under50",
        "youngunder50": "young_under50",
        "under50": "young_under50",
        "<50": "young_under50",
        "lt50": "young_under50",
        "old_50plus": "old_50plus",
        "old-50plus": "old_50plus",
        "old50plus": "old_50plus",
        "50plus": "old_50plus",
        "50+": "old_50plus",
        ">=50": "old_50plus",
        "ge50": "old_50plus",
    }
    out = out.replace(mapping)
    out = pd.Series(
        np.where(out.str.contains(r"young|under50|<50|lt50", na=False), "young_under50", out),
        index=out.index,
        dtype="string",
    )
    out = pd.Series(
        np.where(out.str.contains(r"old|50plus|50\+|>=50|ge50", na=False), "old_50plus", out),
        index=out.index,
        dtype="string",
    )
    out = out.where(out.isin(AGE2_ORDER), pd.NA)
    return out


def canonicalize_age_group4(s: pd.Series) -> pd.Series:
    raw = normalize_dash_string_series(s)

    def _canon_one(val: Any) -> Any:
        if pd.isna(val):
            return pd.NA
        text = str(val)
        direct = {
            "19_32": "19_32",
            "33_40": "33_40",
            "41_49": "41_49",
            "50_77": "50_77",
            "19-32": "19_32",
            "33-40": "33_40",
            "41-49": "41_49",
            "50-77": "50_77",
        }
        if text in direct:
            return direct[text]
        nums = re.findall(r"\d+", text)
        if len(nums) >= 2:
            pair = f"{int(nums[0])}_{int(nums[1])}"
            if pair in AGE4_ORDER:
                return pair
        return pd.NA

    return raw.map(_canon_one).astype("string")


def ensure_columns(df: pd.DataFrame, cols: list[str], fill_value: int = 0) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        if col not in out.columns:
            out[col] = fill_value
    return out


def benjamini_hochberg(pvals: pd.Series) -> pd.Series:
    p = pd.to_numeric(pvals, errors="coerce")
    if STATSMODELS_AVAILABLE:
        mask = p.notna()
        out = pd.Series(np.nan, index=p.index, dtype=float)
        if mask.any():
            out.loc[mask] = multipletests(p.loc[mask], method="fdr_bh")[1]
        return out

    mask = p.notna()
    out = pd.Series(np.nan, index=p.index, dtype=float)
    vals = p.loc[mask].to_numpy(dtype=float)
    if len(vals) == 0:
        return out
    order = np.argsort(vals)
    ranked = vals[order]
    n = len(ranked)
    adj = np.empty(n, dtype=float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        rank = i + 1
        val = ranked[i] * n / rank
        prev = min(prev, val)
        adj[i] = prev
    adj = np.minimum(adj, 1.0)
    original = np.empty(n, dtype=float)
    original[order] = adj
    out.loc[mask] = original
    return out


def set_categorical_orders(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "age_group2" in out.columns:
        out["age_group2"] = pd.Categorical(out["age_group2"], categories=AGE2_ORDER, ordered=True)
    if "age_group4" in out.columns:
        out["age_group4"] = pd.Categorical(out["age_group4"], categories=AGE4_ORDER, ordered=True)
    return out


def choose_covariates(df: pd.DataFrame) -> list[str]:
    covs: list[str] = []
    for col in ["sex", "self_reported_ethnicity"]:
        if col in df.columns and df[col].notna().sum() > 0 and df[col].astype("string").nunique(dropna=True) > 1:
            covs.append(f"C({col})")
    return covs


def find_term(params_index: pd.Index, term_contains: str) -> str | None:
    candidates = [x for x in params_index if term_contains in str(x)]
    return candidates[0] if candidates else None


def effect_direction_label(x: float | None) -> str:
    if x is None or pd.isna(x):
        return "NA"
    if x > 0:
        return "higher"
    if x < 0:
        return "lower"
    return "no_change"


def safe_log10_prop(count: float, denom: float) -> float:
    if pd.isna(count) or pd.isna(denom) or denom <= 0:
        return np.nan
    return math.log10((count + SMOOTHING_COUNT) / (denom + 1.0))


# ===================== DATA LOADING =====================
def load_full_obs(input_h5ad: Path) -> pd.DataFrame:
    if not input_h5ad.exists():
        raise FileNotFoundError(f"Input H5AD not found: {input_h5ad}")
    logging.info("Loading full object in backed mode: %s", input_h5ad)
    adata = ad.read_h5ad(input_h5ad, backed="r")
    obs = adata.obs.copy()
    obs.insert(0, "cell_id", obs.index.astype("string"))
    logging.info(f"Full object loaded: {adata.n_obs:,} cells x {adata.n_vars:,} genes")
    return obs


def build_analysis_cell_table(
    full_obs: pd.DataFrame,
    phase0_5_dir: Path,
    keep_all_cells_from_object: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    logging.info("Loading Phase 0.5 outputs from %s", phase0_5_dir)
    cell_meta = load_table(phase0_5_dir / "phase0_5_cell_metadata_refined")
    donor_master = load_table(phase0_5_dir / "phase0_5_donor_master_refined")

    # normalize strings
    for df in [cell_meta, donor_master, full_obs]:
        for col in [c for c in ["cell_id", "donor_id", "sex", "self_reported_ethnicity", "Country", "age_group2", "age_group4", "major_cell_type_refined", "author_cell_type"] if c in df.columns]:
            df[col] = normalize_string_series(df[col])

    donor_master["age_group2"] = canonicalize_age_group2(donor_master["age_group2"])
    donor_master["age_group4"] = canonicalize_age_group4(donor_master["age_group4"])
    donor_master = set_categorical_orders(donor_master)

    # We still use the full object as source-of-truth for cell presence, then attach locked refined labels.
    merged = full_obs[["cell_id"]].merge(
        cell_meta,
        on="cell_id",
        how="left",
        validate="one_to_one",
    )

    # QC: how many cells from full object received refined annotation?
    n_unmapped = int(merged["major_cell_type_refined"].isna().sum())
    if n_unmapped > 0:
        logging.warning(
            f"{n_unmapped:,} cells from the full object do not have refined Phase 0.5 metadata. They will be dropped from donor-level abundance analysis."
        )
    merged = merged[merged["donor_id"].notna() & merged["major_cell_type_refined"].notna()].copy()

    donor_master["phase1_include_default"] = donor_master["phase1_include_default"].fillna(False).astype(bool)
    donor_master["likely_control"] = donor_master["likely_control"].fillna(False).astype(bool)

    analysis_donors = donor_master[donor_master["phase1_include_default"] & ~donor_master["likely_control"]].copy()
    merged = merged[merged["donor_id"].isin(analysis_donors["donor_id"])].copy()

    # attach locked donor metadata to every cell
    donor_cols = [
        "donor_id",
        "age_years",
        "age_group2",
        "age_group4",
        "sex",
        "self_reported_ethnicity",
        "Country",
        "phase1_include_default",
        "likely_control",
    ]
    donor_attach = analysis_donors[donor_cols].drop_duplicates("donor_id")
    merged = merged.drop(columns=[c for c in donor_cols if c in merged.columns and c != "donor_id"], errors="ignore")
    merged = merged.merge(donor_attach, on="donor_id", how="left", validate="many_to_one")

    merged["is_b_cell_main"] = merged["major_cell_type_refined"].eq(PRIMARY_BCELL_MAJOR)
    merged["is_b_cell_fine_locked"] = merged["author_cell_type"].isin(B_FINE_LABELS)
    merged["is_lymphoid_denominator"] = merged["major_cell_type_refined"].isin(LYMPHOID_MAJOR_LABELS)
    merged["is_platelet"] = merged["major_cell_type_refined"].eq("Platelet")

    return merged, analysis_donors


# ===================== DONOR-LEVEL TABLES =====================
def build_donor_abundance_table(cells: pd.DataFrame, analysis_donors: pd.DataFrame) -> pd.DataFrame:
    counts = (
        cells.groupby("donor_id", observed=False)
        .agg(
            total_cells_all=("cell_id", "size"),
            total_cells_no_platelet=("is_platelet", lambda x: int((~x).sum())),
            total_b_cells=("is_b_cell_main", "sum"),
            total_b_cells_fine_locked=("is_b_cell_fine_locked", "sum"),
            total_lymphoid_cells=("is_lymphoid_denominator", "sum"),
            total_platelet_cells=("is_platelet", "sum"),
            n_unique_major_cell_types=("major_cell_type_refined", pd.Series.nunique),
            n_unique_author_cell_types=("author_cell_type", pd.Series.nunique),
        )
        .reset_index()
    )

    # Drop overlapping donor-level count columns from phase0.5 donor table
    # so recomputed counts from the full object keep their original names.
    overlap = [c for c in counts.columns if c != "donor_id" and c in analysis_donors.columns]
    if overlap:
        logging.info("Dropping overlapping columns from analysis_donors before merge: %s", ", ".join(overlap))

    base = analysis_donors.drop(columns=overlap, errors="ignore").copy()
    out = base.merge(counts, on="donor_id", how="left", validate="one_to_one")

    for col in [
        "total_cells_all",
        "total_cells_no_platelet",
        "total_b_cells",
        "total_b_cells_fine_locked",
        "total_lymphoid_cells",
        "total_platelet_cells",
        "n_unique_major_cell_types",
        "n_unique_author_cell_types",
    ]:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0).astype(int)

    out["b_prop_all"] = np.where(out[PRIMARY_DENOMINATOR] > 0, out["total_b_cells"] / out[PRIMARY_DENOMINATOR], np.nan)
    out["b_prop_no_platelet"] = np.where(out[SENSITIVITY_DENOMINATOR] > 0, out["total_b_cells"] / out[SENSITIVITY_DENOMINATOR], np.nan)
    out["b_prop_lymphoid"] = np.where(out["total_lymphoid_cells"] > 0, out["total_b_cells"] / out["total_lymphoid_cells"], np.nan)

    out["log10_b_prop_all"] = [safe_log10_prop(c, d) for c, d in zip(out["total_b_cells"], out[PRIMARY_DENOMINATOR])]
    out["log10_b_prop_no_platelet"] = [safe_log10_prop(c, d) for c, d in zip(out["total_b_cells"], out[SENSITIVITY_DENOMINATOR])]
    out["log10_b_prop_lymphoid"] = [safe_log10_prop(c, d) for c, d in zip(out["total_b_cells"], out["total_lymphoid_cells"])]

    out["b_zero_cells"] = out["total_b_cells"].eq(0)
    out["b_lt10_cells"] = out["total_b_cells"].lt(10)
    out["b_lt20_cells"] = out["total_b_cells"].lt(20)

    return out


def build_group_descriptives(donor_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    age2 = (
        donor_df.groupby("age_group2", observed=False)
        .agg(
            n_donors=("donor_id", "nunique"),
            median_age_years=("age_years", "median"),
            median_total_cells_all=("total_cells_all", "median"),
            median_total_b_cells=("total_b_cells", "median"),
            mean_b_prop_all=("b_prop_all", "mean"),
            median_b_prop_all=("b_prop_all", "median"),
            iqr25_b_prop_all=("b_prop_all", lambda x: x.quantile(0.25)),
            iqr75_b_prop_all=("b_prop_all", lambda x: x.quantile(0.75)),
        )
        .reset_index()
    )
    age4 = (
        donor_df.groupby("age_group4", observed=False)
        .agg(
            n_donors=("donor_id", "nunique"),
            median_age_years=("age_years", "median"),
            median_total_cells_all=("total_cells_all", "median"),
            median_total_b_cells=("total_b_cells", "median"),
            mean_b_prop_all=("b_prop_all", "mean"),
            median_b_prop_all=("b_prop_all", "median"),
            iqr25_b_prop_all=("b_prop_all", lambda x: x.quantile(0.25)),
            iqr75_b_prop_all=("b_prop_all", lambda x: x.quantile(0.75)),
        )
        .reset_index()
    )
    return age2, age4


def build_cohort_qc_summary(donor_df: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {"metric": "n_donors", "value": int(donor_df['donor_id'].nunique())},
        {"metric": "n_donors_young_under50", "value": int((donor_df['age_group2'].astype('string') == 'young_under50').sum())},
        {"metric": "n_donors_old_50plus", "value": int((donor_df['age_group2'].astype('string') == 'old_50plus').sum())},
        {"metric": "median_total_cells_all", "value": float(donor_df['total_cells_all'].median())},
        {"metric": "median_total_b_cells", "value": float(donor_df['total_b_cells'].median())},
        {"metric": "median_b_prop_all", "value": float(donor_df['b_prop_all'].median())},
        {"metric": "n_donors_b_zero_cells", "value": int(donor_df['b_zero_cells'].sum())},
        {"metric": "n_donors_b_lt10_cells", "value": int(donor_df['b_lt10_cells'].sum())},
        {"metric": "n_donors_b_lt20_cells", "value": int(donor_df['b_lt20_cells'].sum())},
        {"metric": "total_b_cells_included_cohort", "value": int(donor_df['total_b_cells'].sum())},
        {"metric": "female_donors", "value": int((donor_df['sex'].astype('string') == 'female').sum())},
        {"metric": "male_donors", "value": int((donor_df['sex'].astype('string') == 'male').sum())},
    ]
    return pd.DataFrame(rows)


# ===================== STATS =====================
def run_agegroup2_model(
    donor_df: pd.DataFrame,
    value_col: str,
    analysis_label: str,
) -> pd.DataFrame:
    sub = donor_df[donor_df[value_col].notna()].copy()
    sub = set_categorical_orders(sub)
    record: dict[str, Any] = {
        "analysis": analysis_label,
        "value_col": value_col,
        "n_donors": int(sub["donor_id"].nunique()),
        "n_young": int((sub["age_group2"].astype("string") == "young_under50").sum()),
        "n_old": int((sub["age_group2"].astype("string") == "old_50plus").sum()),
        "median_young": float(sub.loc[sub["age_group2"].astype("string") == "young_under50", value_col].median()),
        "median_old": float(sub.loc[sub["age_group2"].astype("string") == "old_50plus", value_col].median()),
        "delta_median_old_minus_young": np.nan,
        "mw_pvalue": np.nan,
        "mw_fdr_bh": np.nan,
        "model_formula": pd.NA,
        "coef_old_vs_young": np.nan,
        "se_old_vs_young": np.nan,
        "t_old_vs_young": np.nan,
        "pvalue_old_vs_young": np.nan,
        "model_fdr_bh": np.nan,
        "model_r2": np.nan,
        "model_status": "not_run",
        "direction": "NA",
    }
    record["delta_median_old_minus_young"] = record["median_old"] - record["median_young"]

    if SCIPY_AVAILABLE:
        y1 = sub.loc[sub["age_group2"].astype("string") == "young_under50", value_col].dropna()
        y2 = sub.loc[sub["age_group2"].astype("string") == "old_50plus", value_col].dropna()
        if len(y1) > 0 and len(y2) > 0:
            try:
                record["mw_pvalue"] = float(mannwhitneyu(y1, y2, alternative="two-sided").pvalue)
            except Exception:
                pass

    can_model = (
        STATSMODELS_AVAILABLE
        and record["n_young"] >= MIN_DONORS_PER_GROUP_FOR_MODEL
        and record["n_old"] >= MIN_DONORS_PER_GROUP_FOR_MODEL
    )
    if can_model:
        covs = choose_covariates(sub)
        formula = f"{value_col} ~ C(age_group2, Treatment(reference='young_under50'))"
        if covs:
            formula += " + " + " + ".join(covs)
        record["model_formula"] = formula
        try:
            fit = smf.ols(formula=formula, data=sub).fit()
            term = find_term(fit.params.index, "old_50plus")
            if term is not None:
                record["coef_old_vs_young"] = float(fit.params[term])
                record["se_old_vs_young"] = float(fit.bse[term])
                record["t_old_vs_young"] = float(fit.tvalues[term])
                record["pvalue_old_vs_young"] = float(fit.pvalues[term])
                record["model_r2"] = float(fit.rsquared)
                record["model_status"] = "ok"
                record["direction"] = effect_direction_label(record["coef_old_vs_young"])
            else:
                record["model_status"] = "age_term_not_found"
        except Exception as e:
            record["model_status"] = f"model_failed: {type(e).__name__}"
    else:
        record["model_status"] = "insufficient_donors_or_missing_statsmodels"

    out = pd.DataFrame([record])
    out["mw_fdr_bh"] = benjamini_hochberg(out["mw_pvalue"])
    out["model_fdr_bh"] = benjamini_hochberg(out["pvalue_old_vs_young"])
    return out


def run_agegroup4_model(donor_df: pd.DataFrame, value_col: str, analysis_label: str) -> pd.DataFrame:
    sub = donor_df[donor_df[value_col].notna()].copy()
    sub = set_categorical_orders(sub)

    record: dict[str, Any] = {
        "analysis": analysis_label,
        "value_col": value_col,
        "n_donors": int(sub["donor_id"].nunique()),
        "kruskal_pvalue": np.nan,
        "kruskal_fdr_bh": np.nan,
        "model_formula": pd.NA,
        "overall_agegroup4_pvalue": np.nan,
        "overall_agegroup4_fdr_bh": np.nan,
        "oldest_vs_youngest_coef": np.nan,
        "oldest_vs_youngest_se": np.nan,
        "oldest_vs_youngest_t": np.nan,
        "oldest_vs_youngest_pvalue": np.nan,
        "oldest_vs_youngest_fdr_bh": np.nan,
        "model_r2": np.nan,
        "model_status": "not_run",
        "direction_oldest_vs_youngest": "NA",
        "median_19_32": float(sub.loc[sub["age_group4"].astype("string") == "19_32", value_col].median()),
        "median_33_40": float(sub.loc[sub["age_group4"].astype("string") == "33_40", value_col].median()),
        "median_41_49": float(sub.loc[sub["age_group4"].astype("string") == "41_49", value_col].median()),
        "median_50_77": float(sub.loc[sub["age_group4"].astype("string") == "50_77", value_col].median()),
    }

    if SCIPY_AVAILABLE:
        groups = [
            sub.loc[sub["age_group4"].astype("string") == grp, value_col].dropna().to_numpy()
            for grp in AGE4_ORDER
        ]
        groups = [g for g in groups if len(g) > 0]
        if len(groups) >= 2:
            try:
                record["kruskal_pvalue"] = float(kruskal(*groups).pvalue)
            except Exception:
                pass

    if STATSMODELS_AVAILABLE:
        covs = choose_covariates(sub)
        formula = f"{value_col} ~ C(age_group4, Treatment(reference='19_32'))"
        if covs:
            formula += " + " + " + ".join(covs)
        record["model_formula"] = formula
        try:
            fit = smf.ols(formula=formula, data=sub).fit()
            terms = [x for x in fit.params.index if "age_group4" in str(x)]
            if terms:
                record["overall_agegroup4_pvalue"] = float(fit.f_test(", ".join([f"{t}=0" for t in terms])).pvalue)
                oldest_term = next((t for t in terms if "50_77" in str(t)), None)
                if oldest_term is not None:
                    record["oldest_vs_youngest_coef"] = float(fit.params[oldest_term])
                    record["oldest_vs_youngest_se"] = float(fit.bse[oldest_term])
                    record["oldest_vs_youngest_t"] = float(fit.tvalues[oldest_term])
                    record["oldest_vs_youngest_pvalue"] = float(fit.pvalues[oldest_term])
                    record["direction_oldest_vs_youngest"] = effect_direction_label(record["oldest_vs_youngest_coef"])
                record["model_r2"] = float(fit.rsquared)
                record["model_status"] = "ok"
            else:
                record["model_status"] = "age_terms_not_found"
        except Exception as e:
            record["model_status"] = f"model_failed: {type(e).__name__}"
    else:
        record["model_status"] = "missing_statsmodels"

    out = pd.DataFrame([record])
    out["kruskal_fdr_bh"] = benjamini_hochberg(out["kruskal_pvalue"])
    out["overall_agegroup4_fdr_bh"] = benjamini_hochberg(out["overall_agegroup4_pvalue"])
    out["oldest_vs_youngest_fdr_bh"] = benjamini_hochberg(out["oldest_vs_youngest_pvalue"])
    return out


def run_continuous_age_model(donor_df: pd.DataFrame, value_col: str, analysis_label: str) -> pd.DataFrame:
    sub = donor_df[donor_df[value_col].notna() & donor_df["age_years"].notna()].copy()
    sub = set_categorical_orders(sub)
    record: dict[str, Any] = {
        "analysis": analysis_label,
        "value_col": value_col,
        "n_donors": int(sub["donor_id"].nunique()),
        "spearman_r": np.nan,
        "spearman_pvalue": np.nan,
        "spearman_fdr_bh": np.nan,
        "model_formula": pd.NA,
        "age_years_coef": np.nan,
        "age_years_se": np.nan,
        "age_years_t": np.nan,
        "age_years_pvalue": np.nan,
        "model_age_years_fdr_bh": np.nan,
        "model_r2": np.nan,
        "model_status": "not_run",
        "direction": "NA",
        "median_19_32": float(sub.loc[sub["age_group4"].astype("string") == "19_32", value_col].median()),
        "median_33_40": float(sub.loc[sub["age_group4"].astype("string") == "33_40", value_col].median()),
        "median_41_49": float(sub.loc[sub["age_group4"].astype("string") == "41_49", value_col].median()),
        "median_50_77": float(sub.loc[sub["age_group4"].astype("string") == "50_77", value_col].median()),
    }

    if SCIPY_AVAILABLE and len(sub) >= 3:
        try:
            spr = spearmanr(sub["age_years"], sub[value_col], nan_policy="omit")
            record["spearman_r"] = float(spr.statistic)
            record["spearman_pvalue"] = float(spr.pvalue)
        except Exception:
            pass

    can_model = STATSMODELS_AVAILABLE and len(sub) >= 20
    if can_model:
        covs = choose_covariates(sub)
        formula = f"{value_col} ~ age_years"
        if covs:
            formula += " + " + " + ".join(covs)
        record["model_formula"] = formula
        try:
            fit = smf.ols(formula=formula, data=sub).fit()
            if "age_years" in fit.params.index:
                record["age_years_coef"] = float(fit.params["age_years"])
                record["age_years_se"] = float(fit.bse["age_years"])
                record["age_years_t"] = float(fit.tvalues["age_years"])
                record["age_years_pvalue"] = float(fit.pvalues["age_years"])
                record["model_r2"] = float(fit.rsquared)
                record["model_status"] = "ok"
                record["direction"] = effect_direction_label(record["age_years_coef"])
            else:
                record["model_status"] = "age_term_not_found"
        except Exception as e:
            record["model_status"] = f"model_failed: {type(e).__name__}"
    else:
        record["model_status"] = "insufficient_donors_or_missing_statsmodels"

    out = pd.DataFrame([record])
    out["spearman_fdr_bh"] = benjamini_hochberg(out["spearman_pvalue"])
    out["model_age_years_fdr_bh"] = benjamini_hochberg(out["age_years_pvalue"])
    return out


def run_extreme_bin_model(donor_df: pd.DataFrame, value_col: str, analysis_label: str) -> pd.DataFrame:
    sub = donor_df[donor_df[value_col].notna() & donor_df["age_group4"].astype("string").isin(EXTREME_BINS)].copy()
    sub = sub.copy()
    sub["age_extreme"] = pd.Categorical(sub["age_group4"].astype("string"), categories=EXTREME_BINS, ordered=True)

    record: dict[str, Any] = {
        "analysis": analysis_label,
        "value_col": value_col,
        "n_donors": int(sub["donor_id"].nunique()),
        "n_19_32": int((sub["age_extreme"].astype("string") == "19_32").sum()),
        "n_50_77": int((sub["age_extreme"].astype("string") == "50_77").sum()),
        "median_19_32": float(sub.loc[sub["age_extreme"].astype("string") == "19_32", value_col].median()),
        "median_50_77": float(sub.loc[sub["age_extreme"].astype("string") == "50_77", value_col].median()),
        "delta_median_50_77_minus_19_32": np.nan,
        "mw_pvalue": np.nan,
        "mw_fdr_bh": np.nan,
        "model_formula": pd.NA,
        "coef_50_77_vs_19_32": np.nan,
        "se_50_77_vs_19_32": np.nan,
        "t_50_77_vs_19_32": np.nan,
        "pvalue_50_77_vs_19_32": np.nan,
        "fdr_50_77_vs_19_32": np.nan,
        "model_r2": np.nan,
        "model_status": "not_run",
        "direction": "NA",
    }
    record["delta_median_50_77_minus_19_32"] = record["median_50_77"] - record["median_19_32"]

    if SCIPY_AVAILABLE:
        a = sub.loc[sub["age_extreme"].astype("string") == "19_32", value_col].dropna()
        b = sub.loc[sub["age_extreme"].astype("string") == "50_77", value_col].dropna()
        if len(a) > 0 and len(b) > 0:
            try:
                record["mw_pvalue"] = float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
            except Exception:
                pass

    can_model = (
        STATSMODELS_AVAILABLE
        and record["n_19_32"] >= MIN_DONORS_PER_GROUP_FOR_MODEL
        and record["n_50_77"] >= MIN_DONORS_PER_GROUP_FOR_MODEL
    )
    if can_model:
        covs = choose_covariates(sub)
        formula = f"{value_col} ~ C(age_extreme, Treatment(reference='19_32'))"
        if covs:
            formula += " + " + " + ".join(covs)
        record["model_formula"] = formula
        try:
            fit = smf.ols(formula=formula, data=sub).fit()
            term = find_term(fit.params.index, "50_77")
            if term is not None:
                record["coef_50_77_vs_19_32"] = float(fit.params[term])
                record["se_50_77_vs_19_32"] = float(fit.bse[term])
                record["t_50_77_vs_19_32"] = float(fit.tvalues[term])
                record["pvalue_50_77_vs_19_32"] = float(fit.pvalues[term])
                record["model_r2"] = float(fit.rsquared)
                record["model_status"] = "ok"
                record["direction"] = effect_direction_label(record["coef_50_77_vs_19_32"])
            else:
                record["model_status"] = "age_term_not_found"
        except Exception as e:
            record["model_status"] = f"model_failed: {type(e).__name__}"
    else:
        record["model_status"] = "insufficient_donors_or_missing_statsmodels"

    out = pd.DataFrame([record])
    out["mw_fdr_bh"] = benjamini_hochberg(out["mw_pvalue"])
    out["fdr_50_77_vs_19_32"] = benjamini_hochberg(out["pvalue_50_77_vs_19_32"])
    return out


def run_age_sex_interaction_model(donor_df: pd.DataFrame, value_col: str, analysis_label: str) -> pd.DataFrame:
    sub = donor_df[donor_df[value_col].notna() & donor_df["age_years"].notna()].copy()
    record: dict[str, Any] = {
        "analysis": analysis_label,
        "value_col": value_col,
        "n_donors": int(sub["donor_id"].nunique()),
        "model_formula": pd.NA,
        "interaction_term": pd.NA,
        "interaction_coef": np.nan,
        "interaction_se": np.nan,
        "interaction_t": np.nan,
        "interaction_pvalue": np.nan,
        "interaction_fdr_bh": np.nan,
        "model_r2": np.nan,
        "model_status": "not_run",
        "interpretation": pd.NA,
    }
    can_model = STATSMODELS_AVAILABLE and sub["sex"].astype("string").nunique(dropna=True) > 1 and len(sub) >= 30
    if can_model:
        covs = []
        if sub["self_reported_ethnicity"].astype("string").nunique(dropna=True) > 1:
            covs.append("C(self_reported_ethnicity)")
        formula = f"{value_col} ~ age_years * C(sex)"
        if covs:
            formula += " + " + " + ".join(covs)
        record["model_formula"] = formula
        try:
            fit = smf.ols(formula=formula, data=sub).fit()
            term = next((x for x in fit.params.index if "age_years:C(sex)" in str(x)), None)
            if term is not None:
                record["interaction_term"] = term
                record["interaction_coef"] = float(fit.params[term])
                record["interaction_se"] = float(fit.bse[term])
                record["interaction_t"] = float(fit.tvalues[term])
                record["interaction_pvalue"] = float(fit.pvalues[term])
                record["model_r2"] = float(fit.rsquared)
                record["model_status"] = "ok"
                record["interpretation"] = (
                    "male_steeper_than_reference" if record["interaction_coef"] > 0 else "male_shallower_than_reference"
                )
            else:
                record["model_status"] = "interaction_term_not_found"
        except Exception as e:
            record["model_status"] = f"model_failed: {type(e).__name__}"
    else:
        record["model_status"] = "insufficient_donors_or_missing_statsmodels"

    out = pd.DataFrame([record])
    out["interaction_fdr_bh"] = benjamini_hochberg(out["interaction_pvalue"])
    return out


def run_sex_stratified_continuous_models(donor_df: pd.DataFrame, value_col: str, analysis_label: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for sex_value in ["female", "male"]:
        sub = donor_df[
            donor_df[value_col].notna()
            & donor_df["age_years"].notna()
            & donor_df["sex"].astype("string").eq(sex_value)
        ].copy()
        rec: dict[str, Any] = {
            "analysis": analysis_label,
            "sex": sex_value,
            "value_col": value_col,
            "n_donors": int(sub["donor_id"].nunique()),
            "age_range": f"{sub['age_years'].min()}-{sub['age_years'].max()}" if len(sub) else pd.NA,
            "model_formula": pd.NA,
            "age_years_coef": np.nan,
            "age_years_se": np.nan,
            "age_years_t": np.nan,
            "age_years_pvalue": np.nan,
            "model_age_years_fdr_bh": np.nan,
            "model_r2": np.nan,
            "model_status": "not_run",
            "direction": "NA",
        }
        can_model = STATSMODELS_AVAILABLE and len(sub) >= 20
        if can_model:
            covs = []
            if sub["self_reported_ethnicity"].astype("string").nunique(dropna=True) > 1:
                covs.append("C(self_reported_ethnicity)")
            formula = f"{value_col} ~ age_years"
            if covs:
                formula += " + " + " + ".join(covs)
            rec["model_formula"] = formula
            try:
                fit = smf.ols(formula=formula, data=sub).fit()
                if "age_years" in fit.params.index:
                    rec["age_years_coef"] = float(fit.params["age_years"])
                    rec["age_years_se"] = float(fit.bse["age_years"])
                    rec["age_years_t"] = float(fit.tvalues["age_years"])
                    rec["age_years_pvalue"] = float(fit.pvalues["age_years"])
                    rec["model_r2"] = float(fit.rsquared)
                    rec["model_status"] = "ok"
                    rec["direction"] = effect_direction_label(rec["age_years_coef"])
                else:
                    rec["model_status"] = "age_term_not_found"
            except Exception as e:
                rec["model_status"] = f"model_failed: {type(e).__name__}"
        else:
            rec["model_status"] = "insufficient_donors_or_missing_statsmodels"
        rows.append(rec)

    out = pd.DataFrame(rows)
    out["model_age_years_fdr_bh"] = benjamini_hochberg(out["age_years_pvalue"])
    return out


def run_ethnicity_stratified_continuous_models(donor_df: pd.DataFrame, value_col: str, analysis_label: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for eth, sub in donor_df[donor_df[value_col].notna() & donor_df["age_years"].notna()].groupby("self_reported_ethnicity", observed=False):
        sub = sub.copy()
        n_donors = int(sub["donor_id"].nunique())
        age_min = float(sub["age_years"].min()) if len(sub) else np.nan
        age_max = float(sub["age_years"].max()) if len(sub) else np.nan
        age_range_years = age_max - age_min if pd.notna(age_min) and pd.notna(age_max) else np.nan

        rec: dict[str, Any] = {
            "analysis": analysis_label,
            "self_reported_ethnicity": eth,
            "value_col": value_col,
            "n_donors": n_donors,
            "age_min": age_min,
            "age_max": age_max,
            "age_range_years": age_range_years,
            "model_formula": pd.NA,
            "age_years_coef": np.nan,
            "age_years_se": np.nan,
            "age_years_t": np.nan,
            "age_years_pvalue": np.nan,
            "model_age_years_fdr_bh": np.nan,
            "model_r2": np.nan,
            "model_status": "not_run",
            "direction": "NA",
            "interpretation_note": pd.NA,
        }

        can_model = (
            STATSMODELS_AVAILABLE
            and n_donors >= MIN_DONORS_PER_ETHNICITY_STRATIFIED_MODEL
            and pd.notna(age_range_years)
            and age_range_years >= MIN_AGE_RANGE_YEARS_FOR_ETHNICITY_STRATIFIED_MODEL
        )
        if can_model:
            formula = f"{value_col} ~ age_years + C(sex)" if sub["sex"].astype("string").nunique(dropna=True) > 1 else f"{value_col} ~ age_years"
            rec["model_formula"] = formula
            try:
                fit = smf.ols(formula=formula, data=sub).fit()
                if "age_years" in fit.params.index:
                    rec["age_years_coef"] = float(fit.params["age_years"])
                    rec["age_years_se"] = float(fit.bse["age_years"])
                    rec["age_years_t"] = float(fit.tvalues["age_years"])
                    rec["age_years_pvalue"] = float(fit.pvalues["age_years"])
                    rec["model_r2"] = float(fit.rsquared)
                    rec["model_status"] = "ok"
                    rec["direction"] = effect_direction_label(rec["age_years_coef"])
                else:
                    rec["model_status"] = "age_term_not_found"
            except Exception as e:
                rec["model_status"] = f"model_failed: {type(e).__name__}"
        else:
            rec["model_status"] = "insufficient_donors_or_age_range"

        if n_donors < MIN_DONORS_PER_ETHNICITY_STRATIFIED_MODEL:
            rec["interpretation_note"] = "small_donor_count"
        elif pd.notna(age_range_years) and age_range_years < MIN_AGE_RANGE_YEARS_FOR_ETHNICITY_STRATIFIED_MODEL:
            rec["interpretation_note"] = "restricted_age_span"
        else:
            rec["interpretation_note"] = "interpretable_with_caution"
        rows.append(rec)

    out = pd.DataFrame(rows).sort_values(["n_donors", "self_reported_ethnicity"], ascending=[False, True]).reset_index(drop=True)
    out["model_age_years_fdr_bh"] = benjamini_hochberg(out["age_years_pvalue"])
    return out


def build_evidence_summary(
    age2_df: pd.DataFrame,
    age4_df: pd.DataFrame,
    cont_df: pd.DataFrame,
    extreme_df: pd.DataFrame,
    interaction_df: pd.DataFrame,
) -> pd.DataFrame:
    row = {
        "analysis": age2_df.loc[0, "analysis"],
        "binary_direction": age2_df.loc[0, "direction"],
        "binary_fdr": age2_df.loc[0, "model_fdr_bh"],
        "continuous_direction": cont_df.loc[0, "direction"],
        "continuous_fdr": cont_df.loc[0, "model_age_years_fdr_bh"],
        "oldest_vs_youngest_direction": extreme_df.loc[0, "direction"],
        "oldest_vs_youngest_fdr": extreme_df.loc[0, "fdr_50_77_vs_19_32"],
        "agegroup4_oldest_vs_youngest_direction": age4_df.loc[0, "direction_oldest_vs_youngest"],
        "agegroup4_oldest_vs_youngest_fdr": age4_df.loc[0, "oldest_vs_youngest_fdr_bh"],
        "age_sex_interaction_fdr": interaction_df.loc[0, "interaction_fdr_bh"],
    }
    directions = [
        row["binary_direction"],
        row["continuous_direction"],
        row["oldest_vs_youngest_direction"],
        row["agegroup4_oldest_vs_youngest_direction"],
    ]
    valid = [d for d in directions if d in {"lower", "higher"}]
    if valid and len(set(valid)) == 1:
        concordance = "concordant"
    elif valid:
        concordance = "mixed"
    else:
        concordance = "NA"
    row["direction_concordance_across_age_lenses"] = concordance
    row["summary_interpretation"] = (
        "stable" if pd.isna(row["binary_fdr"]) or (row["binary_fdr"] > 0.05 and row["continuous_fdr"] > 0.05 and row["oldest_vs_youngest_fdr"] > 0.05) else "age_associated"
    )
    row["possible_sex_modified_pattern"] = bool(pd.notna(row["age_sex_interaction_fdr"]) and row["age_sex_interaction_fdr"] < 0.10)
    return pd.DataFrame([row])


# ===================== PLOTTING =====================
def plot_bcell_donor_counts(donor_df: pd.DataFrame, out_png: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    age2_counts = donor_df["age_group2"].value_counts().reindex(AGE2_ORDER).fillna(0)
    age4_counts = donor_df["age_group4"].value_counts().reindex(AGE4_ORDER).fillna(0)

    x2 = np.arange(len(AGE2_ORDER))
    axes[0].bar(x2, age2_counts.values)
    axes[0].set_xticks(x2)
    axes[0].set_xticklabels(AGE2_ORDER, rotation=20)
    axes[0].set_ylabel("Number of donors")
    axes[0].set_title("Donors by age_group2")

    x4 = np.arange(len(AGE4_ORDER))
    axes[1].bar(x4, age4_counts.values)
    axes[1].set_xticks(x4)
    axes[1].set_xticklabels(AGE4_ORDER, rotation=20)
    axes[1].set_ylabel("Number of donors")
    axes[1].set_title("Donors by age_group4")

    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_bcell_boxplot_agegroup2(donor_df: pd.DataFrame, value_col: str, ylabel: str, title: str, out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    vals = [
        donor_df.loc[donor_df["age_group2"].astype("string") == grp, value_col].dropna().to_numpy()
        for grp in AGE2_ORDER
    ]
    ax.boxplot(vals, tick_labels=AGE2_ORDER)
    for j, grp in enumerate(AGE2_ORDER, start=1):
        y = donor_df.loc[donor_df["age_group2"].astype("string") == grp, value_col].dropna().to_numpy()
        if len(y) > 0:
            x = np.random.default_rng(42 + j).normal(loc=j, scale=0.05, size=len(y))
            ax.scatter(x, y, s=8, alpha=0.45)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_bcell_boxplot_agegroup4(donor_df: pd.DataFrame, value_col: str, ylabel: str, title: str, out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    vals = [
        donor_df.loc[donor_df["age_group4"].astype("string") == grp, value_col].dropna().to_numpy()
        for grp in AGE4_ORDER
    ]
    ax.boxplot(vals, tick_labels=AGE4_ORDER)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_bcell_scatter_ageyears(donor_df: pd.DataFrame, value_col: str, ylabel: str, title: str, out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    x = pd.to_numeric(donor_df["age_years"], errors="coerce")
    y = pd.to_numeric(donor_df[value_col], errors="coerce")
    good = x.notna() & y.notna()
    ax.scatter(x[good], y[good], s=12, alpha=0.6)
    if good.sum() >= 2:
        coeffs = np.polyfit(x[good], y[good], deg=1)
        xs = np.linspace(x[good].min(), x[good].max(), 100)
        ys = coeffs[0] * xs + coeffs[1]
        ax.plot(xs, ys)
    ax.set_xlabel("Age (years)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_bcell_sex_stratified_continuous(donor_df: pd.DataFrame, value_col: str, ylabel: str, title: str, out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for sex_value, marker in [("female", "o"), ("male", "s")]:
        sub = donor_df[
            donor_df["sex"].astype("string").eq(sex_value)
            & donor_df["age_years"].notna()
            & donor_df[value_col].notna()
        ].copy()
        x = pd.to_numeric(sub["age_years"], errors="coerce")
        y = pd.to_numeric(sub[value_col], errors="coerce")
        good = x.notna() & y.notna()
        ax.scatter(x[good], y[good], s=12, alpha=0.45, marker=marker, label=sex_value)
        if good.sum() >= 2:
            coeffs = np.polyfit(x[good], y[good], deg=1)
            xs = np.linspace(x[good].min(), x[good].max(), 100)
            ys = coeffs[0] * xs + coeffs[1]
            ax.plot(xs, ys)
    ax.set_xlabel("Age (years)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_bcell_model_forest(forest_df: pd.DataFrame, out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    y = np.arange(len(forest_df))[::-1]
    coef = forest_df["coef"].to_numpy(dtype=float)
    se = forest_df["se"].to_numpy(dtype=float)
    lower = coef - 1.96 * se
    upper = coef + 1.96 * se
    ax.hlines(y, lower, upper)
    ax.scatter(coef, y, s=25)
    ax.axvline(0, linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(forest_df["model_label"].tolist())
    ax.set_xlabel("Effect size (model coefficient)")
    ax.set_title("B-cell abundance: effect sizes across age models")
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ===================== MAIN =====================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Aim 1 workflow for donor-level B-cell abundance across age groups using the full AIDA object plus locked refined metadata."
    )
    p.add_argument("--input-h5ad", type=Path, default=DEFAULT_INPUT_H5AD)
    p.add_argument("--phase0-5-dir", type=Path, default=DEFAULT_PHASE0_5_DIR)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument(
        "--include-lymphoid-sensitivity",
        action="store_true",
        help="Also run an optional lymphoid-denominator sensitivity analysis (B / (B+T+NK+Plasma)).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = args.out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    full_obs = load_full_obs(args.input_h5ad)
    cells, analysis_donors = build_analysis_cell_table(full_obs=full_obs, phase0_5_dir=args.phase0_5_dir)
    donor_df = build_donor_abundance_table(cells=cells, analysis_donors=analysis_donors)

    cohort_qc = build_cohort_qc_summary(donor_df)
    descript_age2, descript_age4 = build_group_descriptives(donor_df)

    # Primary all-cells analysis
    age2_primary = run_agegroup2_model(donor_df, "log10_b_prop_all", "primary_all_cells")
    age4_primary = run_agegroup4_model(donor_df, "log10_b_prop_all", "primary_all_cells")
    cont_primary = run_continuous_age_model(donor_df, "log10_b_prop_all", "primary_all_cells")
    extreme_primary = run_extreme_bin_model(donor_df, "log10_b_prop_all", "primary_all_cells")
    interaction_primary = run_age_sex_interaction_model(donor_df, "log10_b_prop_all", "primary_all_cells")
    sex_strat_primary = run_sex_stratified_continuous_models(donor_df, "log10_b_prop_all", "primary_all_cells")
    eth_strat_primary = run_ethnicity_stratified_continuous_models(donor_df, "log10_b_prop_all", "primary_all_cells")
    evidence_primary = build_evidence_summary(age2_primary, age4_primary, cont_primary, extreme_primary, interaction_primary)

    # No-platelet sensitivity
    age2_no_platelet = run_agegroup2_model(donor_df, "log10_b_prop_no_platelet", "no_platelet")
    age4_no_platelet = run_agegroup4_model(donor_df, "log10_b_prop_no_platelet", "no_platelet")
    cont_no_platelet = run_continuous_age_model(donor_df, "log10_b_prop_no_platelet", "no_platelet")
    extreme_no_platelet = run_extreme_bin_model(donor_df, "log10_b_prop_no_platelet", "no_platelet")
    interaction_no_platelet = run_age_sex_interaction_model(donor_df, "log10_b_prop_no_platelet", "no_platelet")
    sex_strat_no_platelet = run_sex_stratified_continuous_models(donor_df, "log10_b_prop_no_platelet", "no_platelet")
    eth_strat_no_platelet = run_ethnicity_stratified_continuous_models(donor_df, "log10_b_prop_no_platelet", "no_platelet")
    evidence_no_platelet = build_evidence_summary(age2_no_platelet, age4_no_platelet, cont_no_platelet, extreme_no_platelet, interaction_no_platelet)

    # Optional lymphoid sensitivity
    lymphoid_outputs: dict[str, Path | None] = {
        "age2": None,
        "age4": None,
        "continuous": None,
        "extreme": None,
        "interaction": None,
        "evidence": None,
    }
    if args.include_lymphoid_sensitivity:
        age2_lymphoid = run_agegroup2_model(donor_df, "log10_b_prop_lymphoid", "lymphoid_denominator")
        age4_lymphoid = run_agegroup4_model(donor_df, "log10_b_prop_lymphoid", "lymphoid_denominator")
        cont_lymphoid = run_continuous_age_model(donor_df, "log10_b_prop_lymphoid", "lymphoid_denominator")
        extreme_lymphoid = run_extreme_bin_model(donor_df, "log10_b_prop_lymphoid", "lymphoid_denominator")
        interaction_lymphoid = run_age_sex_interaction_model(donor_df, "log10_b_prop_lymphoid", "lymphoid_denominator")
        evidence_lymphoid = build_evidence_summary(age2_lymphoid, age4_lymphoid, cont_lymphoid, extreme_lymphoid, interaction_lymphoid)
        lymphoid_outputs["age2"] = save_table(age2_lymphoid, args.out_dir / "bcell_age_abundance_stats_agegroup2_lymphoid_denominator")
        lymphoid_outputs["age4"] = save_table(age4_lymphoid, args.out_dir / "bcell_age_abundance_stats_agegroup4_lymphoid_denominator")
        lymphoid_outputs["continuous"] = save_table(cont_lymphoid, args.out_dir / "bcell_age_abundance_stats_continuous_lymphoid_denominator")
        lymphoid_outputs["extreme"] = save_table(extreme_lymphoid, args.out_dir / "bcell_age_abundance_stats_extreme_19_32_vs_50_77_lymphoid_denominator")
        lymphoid_outputs["interaction"] = save_table(interaction_lymphoid, args.out_dir / "bcell_age_abundance_stats_age_sex_interaction_lymphoid_denominator")
        lymphoid_outputs["evidence"] = save_table(evidence_lymphoid, args.out_dir / "bcell_age_abundance_evidence_summary_lymphoid_denominator")

    # Save tables
    saved_paths: dict[str, str | None] = {}
    saved_paths["donor_bcell_abundance"] = str(save_table(donor_df, args.out_dir / "bcell_age_abundance_donor_table"))
    saved_paths["cohort_qc_summary"] = str(save_table(cohort_qc, args.out_dir / "bcell_age_abundance_cohort_qc_summary"))
    saved_paths["descriptives_agegroup2"] = str(save_table(descript_age2, args.out_dir / "bcell_age_abundance_descriptives_agegroup2"))
    saved_paths["descriptives_agegroup4"] = str(save_table(descript_age4, args.out_dir / "bcell_age_abundance_descriptives_agegroup4"))

    saved_paths["age2_primary"] = str(save_table(age2_primary, args.out_dir / "bcell_age_abundance_stats_agegroup2_primary_all_cells"))
    saved_paths["age4_primary"] = str(save_table(age4_primary, args.out_dir / "bcell_age_abundance_stats_agegroup4_primary_all_cells"))
    saved_paths["continuous_primary"] = str(save_table(cont_primary, args.out_dir / "bcell_age_abundance_stats_continuous_primary_all_cells"))
    saved_paths["extreme_primary"] = str(save_table(extreme_primary, args.out_dir / "bcell_age_abundance_stats_extreme_19_32_vs_50_77_primary_all_cells"))
    saved_paths["interaction_primary"] = str(save_table(interaction_primary, args.out_dir / "bcell_age_abundance_stats_age_sex_interaction_primary_all_cells"))
    saved_paths["sex_stratified_primary"] = str(save_table(sex_strat_primary, args.out_dir / "bcell_age_abundance_stats_stratified_by_sex_primary_all_cells"))
    saved_paths["ethnicity_stratified_primary"] = str(save_table(eth_strat_primary, args.out_dir / "bcell_age_abundance_stats_stratified_by_ethnicity_primary_all_cells"))
    saved_paths["evidence_primary"] = str(save_table(evidence_primary, args.out_dir / "bcell_age_abundance_evidence_summary_primary_all_cells"))

    saved_paths["age2_no_platelet"] = str(save_table(age2_no_platelet, args.out_dir / "bcell_age_abundance_stats_agegroup2_no_platelet"))
    saved_paths["age4_no_platelet"] = str(save_table(age4_no_platelet, args.out_dir / "bcell_age_abundance_stats_agegroup4_no_platelet"))
    saved_paths["continuous_no_platelet"] = str(save_table(cont_no_platelet, args.out_dir / "bcell_age_abundance_stats_continuous_no_platelet"))
    saved_paths["extreme_no_platelet"] = str(save_table(extreme_no_platelet, args.out_dir / "bcell_age_abundance_stats_extreme_19_32_vs_50_77_no_platelet"))
    saved_paths["interaction_no_platelet"] = str(save_table(interaction_no_platelet, args.out_dir / "bcell_age_abundance_stats_age_sex_interaction_no_platelet"))
    saved_paths["sex_stratified_no_platelet"] = str(save_table(sex_strat_no_platelet, args.out_dir / "bcell_age_abundance_stats_stratified_by_sex_no_platelet"))
    saved_paths["ethnicity_stratified_no_platelet"] = str(save_table(eth_strat_no_platelet, args.out_dir / "bcell_age_abundance_stats_stratified_by_ethnicity_no_platelet"))
    saved_paths["evidence_no_platelet"] = str(save_table(evidence_no_platelet, args.out_dir / "bcell_age_abundance_evidence_summary_no_platelet"))

    saved_paths["age2_lymphoid"] = str(lymphoid_outputs["age2"]) if lymphoid_outputs["age2"] else None
    saved_paths["age4_lymphoid"] = str(lymphoid_outputs["age4"]) if lymphoid_outputs["age4"] else None
    saved_paths["continuous_lymphoid"] = str(lymphoid_outputs["continuous"]) if lymphoid_outputs["continuous"] else None
    saved_paths["extreme_lymphoid"] = str(lymphoid_outputs["extreme"]) if lymphoid_outputs["extreme"] else None
    saved_paths["interaction_lymphoid"] = str(lymphoid_outputs["interaction"]) if lymphoid_outputs["interaction"] else None
    saved_paths["evidence_lymphoid"] = str(lymphoid_outputs["evidence"]) if lymphoid_outputs["evidence"] else None

    # Figures
    plot_bcell_donor_counts(donor_df, fig_dir / "bcell_age_abundance_donor_counts.png")
    plot_bcell_boxplot_agegroup2(
        donor_df,
        value_col="b_prop_all",
        ylabel="B-cell proportion among all PBMCs",
        title="B-cell abundance by age_group2 (primary denominator)",
        out_png=fig_dir / "bcell_age_abundance_boxplots_age2_primary.png",
    )
    plot_bcell_boxplot_agegroup4(
        donor_df,
        value_col="b_prop_all",
        ylabel="B-cell proportion among all PBMCs",
        title="B-cell abundance by age_group4 (primary denominator)",
        out_png=fig_dir / "bcell_age_abundance_boxplots_age4_primary.png",
    )
    plot_bcell_scatter_ageyears(
        donor_df,
        value_col="b_prop_all",
        ylabel="B-cell proportion among all PBMCs",
        title="B-cell abundance across continuous age (primary denominator)",
        out_png=fig_dir / "bcell_age_abundance_scatter_ageyears_primary.png",
    )
    plot_bcell_boxplot_agegroup2(
        donor_df,
        value_col="b_prop_no_platelet",
        ylabel="B-cell proportion among non-platelet PBMCs",
        title="B-cell abundance by age_group2 (no-platelet sensitivity)",
        out_png=fig_dir / "bcell_age_abundance_boxplots_age2_no_platelet.png",
    )
    plot_bcell_scatter_ageyears(
        donor_df,
        value_col="b_prop_no_platelet",
        ylabel="B-cell proportion among non-platelet PBMCs",
        title="B-cell abundance across continuous age (no-platelet sensitivity)",
        out_png=fig_dir / "bcell_age_abundance_scatter_ageyears_no_platelet.png",
    )
    plot_bcell_sex_stratified_continuous(
        donor_df,
        value_col="b_prop_all",
        ylabel="B-cell proportion among all PBMCs",
        title="B-cell abundance across age, stratified by sex",
        out_png=fig_dir / "bcell_age_abundance_sex_stratified_continuous_primary.png",
    )

    forest_df = pd.DataFrame(
        [
            {
                "model_label": "Binary old vs young (primary)",
                "coef": age2_primary.loc[0, "coef_old_vs_young"],
                "se": age2_primary.loc[0, "se_old_vs_young"],
            },
            {
                "model_label": "Continuous age (primary)",
                "coef": cont_primary.loc[0, "age_years_coef"],
                "se": cont_primary.loc[0, "age_years_se"],
            },
            {
                "model_label": "50-77 vs 19-32 (primary)",
                "coef": extreme_primary.loc[0, "coef_50_77_vs_19_32"],
                "se": extreme_primary.loc[0, "se_50_77_vs_19_32"],
            },
            {
                "model_label": "Binary old vs young (no platelet)",
                "coef": age2_no_platelet.loc[0, "coef_old_vs_young"],
                "se": age2_no_platelet.loc[0, "se_old_vs_young"],
            },
            {
                "model_label": "Continuous age (no platelet)",
                "coef": cont_no_platelet.loc[0, "age_years_coef"],
                "se": cont_no_platelet.loc[0, "age_years_se"],
            },
        ]
    )
    plot_bcell_model_forest(forest_df, fig_dir / "bcell_age_abundance_forest_models.png")
    saved_paths["figures_dir"] = str(fig_dir)

    summary = {
        "input_h5ad": str(args.input_h5ad),
        "input_phase0_5_dir": str(args.phase0_5_dir),
        "output_dir": str(args.out_dir),
        "analysis_focus": "Aim1_total_B_cell_abundance_across_age_groups",
        "analysis_lock": {
            "use_full_object": True,
            "refined_metadata_source": "phase0_5_cell_metadata_refined + phase0_5_donor_master_refined",
            "primary_bcell_definition": f"major_cell_type_refined == '{PRIMARY_BCELL_MAJOR}'",
            "locked_fine_bcell_labels": sorted(B_FINE_LABELS),
            "primary_denominator": PRIMARY_DENOMINATOR,
            "sensitivity_denominator": SENSITIVITY_DENOMINATOR,
            "optional_lymphoid_denominator": sorted(LYMPHOID_MAJOR_LABELS) if args.include_lymphoid_sensitivity else None,
            "phase1_include_default": True,
            "exclude_likely_controls": True,
            "smoothing_count": SMOOTHING_COUNT,
        },
        "software": {
            "scipy_available": SCIPY_AVAILABLE,
            "statsmodels_available": STATSMODELS_AVAILABLE,
        },
        "cohort_summary": {
            "n_donors": int(donor_df["donor_id"].nunique()),
            "age_group2_counts": donor_df["age_group2"].value_counts(dropna=False).to_dict(),
            "age_group4_counts": donor_df["age_group4"].value_counts(dropna=False).to_dict(),
            "sex_counts": donor_df["sex"].value_counts(dropna=False).to_dict(),
            "ethnicity_counts": donor_df["self_reported_ethnicity"].value_counts(dropna=False).to_dict(),
            "median_total_cells_all": float(donor_df["total_cells_all"].median()),
            "median_total_b_cells": float(donor_df["total_b_cells"].median()),
            "median_b_prop_all": float(donor_df["b_prop_all"].median()),
            "n_donors_b_zero_cells": int(donor_df["b_zero_cells"].sum()),
            "n_donors_b_lt10_cells": int(donor_df["b_lt10_cells"].sum()),
            "n_donors_b_lt20_cells": int(donor_df["b_lt20_cells"].sum()),
            "total_b_cells_included_cohort": int(donor_df["total_b_cells"].sum()),
            "total_b_cells_fine_locked_included_cohort": int(donor_df["total_b_cells_fine_locked"].sum()),
        },
        "top_level_result_primary": evidence_primary.to_dict(orient="records")[0],
        "saved_paths": saved_paths,
    }

    summary_path = args.out_dir / "bcell_age_abundance_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    saved_paths["summary_json"] = str(summary_path)

    logging.info("Aim 1 B-cell abundance analysis complete.")
    logging.info("Included donors: %d", donor_df["donor_id"].nunique())
    logging.info("Median B-cell proportion (all PBMCs): %.4f", donor_df["b_prop_all"].median())
    logging.info("Primary binary old-vs-young coefficient: %.6f (FDR=%.6g)", age2_primary.loc[0, "coef_old_vs_young"], age2_primary.loc[0, "model_fdr_bh"])
    logging.info("Primary continuous-age slope: %.6f (FDR=%.6g)", cont_primary.loc[0, "age_years_coef"], cont_primary.loc[0, "model_age_years_fdr_bh"])
    logging.info("Summary JSON: %s", summary_path)


if __name__ == "__main__":
    main()