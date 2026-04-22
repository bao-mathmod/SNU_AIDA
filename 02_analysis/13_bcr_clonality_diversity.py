#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any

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

# =========================
# DEFAULT PATHS / CONFIG
# =========================
DEFAULT_AUDIT_DIR = Path("/mnt/18T/chibao/atlas/data/07_phase2_bcell_aim3_bcr_clonality_diversity/audit")
DEFAULT_OUT_DIR = Path("/mnt/18T/chibao/atlas/data/07_phase2_bcell_aim3_bcr_clonality_diversity")

AGE2_ORDER = ["young_under50", "old_50plus"]
AGE4_ORDER = ["19_32", "33_40", "41_49", "50_77"]
EXTREME_AGE4_ORDER = ["19_32", "50_77"]
PRIMARY_METRICS = ["normalized_shannon", "max_clone_fraction", "expanded_fraction_ge2"]
ALL_METRICS = [
    "n_analysis_cells",
    "n_analysis_clones",
    "clones_per_cell",
    "normalized_shannon",
    "shannon",
    "simpson",
    "inverse_simpson",
    "pielou_evenness",
    "max_clone_fraction",
    "top5_clone_fraction",
    "expanded_fraction_ge2",
    "expanded_fraction_ge5",
    "singleton_fraction",
    "d50",
]

MIN_DONORS_PER_AGE_GROUP_FOR_MODEL = 8
MIN_DONORS_FOR_CONTINUOUS_MODEL = 20
SMOOTHING_COUNT = 0.5

CLONE_SIZE_BINS = {
    "singleton": (1, 1),
    "small_2_3": (2, 3),
    "medium_4_9": (4, 9),
    "large_ge10": (10, math.inf),
}

# =========================
# BASIC HELPERS
# =========================
def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aim 3 Script 13: BCR clonality/diversity analysis")
    parser.add_argument("--audit-dir", type=Path, default=DEFAULT_AUDIT_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--make-figures", action="store_true")
    parser.add_argument("--allow-nondefault-donors", action="store_true", help="Use all primary-eligible non-control donors if donor_master lacks aim3_v1_include_default.")
    return parser.parse_args()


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


def load_any_table(path_no_suffix: Path) -> pd.DataFrame:
    candidates = [
        path_no_suffix.with_suffix(".parquet"),
        path_no_suffix.with_suffix(".csv.gz"),
        path_no_suffix.with_suffix(".csv"),
    ]
    for path in candidates:
        if not path.exists():
            continue
        if str(path).endswith(".parquet"):
            return pd.read_parquet(path)
        if str(path).endswith(".csv.gz"):
            return pd.read_csv(path, compression="gzip")
        return pd.read_csv(path)
    raise FileNotFoundError(f"Could not find table for base path: {path_no_suffix}")


def write_json(obj: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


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
    out = pd.Series(np.where(out.str.contains(r"young|under50|<50|lt50", na=False), "young_under50", out), index=out.index, dtype="string")
    out = pd.Series(np.where(out.str.contains(r"old|50plus|50\+|>=50|ge50", na=False), "old_50plus", out), index=out.index, dtype="string")
    return out.where(out.isin(AGE2_ORDER), pd.NA)


def canonicalize_age_group4(s: pd.Series) -> pd.Series:
    raw = normalize_dash_string_series(s)
    mapping = {
        "19_32": "19_32", "19-32": "19_32",
        "33_40": "33_40", "33-40": "33_40",
        "41_49": "41_49", "41-49": "41_49",
        "50_77": "50_77", "50-77": "50_77",
    }
    out = raw.replace(mapping)
    return out.where(out.isin(AGE4_ORDER), pd.NA).astype("string")


def set_orders(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "age_group2" in out.columns:
        out["age_group2"] = pd.Categorical(out["age_group2"], categories=AGE2_ORDER, ordered=True)
    if "age_group4" in out.columns:
        out["age_group4"] = pd.Categorical(out["age_group4"], categories=AGE4_ORDER, ordered=True)
    if "age_extreme" in out.columns:
        out["age_extreme"] = pd.Categorical(out["age_extreme"], categories=EXTREME_AGE4_ORDER, ordered=True)
    return out


def benjamini_hochberg(pvals: pd.Series) -> pd.Series:
    p = pd.to_numeric(pvals, errors="coerce")
    out = pd.Series(np.nan, index=p.index, dtype=float)
    mask = p.notna()
    if not mask.any():
        return out
    if STATSMODELS_AVAILABLE:
        out.loc[mask] = multipletests(p.loc[mask], method="fdr_bh")[1]
        return out

    vals = p.loc[mask].to_numpy(dtype=float)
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
    restored = np.empty(n, dtype=float)
    restored[order] = adj
    out.loc[mask] = restored
    return out


def first_non_null(x: pd.Series) -> Any:
    x = x.dropna()
    return x.iloc[0] if not x.empty else pd.NA


def safe_float(x: Any) -> float:
    try:
        return float(x)
    except Exception:
        return np.nan


def value_counts_dict_ordered(series: pd.Series, categories: list[str]) -> dict[str, int]:
    s = series.astype("string")
    out: dict[str, int] = {}
    for cat in categories:
        out[cat] = int((s == cat).sum())
    return out


def effect_direction_label(x: float | None) -> str:
    if x is None or pd.isna(x):
        return "NA"
    if x > 0:
        return "higher"
    if x < 0:
        return "lower"
    return "no_change"


def choose_covariates(df: pd.DataFrame, include_country: bool = False, exclude: set[str] | None = None) -> list[str]:
    exclude = exclude or set()
    covs: list[str] = []
    if "sex" not in exclude and "sex" in df.columns and df["sex"].astype("string").nunique(dropna=True) > 1:
        covs.append("C(sex)")
    if "self_reported_ethnicity" not in exclude and "self_reported_ethnicity" in df.columns and df["self_reported_ethnicity"].astype("string").nunique(dropna=True) > 1:
        covs.append("C(self_reported_ethnicity)")
    if include_country and "Country" not in exclude and "Country" in df.columns and df["Country"].astype("string").nunique(dropna=True) > 1:
        covs.append("C(Country)")
    return covs


def compare_models_pvalue(full_formula: str, reduced_formula: str, data: pd.DataFrame) -> float:
    if not STATSMODELS_AVAILABLE:
        return np.nan
    try:
        fit_full = smf.ols(formula=full_formula, data=data).fit()
        fit_red = smf.ols(formula=reduced_formula, data=data).fit()
        _f, pval, _df = fit_full.compare_f_test(fit_red)
        return float(pval)
    except Exception:
        return np.nan


# =========================
# DATA LOADING
# =========================
def load_upstream(audit_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    cell_qc = load_any_table(audit_dir / "bcr_v1_cell_qc_table")
    donor_qc = load_any_table(audit_dir / "bcr_v1_donor_qc_table")
    donor_master = load_any_table(audit_dir / "bcr_v1_donor_master")
    summary_path = audit_dir / "bcr_v1_qc_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Required summary JSON not found: {summary_path}")
    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    for df in [cell_qc, donor_qc, donor_master]:
        for col in [c for c in [
            "cell_id", "donor_id", "author_cell_type", "major_cell_type", "sex",
            "self_reported_ethnicity", "Country", "development_stage", "age_group2",
            "age_group4", "effective_clone_id", "effective_clone_id_mode", "surrogate_clone_id",
            "surrogate_clone_resolution", "heavy_v_call", "heavy_d_call", "heavy_j_call",
            "heavy_c_call", "light_v_call", "light_j_call", "light_c_call", "clonality"
        ] if c in df.columns]:
            df[col] = normalize_string_series(df[col])

    for df in [cell_qc, donor_qc, donor_master]:
        if "age_group2" in df.columns:
            df["age_group2"] = canonicalize_age_group2(df["age_group2"])
        if "age_group4" in df.columns:
            df["age_group4"] = canonicalize_age_group4(df["age_group4"])
        if "age_years" in df.columns:
            df["age_years"] = pd.to_numeric(df["age_years"], errors="coerce")

    cell_qc = set_orders(cell_qc)
    donor_qc = set_orders(donor_qc)
    donor_master = set_orders(donor_master)
    return cell_qc, donor_qc, donor_master, summary


# =========================
# PRIMARY ANALYSIS TABLES
# =========================
def build_primary_cell_table(cell_qc: pd.DataFrame, donor_master: pd.DataFrame, allow_nondefault_donors: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    donor_use = donor_master.copy()
    if "aim3_v1_include_default" in donor_use.columns:
        donor_use = donor_use[donor_use["aim3_v1_include_default"].fillna(False)].copy()
    elif allow_nondefault_donors and "eligible_primary_ge30" in donor_use.columns:
        donor_use = donor_use[donor_use["eligible_primary_ge30"].fillna(False) & ~donor_use["likely_control"].fillna(False)].copy()
    else:
        raise ValueError("donor_master does not contain aim3_v1_include_default and --allow-nondefault-donors was not set")

    keep_cols = [
        "donor_id", "age_years", "age_group2", "age_group4", "sex", "self_reported_ethnicity",
        "Country", "eligible_primary_ge30", "eligible_strict_ge50", "likely_control",
        "aim3_v1_include_default", "effective_clone_id_mode", "n_usable_bcr_primary", "n_usable_bcr_strict"
    ]
    donor_meta = donor_use[[c for c in keep_cols if c in donor_use.columns]].drop_duplicates("donor_id")

    required_cols = ["usable_bcr_primary", "is_b_cell", "effective_clone_id", "has_heavy_vj"]
    missing = [c for c in required_cols if c not in cell_qc.columns]
    if missing:
        raise ValueError(f"cell_qc missing required columns from Script 12: {missing}")

    primary = cell_qc[
        cell_qc["usable_bcr_primary"].fillna(False)
        & cell_qc["donor_id"].isin(donor_meta["donor_id"])
    ].copy()

    primary = primary.drop(columns=[c for c in donor_meta.columns if c in primary.columns and c != "donor_id"], errors="ignore")
    primary = primary.merge(donor_meta, on="donor_id", how="left", validate="many_to_one")
    primary["analysis_clone_id"] = normalize_string_series(primary["effective_clone_id"])
    primary["analysis_clone_id_mode"] = normalize_string_series(primary["effective_clone_id_mode"])
    primary["age_extreme"] = np.where(
        primary["age_group4"].astype("string") == "19_32",
        "19_32",
        np.where(primary["age_group4"].astype("string") == "50_77", "50_77", pd.NA),
    )
    primary["age_extreme"] = pd.Series(primary["age_extreme"], index=primary.index, dtype="string")
    primary = set_orders(primary)
    donor_meta["age_extreme"] = np.where(
        donor_meta["age_group4"].astype("string") == "19_32",
        "19_32",
        np.where(donor_meta["age_group4"].astype("string") == "50_77", "50_77", pd.NA),
    )
    donor_meta["age_extreme"] = pd.Series(donor_meta["age_extreme"], index=donor_meta.index, dtype="string")
    donor_meta = set_orders(donor_meta)
    return primary.reset_index(drop=True), donor_meta.reset_index(drop=True)


def mode_or_first(series: pd.Series) -> Any:
    s = series.dropna()
    if s.empty:
        return pd.NA
    vc = s.value_counts(dropna=True)
    if vc.empty:
        return s.iloc[0]
    return vc.index[0]


def assign_clone_size_bin(size: int) -> str:
    for label, (lo, hi) in CLONE_SIZE_BINS.items():
        if size >= lo and size <= hi:
            return label
    return "other"


def build_clone_table(primary_cells: pd.DataFrame) -> pd.DataFrame:
    if primary_cells.empty:
        raise ValueError("Primary cell table is empty; cannot build clone table")

    grouped = primary_cells.groupby(["donor_id", "analysis_clone_id"], observed=False)
    clone = grouped.agg(
        clone_size=("cell_id", "size"),
        age_years=("age_years", "median"),
        age_group2=("age_group2", first_non_null),
        age_group4=("age_group4", first_non_null),
        age_extreme=("age_extreme", first_non_null),
        sex=("sex", first_non_null),
        self_reported_ethnicity=("self_reported_ethnicity", first_non_null),
        Country=("Country", first_non_null),
        analysis_clone_id_mode=("analysis_clone_id_mode", first_non_null),
        dominant_author_cell_type=("author_cell_type", mode_or_first),
        dominant_major_cell_type=("major_cell_type", mode_or_first),
        dominant_heavy_v_call=("heavy_v_call", mode_or_first),
        dominant_heavy_d_call=("heavy_d_call", mode_or_first),
        dominant_heavy_j_call=("heavy_j_call", mode_or_first),
        dominant_heavy_c_call=("heavy_c_call", mode_or_first),
        dominant_light_v_call=("light_v_call", mode_or_first),
        dominant_light_j_call=("light_j_call", mode_or_first),
        dominant_light_c_call=("light_c_call", mode_or_first),
        dominant_clonality_label=("clonality", mode_or_first),
        median_mu_freq=("mu_freq", "median"),
    ).reset_index()

    totals = clone.groupby("donor_id", observed=False)["clone_size"].sum().rename("n_analysis_cells")
    clone = clone.merge(totals, on="donor_id", how="left", validate="many_to_one")
    clone["clone_fraction"] = np.where(clone["n_analysis_cells"] > 0, clone["clone_size"] / clone["n_analysis_cells"], np.nan)
    clone["clone_rank_desc"] = clone.groupby("donor_id", observed=False)["clone_size"].rank(method="first", ascending=False).astype(int)
    clone["clone_size_bin"] = clone["clone_size"].map(assign_clone_size_bin)
    clone = set_orders(clone)
    return clone


def shannon_from_counts(counts: np.ndarray) -> float:
    counts = np.asarray(counts, dtype=float)
    counts = counts[counts > 0]
    if counts.size == 0:
        return np.nan
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum())


def simpson_from_counts(counts: np.ndarray) -> float:
    counts = np.asarray(counts, dtype=float)
    counts = counts[counts > 0]
    if counts.size == 0:
        return np.nan
    p = counts / counts.sum()
    return float(1.0 - np.square(p).sum())


def inverse_simpson_from_counts(counts: np.ndarray) -> float:
    counts = np.asarray(counts, dtype=float)
    counts = counts[counts > 0]
    if counts.size == 0:
        return np.nan
    p = counts / counts.sum()
    denom = np.square(p).sum()
    return float(1.0 / denom) if denom > 0 else np.nan


def d50_from_counts(counts: np.ndarray) -> float:
    counts = np.asarray(counts, dtype=float)
    counts = counts[counts > 0]
    if counts.size == 0:
        return np.nan
    ordered = np.sort(counts)[::-1]
    target = 0.5 * ordered.sum()
    cum = np.cumsum(ordered)
    idx = np.searchsorted(cum, target, side="left")
    return float(idx + 1)


def build_donor_metrics(clone_table: pd.DataFrame, donor_meta: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    arch_rows: list[dict[str, Any]] = []

    for donor_id, sub in clone_table.groupby("donor_id", observed=False):
        counts = sub["clone_size"].to_numpy(dtype=float)
        n_cells = int(counts.sum())
        n_clones = int((counts > 0).sum())
        shannon = shannon_from_counts(counts)
        normalized_shannon = float(shannon / math.log(n_clones)) if (pd.notna(shannon) and n_clones > 1) else np.nan
        simpson = simpson_from_counts(counts)
        inverse_simpson = inverse_simpson_from_counts(counts)
        pielou_evenness = normalized_shannon
        max_clone_fraction = float(np.max(counts) / n_cells) if n_cells > 0 else np.nan
        top5_clone_fraction = float(np.sort(counts)[::-1][:5].sum() / n_cells) if n_cells > 0 else np.nan
        expanded_fraction_ge2 = float(counts[counts >= 2].sum() / n_cells) if n_cells > 0 else np.nan
        expanded_fraction_ge5 = float(counts[counts >= 5].sum() / n_cells) if n_cells > 0 else np.nan
        singleton_fraction = float(counts[counts == 1].sum() / n_cells) if n_cells > 0 else np.nan
        clones_per_cell = float(n_clones / n_cells) if n_cells > 0 else np.nan
        d50 = d50_from_counts(counts)

        meta = donor_meta.loc[donor_meta["donor_id"] == donor_id].iloc[0].to_dict() if donor_id in donor_meta["donor_id"].values else {}
        row = {
            "donor_id": donor_id,
            **meta,
            "n_analysis_cells": n_cells,
            "n_analysis_clones": n_clones,
            "clones_per_cell": clones_per_cell,
            "shannon": shannon,
            "normalized_shannon": normalized_shannon,
            "simpson": simpson,
            "inverse_simpson": inverse_simpson,
            "pielou_evenness": pielou_evenness,
            "max_clone_fraction": max_clone_fraction,
            "top5_clone_fraction": top5_clone_fraction,
            "expanded_fraction_ge2": expanded_fraction_ge2,
            "expanded_fraction_ge5": expanded_fraction_ge5,
            "singleton_fraction": singleton_fraction,
            "d50": d50,
            "analysis_clone_id_mode": sub["analysis_clone_id_mode"].dropna().iloc[0] if sub["analysis_clone_id_mode"].notna().any() else pd.NA,
        }
        rows.append(row)

        for bin_label in ["singleton", "small_2_3", "medium_4_9", "large_ge10"]:
            if n_cells > 0:
                frac = float(sub.loc[sub["clone_size_bin"] == bin_label, "clone_size"].sum() / n_cells)
            else:
                frac = np.nan
            arch_rows.append({
                "donor_id": donor_id,
                **{k: meta.get(k, pd.NA) for k in ["age_years", "age_group2", "age_group4", "age_extreme", "sex", "self_reported_ethnicity", "Country"]},
                "analysis_clone_id_mode": row["analysis_clone_id_mode"],
                "clone_size_bin": bin_label,
                "cell_fraction": frac,
                "n_analysis_cells": n_cells,
                "n_analysis_clones": n_clones,
            })

    donor_metrics = pd.DataFrame(rows)
    architecture = pd.DataFrame(arch_rows)
    donor_metrics = set_orders(donor_metrics)
    architecture = set_orders(architecture)
    return donor_metrics, architecture


def build_descriptive_tables(donor_metrics: pd.DataFrame, architecture: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    desc2_rows: list[dict[str, Any]] = []
    desc4_rows: list[dict[str, Any]] = []

    for grp in AGE2_ORDER:
        sub = donor_metrics[donor_metrics["age_group2"].astype("string") == grp].copy()
        if sub.empty:
            continue
        row = {
            "age_group2": grp,
            "n_donors": int(sub["donor_id"].nunique()),
            "median_age_years": float(sub["age_years"].median()),
        }
        for metric in ALL_METRICS:
            row[f"median_{metric}"] = safe_float(sub[metric].median()) if metric in sub.columns else np.nan
            row[f"iqr25_{metric}"] = safe_float(sub[metric].quantile(0.25)) if metric in sub.columns else np.nan
            row[f"iqr75_{metric}"] = safe_float(sub[metric].quantile(0.75)) if metric in sub.columns else np.nan
        desc2_rows.append(row)

    for grp in AGE4_ORDER:
        sub = donor_metrics[donor_metrics["age_group4"].astype("string") == grp].copy()
        if sub.empty:
            continue
        row = {
            "age_group4": grp,
            "n_donors": int(sub["donor_id"].nunique()),
            "median_age_years": float(sub["age_years"].median()),
        }
        for metric in ALL_METRICS:
            row[f"median_{metric}"] = safe_float(sub[metric].median()) if metric in sub.columns else np.nan
            row[f"iqr25_{metric}"] = safe_float(sub[metric].quantile(0.25)) if metric in sub.columns else np.nan
            row[f"iqr75_{metric}"] = safe_float(sub[metric].quantile(0.75)) if metric in sub.columns else np.nan
        for bin_label in ["singleton", "small_2_3", "medium_4_9", "large_ge10"]:
            a = architecture[(architecture["age_group4"].astype("string") == grp) & (architecture["clone_size_bin"] == bin_label)]
            row[f"mean_architecture_{bin_label}"] = safe_float(a["cell_fraction"].mean()) if not a.empty else np.nan
        desc4_rows.append(row)

    return pd.DataFrame(desc2_rows), pd.DataFrame(desc4_rows)


# =========================
# MODELING
# =========================
def run_binary_models(donor_metrics: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    base = donor_metrics.copy()
    base = set_orders(base)

    for metric in ALL_METRICS:
        if metric not in base.columns:
            continue
        sub = base[base[metric].notna()].copy()
        sub = sub[sub["age_group2"].astype("string").isin(AGE2_ORDER)].copy()
        row: dict[str, Any] = {
            "metric": metric,
            "is_primary_metric": metric in PRIMARY_METRICS,
            "analysis": "binary_age_group2",
            "n_donors": int(sub["donor_id"].nunique()),
            "n_young": int((sub["age_group2"].astype("string") == "young_under50").sum()),
            "n_old": int((sub["age_group2"].astype("string") == "old_50plus").sum()),
            "median_young": safe_float(sub.loc[sub["age_group2"].astype("string") == "young_under50", metric].median()),
            "median_old": safe_float(sub.loc[sub["age_group2"].astype("string") == "old_50plus", metric].median()),
            "delta_median_old_minus_young": np.nan,
            "mw_pvalue": np.nan,
            "model_formula": pd.NA,
            "coef_old_vs_young": np.nan,
            "se_old_vs_young": np.nan,
            "t_old_vs_young": np.nan,
            "pvalue_old_vs_young": np.nan,
            "model_r2": np.nan,
            "direction_old_vs_young": "NA",
            "model_status": "not_run",
        }
        if row["n_young"] > 0 and row["n_old"] > 0:
            row["delta_median_old_minus_young"] = safe_float(row["median_old"] - row["median_young"])
        if SCIPY_AVAILABLE and row["n_young"] >= MIN_DONORS_PER_AGE_GROUP_FOR_MODEL and row["n_old"] >= MIN_DONORS_PER_AGE_GROUP_FOR_MODEL:
            try:
                y = sub.loc[sub["age_group2"].astype("string") == "young_under50", metric]
                o = sub.loc[sub["age_group2"].astype("string") == "old_50plus", metric]
                row["mw_pvalue"] = float(mannwhitneyu(y, o, alternative="two-sided").pvalue)
            except Exception:
                row["mw_pvalue"] = np.nan

        if STATSMODELS_AVAILABLE and row["n_young"] >= MIN_DONORS_PER_AGE_GROUP_FOR_MODEL and row["n_old"] >= MIN_DONORS_PER_AGE_GROUP_FOR_MODEL:
            covs = choose_covariates(sub)
            rhs = ["C(age_group2)"] + covs
            formula = f"{metric} ~ " + " + ".join(rhs)
            row["model_formula"] = formula
            try:
                fit = smf.ols(formula=formula, data=sub).fit(cov_type="HC3")
                term = next((x for x in fit.params.index if "age_group2" in str(x) and ("old_50plus" in str(x) or "T.old_50plus" in str(x))), None)
                if term is not None:
                    row["coef_old_vs_young"] = float(fit.params[term])
                    row["se_old_vs_young"] = float(fit.bse[term])
                    row["t_old_vs_young"] = float(fit.tvalues[term])
                    row["pvalue_old_vs_young"] = float(fit.pvalues[term])
                    row["direction_old_vs_young"] = effect_direction_label(row["coef_old_vs_young"])
                row["model_r2"] = float(getattr(fit, "rsquared", np.nan))
                row["model_status"] = "ok"
            except Exception as e:
                row["model_status"] = f"model_failed:{type(e).__name__}"
        rows.append(row)

    out = pd.DataFrame(rows)
    if not out.empty:
        out["mw_fdr_bh"] = benjamini_hochberg(out["mw_pvalue"])
        out["model_fdr_bh"] = benjamini_hochberg(out["pvalue_old_vs_young"])
        out["model_fdr_bh_primary_metrics"] = np.nan
        mask = out["is_primary_metric"].fillna(False)
        out.loc[mask, "model_fdr_bh_primary_metrics"] = benjamini_hochberg(out.loc[mask, "pvalue_old_vs_young"])
    return out


def run_continuous_models(donor_metrics: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    base = donor_metrics.copy()

    for metric in ALL_METRICS:
        if metric not in base.columns:
            continue
        sub = base[base[metric].notna() & base["age_years"].notna()].copy()
        row: dict[str, Any] = {
            "metric": metric,
            "is_primary_metric": metric in PRIMARY_METRICS,
            "analysis": "continuous_age",
            "n_donors": int(sub["donor_id"].nunique()),
            "spearman_r": np.nan,
            "spearman_pvalue": np.nan,
            "model_formula": pd.NA,
            "age_years_coef": np.nan,
            "age_years_se": np.nan,
            "age_years_t": np.nan,
            "age_years_pvalue": np.nan,
            "model_r2": np.nan,
            "direction_continuous_age": "NA",
            "model_status": "not_run",
        }
        if SCIPY_AVAILABLE and row["n_donors"] >= MIN_DONORS_FOR_CONTINUOUS_MODEL:
            try:
                r, p = spearmanr(sub["age_years"], sub[metric], nan_policy="omit")
                row["spearman_r"] = float(r)
                row["spearman_pvalue"] = float(p)
            except Exception:
                pass
        if STATSMODELS_AVAILABLE and row["n_donors"] >= MIN_DONORS_FOR_CONTINUOUS_MODEL:
            covs = choose_covariates(sub)
            rhs = ["age_years"] + covs
            formula = f"{metric} ~ " + " + ".join(rhs)
            row["model_formula"] = formula
            try:
                fit = smf.ols(formula=formula, data=sub).fit(cov_type="HC3")
                if "age_years" in fit.params.index:
                    row["age_years_coef"] = float(fit.params["age_years"])
                    row["age_years_se"] = float(fit.bse["age_years"])
                    row["age_years_t"] = float(fit.tvalues["age_years"])
                    row["age_years_pvalue"] = float(fit.pvalues["age_years"])
                    row["direction_continuous_age"] = effect_direction_label(row["age_years_coef"])
                row["model_r2"] = float(getattr(fit, "rsquared", np.nan))
                row["model_status"] = "ok"
            except Exception as e:
                row["model_status"] = f"model_failed:{type(e).__name__}"
        rows.append(row)

    out = pd.DataFrame(rows)
    if not out.empty:
        out["spearman_fdr_bh"] = benjamini_hochberg(out["spearman_pvalue"])
        out["model_age_years_fdr_bh"] = benjamini_hochberg(out["age_years_pvalue"])
        out["model_age_years_fdr_bh_primary_metrics"] = np.nan
        mask = out["is_primary_metric"].fillna(False)
        out.loc[mask, "model_age_years_fdr_bh_primary_metrics"] = benjamini_hochberg(out.loc[mask, "age_years_pvalue"])
    return out


def run_age4_models(donor_metrics: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    base = donor_metrics.copy()
    base = set_orders(base)

    for metric in ALL_METRICS:
        if metric not in base.columns:
            continue
        sub = base[base[metric].notna() & base["age_group4"].astype("string").isin(AGE4_ORDER)].copy()
        counts = value_counts_dict_ordered(sub["age_group4"], AGE4_ORDER)
        row: dict[str, Any] = {
            "metric": metric,
            "is_primary_metric": metric in PRIMARY_METRICS,
            "analysis": "age_group4",
            "n_donors": int(sub["donor_id"].nunique()),
            **{f"n_{k}": v for k, v in counts.items()},
            "kruskal_pvalue": np.nan,
            "model_formula": pd.NA,
            "overall_agegroup4_model_pvalue": np.nan,
            "overall_agegroup4_model_r2": np.nan,
            "model_status": "not_run",
        }
        if SCIPY_AVAILABLE and sum(v >= MIN_DONORS_PER_AGE_GROUP_FOR_MODEL for v in counts.values()) == len(AGE4_ORDER):
            try:
                groups = [sub.loc[sub["age_group4"].astype("string") == grp, metric] for grp in AGE4_ORDER]
                row["kruskal_pvalue"] = float(kruskal(*groups).pvalue)
            except Exception:
                pass
        if STATSMODELS_AVAILABLE and sum(v >= MIN_DONORS_PER_AGE_GROUP_FOR_MODEL for v in counts.values()) == len(AGE4_ORDER):
            covs = choose_covariates(sub)
            full_rhs = ["C(age_group4)"] + covs
            red_rhs = covs.copy() if covs else ["1"]
            full_formula = f"{metric} ~ " + " + ".join(full_rhs)
            reduced_formula = f"{metric} ~ " + (" + ".join(red_rhs) if red_rhs != ["1"] else "1")
            row["model_formula"] = full_formula
            try:
                fit = smf.ols(formula=full_formula, data=sub).fit(cov_type="HC3")
                row["overall_agegroup4_model_r2"] = float(getattr(fit, "rsquared", np.nan))
                row["overall_agegroup4_model_pvalue"] = compare_models_pvalue(full_formula, reduced_formula, sub)
                row["model_status"] = "ok"
            except Exception as e:
                row["model_status"] = f"model_failed:{type(e).__name__}"
        rows.append(row)

    out = pd.DataFrame(rows)
    if not out.empty:
        out["kruskal_fdr_bh"] = benjamini_hochberg(out["kruskal_pvalue"])
        out["model_fdr_bh"] = benjamini_hochberg(out["overall_agegroup4_model_pvalue"])
        out["model_fdr_bh_primary_metrics"] = np.nan
        mask = out["is_primary_metric"].fillna(False)
        out.loc[mask, "model_fdr_bh_primary_metrics"] = benjamini_hochberg(out.loc[mask, "overall_agegroup4_model_pvalue"])
    return out


def run_extreme_models(donor_metrics: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    base = donor_metrics.copy()
    base["age_extreme"] = np.where(
        base["age_group4"].astype("string") == "19_32",
        "19_32",
        np.where(base["age_group4"].astype("string") == "50_77", "50_77", pd.NA),
    )
    base["age_extreme"] = pd.Series(base["age_extreme"], index=base.index, dtype="string")
    base = set_orders(base)

    for metric in ALL_METRICS:
        if metric not in base.columns:
            continue
        sub = base[base[metric].notna() & base["age_extreme"].astype("string").isin(EXTREME_AGE4_ORDER)].copy()
        row: dict[str, Any] = {
            "metric": metric,
            "is_primary_metric": metric in PRIMARY_METRICS,
            "analysis": "extreme_19_32_vs_50_77",
            "n_donors": int(sub["donor_id"].nunique()),
            "n_19_32": int((sub["age_extreme"].astype("string") == "19_32").sum()),
            "n_50_77": int((sub["age_extreme"].astype("string") == "50_77").sum()),
            "median_19_32": safe_float(sub.loc[sub["age_extreme"].astype("string") == "19_32", metric].median()),
            "median_50_77": safe_float(sub.loc[sub["age_extreme"].astype("string") == "50_77", metric].median()),
            "delta_median_oldest_minus_youngest": np.nan,
            "mw_pvalue": np.nan,
            "model_formula": pd.NA,
            "coef_50_77_vs_19_32": np.nan,
            "se_50_77_vs_19_32": np.nan,
            "t_50_77_vs_19_32": np.nan,
            "pvalue_50_77_vs_19_32": np.nan,
            "model_r2": np.nan,
            "direction_50_77_vs_19_32": "NA",
            "model_status": "not_run",
        }
        if row["n_19_32"] > 0 and row["n_50_77"] > 0:
            row["delta_median_oldest_minus_youngest"] = safe_float(row["median_50_77"] - row["median_19_32"])
        if SCIPY_AVAILABLE and row["n_19_32"] >= MIN_DONORS_PER_AGE_GROUP_FOR_MODEL and row["n_50_77"] >= MIN_DONORS_PER_AGE_GROUP_FOR_MODEL:
            try:
                y = sub.loc[sub["age_extreme"].astype("string") == "19_32", metric]
                o = sub.loc[sub["age_extreme"].astype("string") == "50_77", metric]
                row["mw_pvalue"] = float(mannwhitneyu(y, o, alternative="two-sided").pvalue)
            except Exception:
                pass
        if STATSMODELS_AVAILABLE and row["n_19_32"] >= MIN_DONORS_PER_AGE_GROUP_FOR_MODEL and row["n_50_77"] >= MIN_DONORS_PER_AGE_GROUP_FOR_MODEL:
            covs = choose_covariates(sub)
            rhs = ["C(age_extreme)"] + covs
            formula = f"{metric} ~ " + " + ".join(rhs)
            row["model_formula"] = formula
            try:
                fit = smf.ols(formula=formula, data=sub).fit(cov_type="HC3")
                term = next((x for x in fit.params.index if "age_extreme" in str(x) and ("50_77" in str(x) or "T.50_77" in str(x))), None)
                if term is not None:
                    row["coef_50_77_vs_19_32"] = float(fit.params[term])
                    row["se_50_77_vs_19_32"] = float(fit.bse[term])
                    row["t_50_77_vs_19_32"] = float(fit.tvalues[term])
                    row["pvalue_50_77_vs_19_32"] = float(fit.pvalues[term])
                    row["direction_50_77_vs_19_32"] = effect_direction_label(row["coef_50_77_vs_19_32"])
                row["model_r2"] = float(getattr(fit, "rsquared", np.nan))
                row["model_status"] = "ok"
            except Exception as e:
                row["model_status"] = f"model_failed:{type(e).__name__}"
        rows.append(row)

    out = pd.DataFrame(rows)
    if not out.empty:
        out["mw_fdr_bh"] = benjamini_hochberg(out["mw_pvalue"])
        out["model_fdr_bh"] = benjamini_hochberg(out["pvalue_50_77_vs_19_32"])
        out["model_fdr_bh_primary_metrics"] = np.nan
        mask = out["is_primary_metric"].fillna(False)
        out.loc[mask, "model_fdr_bh_primary_metrics"] = benjamini_hochberg(out.loc[mask, "pvalue_50_77_vs_19_32"])
    return out


# =========================
# FIGURES
# =========================
def _save_fig(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def plot_cohort_flow(summary12: dict[str, Any], donor_master: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = [
        "All donors in AIDAv1",
        "Primary-eligible donors",
        "Strict-eligible donors",
        "Default included donors",
    ]
    values = [
        int(summary12.get("cohort_summary", {}).get("n_donors_total", donor_master["donor_id"].nunique())),
        int(summary12.get("cohort_summary", {}).get("n_primary_eligible", donor_master.get("eligible_primary_ge30", pd.Series(dtype=bool)).sum() if "eligible_primary_ge30" in donor_master.columns else 0)),
        int(summary12.get("cohort_summary", {}).get("n_strict_eligible", donor_master.get("eligible_strict_ge50", pd.Series(dtype=bool)).sum() if "eligible_strict_ge50" in donor_master.columns else 0)),
        int(summary12.get("cohort_summary", {}).get("n_default_include", donor_master.get("aim3_v1_include_default", pd.Series(dtype=bool)).sum() if "aim3_v1_include_default" in donor_master.columns else 0)),
    ]
    y = np.arange(len(labels))
    ax.barh(y, values)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Number of donors")
    mode = summary12.get("cell_summary", {}).get("effective_clone_id_mode", summary12.get("cohort_summary", {}).get("effective_clone_id_mode", "unknown_mode"))
    ax.set_title(f"BCR cohort construction ({mode})")
    for yi, val in zip(y, values):
        ax.text(val + max(values) * 0.01, yi, str(val), va="center")
    _save_fig(fig, out_dir / "figures" / "Fig3A_bcr_cohort_flow.png")


def plot_box_by_agegroup2(df: pd.DataFrame, y_col: str, title: str, ylabel: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    order = [grp for grp in AGE2_ORDER if (df["age_group2"].astype("string") == grp).any()]
    data = [pd.to_numeric(df.loc[df["age_group2"].astype("string") == grp, y_col], errors="coerce").dropna().to_numpy() for grp in order]
    data_kept, order_kept = [], []
    for grp, arr in zip(order, data):
        if arr.size:
            data_kept.append(arr)
            order_kept.append(grp)
    if not data_kept:
        return
    ax.boxplot(data_kept, tick_labels=order_kept, showfliers=True)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    _save_fig(fig, out_path)


def plot_continuous_scatter(df: pd.DataFrame, x_col: str, y_col: str, title: str, xlabel: str, ylabel: str, out_path: Path) -> None:
    sub = df[[x_col, y_col]].copy()
    sub[x_col] = pd.to_numeric(sub[x_col], errors="coerce")
    sub[y_col] = pd.to_numeric(sub[y_col], errors="coerce")
    sub = sub.dropna()
    if sub.empty:
        return
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.scatter(sub[x_col], sub[y_col], alpha=0.8)
    if len(sub) >= 2:
        x = sub[x_col].to_numpy(dtype=float)
        y = sub[y_col].to_numpy(dtype=float)
        try:
            m, b = np.polyfit(x, y, 1)
            xx = np.linspace(float(np.min(x)), float(np.max(x)), 100)
            ax.plot(xx, m * xx + b)
        except Exception:
            pass
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    _save_fig(fig, out_path)


def plot_clone_architecture_agegroup4(architecture: pd.DataFrame, out_path: Path) -> None:
    if architecture.empty:
        return
    order_bins = ["singleton", "small_2_3", "medium_4_9", "large_ge10"]
    agg = (
        architecture.groupby(["age_group4", "clone_size_bin"], observed=False)["cell_fraction"]
        .mean()
        .reset_index()
    )
    wide = agg.pivot(index="age_group4", columns="clone_size_bin", values="cell_fraction").reindex(index=AGE4_ORDER, columns=order_bins)
    wide = wide.fillna(0.0)
    if wide.empty:
        return
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    bottom = np.zeros(len(wide), dtype=float)
    x = np.arange(len(wide))
    for col in order_bins:
        vals = wide[col].to_numpy(dtype=float)
        ax.bar(x, vals, bottom=bottom, label=col)
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels([str(i) for i in wide.index])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Mean donor-level cell fraction")
    ax.set_title("Clone-size architecture across age bins")
    ax.legend(frameon=False)
    _save_fig(fig, out_path)


def choose_representative_donor(donor_metrics: pd.DataFrame, age_group2: str) -> str | None:
    sub = donor_metrics[donor_metrics["age_group2"].astype("string") == age_group2].copy()
    if sub.empty or "n_analysis_cells" not in sub.columns:
        return None
    target = float(sub["n_analysis_cells"].median())
    sub["distance_to_group_median_depth"] = (pd.to_numeric(sub["n_analysis_cells"], errors="coerce") - target).abs()
    sub = sub.sort_values(["distance_to_group_median_depth", "n_analysis_cells"], ascending=[True, False])
    return str(sub.iloc[0]["donor_id"]) if not sub.empty else None


def plot_rank_abundance_examples(clone_table: pd.DataFrame, donor_metrics: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    chosen = []
    for grp in AGE2_ORDER:
        donor_id = choose_representative_donor(donor_metrics, grp)
        if donor_id is not None:
            chosen.append((grp, donor_id))
    if not chosen:
        return pd.DataFrame(columns=["age_group2", "donor_id", "clone_rank_desc", "clone_fraction"])

    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    plot_rows: list[dict[str, Any]] = []
    for grp, donor_id in chosen:
        sub = clone_table[clone_table["donor_id"] == donor_id].copy().sort_values("clone_rank_desc")
        if sub.empty:
            continue
        x = sub["clone_rank_desc"].to_numpy(dtype=int)
        y = sub["clone_fraction"].to_numpy(dtype=float)
        ax.plot(x, y, marker="o", label=f"{grp}: {donor_id}")
        for _, r in sub.iterrows():
            plot_rows.append({
                "age_group2": grp,
                "donor_id": donor_id,
                "clone_rank_desc": int(r["clone_rank_desc"]),
                "clone_fraction": float(r["clone_fraction"]),
                "clone_size": int(r["clone_size"]),
            })
    ax.set_xlabel("Clone rank")
    ax.set_ylabel("Clone fraction")
    ax.set_title("Representative donor rank-abundance curves")
    ax.legend(frameon=False)
    _save_fig(fig, out_path)
    return pd.DataFrame(plot_rows)


# =========================
# SUMMARY
# =========================
def build_primary_summary(summary12: dict[str, Any], donor_meta: pd.DataFrame, primary_cells: pd.DataFrame, clone_table: pd.DataFrame, donor_metrics: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {
        "upstream_qc_summary": summary12,
        "analysis_clone_id_mode": str(first_non_null(primary_cells["analysis_clone_id_mode"])) if "analysis_clone_id_mode" in primary_cells.columns else "unknown",
        "important_caveat": summary12.get("important_caveat", "No additional caveat provided by Script 12."),
        "n_default_included_donors": int(donor_meta["donor_id"].nunique()),
        "age_group2_counts": value_counts_dict_ordered(donor_meta["age_group2"], AGE2_ORDER) if "age_group2" in donor_meta.columns else {},
        "age_group4_counts": value_counts_dict_ordered(donor_meta["age_group4"], AGE4_ORDER) if "age_group4" in donor_meta.columns else {},
        "n_analysis_cells_total": int(primary_cells["cell_id"].nunique()) if "cell_id" in primary_cells.columns else int(len(primary_cells)),
        "n_analysis_clones_total": int(clone_table[["donor_id", "analysis_clone_id"]].drop_duplicates().shape[0]) if not clone_table.empty else 0,
        "median_analysis_cells_per_donor": safe_float(donor_metrics["n_analysis_cells"].median()) if "n_analysis_cells" in donor_metrics.columns else np.nan,
        "median_analysis_clones_per_donor": safe_float(donor_metrics["n_analysis_clones"].median()) if "n_analysis_clones" in donor_metrics.columns else np.nan,
    }
    if not donor_metrics.empty:
        out["primary_metric_medians"] = {m: safe_float(donor_metrics[m].median()) for m in PRIMARY_METRICS if m in donor_metrics.columns}
    else:
        out["primary_metric_medians"] = {}
    return out


# =========================
# MAIN
# =========================
def main() -> None:
    setup_logging()
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    logging.info("Starting Script 13: BCR clonality/diversity analysis")
    logging.info("Loading Script 12 outputs from %s", args.audit_dir)
    cell_qc, donor_qc, donor_master, summary12 = load_upstream(args.audit_dir)
    logging.info("Loaded upstream tables: %s cell_qc rows, %s donor_qc rows, %s donor_master rows", f"{len(cell_qc):,}", f"{len(donor_qc):,}", f"{len(donor_master):,}")

    primary_cells, donor_meta = build_primary_cell_table(cell_qc, donor_master, allow_nondefault_donors=args.allow_nondefault_donors)
    logging.info("Primary cell table: %s cells from %s donors", f"{len(primary_cells):,}", f"{donor_meta['donor_id'].nunique():,}")
    if primary_cells.empty:
        raise ValueError("Primary cell table is empty after filtering; cannot continue")

    clone_table = build_clone_table(primary_cells)
    donor_metrics, architecture = build_donor_metrics(clone_table, donor_meta)
    desc2, desc4 = build_descriptive_tables(donor_metrics, architecture)

    binary_models = run_binary_models(donor_metrics)
    continuous_models = run_continuous_models(donor_metrics)
    age4_models = run_age4_models(donor_metrics)
    extreme_models = run_extreme_models(donor_metrics)

    outputs = {
        "cell_table_primary": str(save_table(primary_cells, args.out_dir / "bcr_v1_cell_table_primary")),
        "clone_table_primary": str(save_table(clone_table, args.out_dir / "bcr_v1_clone_table_primary")),
        "donor_metrics_primary": str(save_table(donor_metrics, args.out_dir / "bcr_v1_donor_metrics_primary")),
        "clone_size_architecture_by_donor": str(save_table(architecture, args.out_dir / "bcr_v1_clone_size_architecture_by_donor")),
        "descriptive_agegroup2": str(save_table(desc2, args.out_dir / "bcr_v1_descriptive_agegroup2")),
        "descriptive_agegroup4": str(save_table(desc4, args.out_dir / "bcr_v1_descriptive_agegroup4")),
        "age_models_binary": str(save_table(binary_models, args.out_dir / "bcr_v1_age_models_binary")),
        "age_models_continuous": str(save_table(continuous_models, args.out_dir / "bcr_v1_age_models_continuous")),
        "age_models_age4": str(save_table(age4_models, args.out_dir / "bcr_v1_age_models_age4")),
        "age_models_extreme": str(save_table(extreme_models, args.out_dir / "bcr_v1_age_models_extreme")),
        "representative_rank_abundance_table": "",
    }

    if args.make_figures:
        plot_cohort_flow(summary12, donor_master, args.out_dir)
        plot_box_by_agegroup2(donor_meta, "n_usable_bcr_primary", "Usable BCR-positive cells by age group", "Usable BCR cells / donor", args.out_dir / "figures" / "Fig3B_usable_bcr_counts_by_agegroup2.png")
        plot_box_by_agegroup2(donor_metrics, "normalized_shannon", "Normalized Shannon diversity by age group", "Normalized Shannon", args.out_dir / "figures" / "Fig3C_normalized_shannon_agegroup2.png")
        plot_continuous_scatter(donor_metrics, "age_years", "normalized_shannon", "Continuous age vs normalized Shannon diversity", "Age (years)", "Normalized Shannon", args.out_dir / "figures" / "Fig3D_normalized_shannon_continuous_age.png")
        plot_box_by_agegroup2(donor_metrics, "max_clone_fraction", "Maximum clone fraction by age group", "Max clone fraction", args.out_dir / "figures" / "Fig3E_max_clone_fraction_agegroup2.png")
        plot_clone_architecture_agegroup4(architecture, args.out_dir / "figures" / "Fig3F_clone_size_architecture_agegroup4.png")
        rank_abundance_table = plot_rank_abundance_examples(clone_table, donor_metrics, args.out_dir / "figures" / "Fig3G_rank_abundance_examples.png")
        outputs["representative_rank_abundance_table"] = str(save_table(rank_abundance_table, args.out_dir / "bcr_v1_rank_abundance_examples_table"))

    summary13 = build_primary_summary(summary12, donor_meta, primary_cells, clone_table, donor_metrics)
    summary13["outputs"] = outputs
    write_json(summary13, args.out_dir / "bcr_v1_primary_summary.json")

    logging.info("Saved outputs: %s", outputs)
    logging.info("Primary donors analyzed: %s", f"{donor_meta['donor_id'].nunique():,}")
    logging.info("Primary cells analyzed: %s", f"{len(primary_cells):,}")
    logging.info("Primary clones analyzed: %s", f"{clone_table[['donor_id', 'analysis_clone_id']].drop_duplicates().shape[0]:,}")
    logging.info("Analysis clone ID mode: %s", summary13.get("analysis_clone_id_mode"))
    logging.info("Script 13 completed successfully.")


if __name__ == "__main__":
    main()