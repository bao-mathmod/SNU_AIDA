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
    from scipy.stats import mannwhitneyu, spearmanr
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

MEMORY_LIKE_LABELS = [
    "memory_B_IGHMhi",
    "memory_B_IGHMlo",
    "memory_B_unknown",
    "atypical_B",
]

STRICT_MIN_CELLS = 50
PRIMARY_GE50_MIN_CELLS = 50
DOWNSAMPLED_N = 30
DOWNSAMPLED_ITER = 100
MEMORY_ONLY_MIN_CELLS = 20
MIN_DONORS_PER_AGE_GROUP_FOR_MODEL = 8
MIN_DONORS_FOR_CONTINUOUS_MODEL = 20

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
    parser = argparse.ArgumentParser(description="Aim 3 Script 14: BCR clonality/diversity sensitivity analysis")
    parser.add_argument("--audit-dir", type=Path, default=DEFAULT_AUDIT_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--make-figures", action="store_true")
    parser.add_argument("--downsample-n", type=int, default=DOWNSAMPLED_N)
    parser.add_argument("--downsample-iter", type=int, default=DOWNSAMPLED_ITER)
    parser.add_argument("--random-seed", type=int, default=42)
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


def safe_float(x: Any) -> float:
    try:
        return float(x)
    except Exception:
        return np.nan


def first_non_null(x: pd.Series) -> Any:
    x = x.dropna()
    return x.iloc[0] if not x.empty else pd.NA


def effect_direction_label(x: float | None) -> str:
    if x is None or pd.isna(x):
        return "NA"
    if x > 0:
        return "higher"
    if x < 0:
        return "lower"
    return "no_change"


def choose_covariates(df: pd.DataFrame) -> list[str]:
    covs: list[str] = []
    if "sex" in df.columns and df["sex"].astype("string").nunique(dropna=True) > 1:
        covs.append("C(sex)")
    if "self_reported_ethnicity" in df.columns and df["self_reported_ethnicity"].astype("string").nunique(dropna=True) > 1:
        covs.append("C(self_reported_ethnicity)")
    return covs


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


# =========================
# DATA LOADING
# =========================
def load_upstream(audit_dir: Path, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any], pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    cell_qc = load_any_table(audit_dir / "bcr_v1_cell_qc_table")
    donor_qc = load_any_table(audit_dir / "bcr_v1_donor_qc_table")
    donor_master = load_any_table(audit_dir / "bcr_v1_donor_master")
    primary_cells = load_any_table(out_dir / "bcr_v1_cell_table_primary")
    donor_metrics_primary = load_any_table(out_dir / "bcr_v1_donor_metrics_primary")

    qc_summary_path = audit_dir / "bcr_v1_qc_summary.json"
    primary_summary_path = out_dir / "bcr_v1_primary_summary.json"
    if not qc_summary_path.exists():
        raise FileNotFoundError(f"Missing upstream Script 12 summary: {qc_summary_path}")
    if not primary_summary_path.exists():
        raise FileNotFoundError(f"Missing upstream Script 13 summary: {primary_summary_path}")

    with open(qc_summary_path, "r", encoding="utf-8") as f:
        qc_summary = json.load(f)
    with open(primary_summary_path, "r", encoding="utf-8") as f:
        primary_summary = json.load(f)

    for df in [cell_qc, donor_qc, donor_master, primary_cells, donor_metrics_primary]:
        for col in [c for c in [
            "cell_id", "donor_id", "author_cell_type", "major_cell_type", "sex",
            "self_reported_ethnicity", "Country", "development_stage", "age_group2",
            "age_group4", "effective_clone_id", "effective_clone_id_mode", "analysis_clone_id",
            "analysis_clone_id_mode", "heavy_v_call", "heavy_d_call", "heavy_j_call",
            "heavy_c_call", "light_v_call", "light_j_call", "light_c_call", "clonality"
        ] if c in df.columns]:
            df[col] = normalize_string_series(df[col])
        if "age_group2" in df.columns:
            df["age_group2"] = canonicalize_age_group2(df["age_group2"])
        if "age_group4" in df.columns:
            df["age_group4"] = canonicalize_age_group4(df["age_group4"])
        if "age_years" in df.columns:
            df["age_years"] = pd.to_numeric(df["age_years"], errors="coerce")

    cell_qc = set_orders(cell_qc)
    donor_qc = set_orders(donor_qc)
    donor_master = set_orders(donor_master)
    primary_cells = set_orders(primary_cells)
    donor_metrics_primary = set_orders(donor_metrics_primary)
    return cell_qc, donor_qc, donor_master, qc_summary, primary_cells, donor_metrics_primary, primary_summary


# =========================
# CORE METRICS
# =========================
def build_clone_table(cells: pd.DataFrame) -> pd.DataFrame:
    if cells.empty:
        return pd.DataFrame(columns=[
            "donor_id", "analysis_clone_id", "clone_size", "age_years", "age_group2", "age_group4",
            "sex", "self_reported_ethnicity", "Country", "analysis_clone_id_mode", "dominant_author_cell_type",
            "dominant_major_cell_type", "dominant_heavy_v_call", "dominant_heavy_d_call", "dominant_heavy_j_call",
            "dominant_heavy_c_call", "dominant_light_v_call", "dominant_light_j_call", "dominant_light_c_call",
            "dominant_clonality_label", "median_mu_freq", "n_analysis_cells", "clone_fraction",
            "clone_rank_desc", "clone_size_bin"
        ])

    grouped = cells.groupby(["donor_id", "analysis_clone_id"], observed=False)
    clone = grouped.agg(
        clone_size=("cell_id", "size"),
        age_years=("age_years", "median"),
        age_group2=("age_group2", first_non_null),
        age_group4=("age_group4", first_non_null),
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
    return set_orders(clone)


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
            "analysis_clone_id_mode": sub["analysis_clone_id_mode"].dropna().iloc[0] if "analysis_clone_id_mode" in sub.columns and sub["analysis_clone_id_mode"].notna().any() else pd.NA,
        }
        rows.append(row)

        for bin_label in ["singleton", "small_2_3", "medium_4_9", "large_ge10"]:
            frac = float(sub.loc[sub["clone_size_bin"] == bin_label, "clone_size"].sum() / n_cells) if n_cells > 0 else np.nan
            arch_rows.append({
                "donor_id": donor_id,
                **{k: meta.get(k, pd.NA) for k in ["age_years", "age_group2", "age_group4", "sex", "self_reported_ethnicity", "Country"]},
                "analysis_clone_id_mode": row["analysis_clone_id_mode"],
                "clone_size_bin": bin_label,
                "cell_fraction": frac,
                "n_analysis_cells": n_cells,
                "n_analysis_clones": n_clones,
            })

    donor_metrics = pd.DataFrame(rows)
    architecture = pd.DataFrame(arch_rows)
    return set_orders(donor_metrics), set_orders(architecture)


# =========================
# SCENARIO BUILDERS
# =========================
def get_default_donor_meta(donor_master: pd.DataFrame) -> pd.DataFrame:
    if "aim3_v1_include_default" not in donor_master.columns:
        raise ValueError("donor_master is missing aim3_v1_include_default from Script 12")
    keep_cols = [
        "donor_id", "age_years", "age_group2", "age_group4", "sex", "self_reported_ethnicity",
        "Country", "eligible_primary_ge30", "eligible_strict_ge50", "likely_control", "aim3_v1_include_default",
        "effective_clone_id_mode", "n_usable_bcr_primary", "n_usable_bcr_strict"
    ]
    donor_meta = donor_master[donor_master["aim3_v1_include_default"].fillna(False)].copy()
    donor_meta = donor_meta[[c for c in keep_cols if c in donor_meta.columns]].drop_duplicates("donor_id")
    return set_orders(donor_meta)


def ensure_primary_cells(primary_cells: pd.DataFrame) -> pd.DataFrame:
    need = ["donor_id", "cell_id", "analysis_clone_id", "age_group2", "age_group4", "age_years"]
    missing = [c for c in need if c not in primary_cells.columns]
    if missing:
        raise ValueError(f"Primary cell table is missing required columns: {missing}")
    return primary_cells.copy()


def build_scenario_strict(cell_qc: pd.DataFrame, donor_meta_default: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    use_ids = donor_meta_default.loc[donor_meta_default["eligible_strict_ge50"].fillna(False), "donor_id"]
    cells = cell_qc[
        cell_qc["donor_id"].isin(use_ids)
        & cell_qc["usable_bcr_strict"].fillna(False)
    ].copy()
    if cells.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    cells["analysis_clone_id"] = normalize_string_series(cells["effective_clone_id"])
    cells["analysis_clone_id_mode"] = normalize_string_series(cells["effective_clone_id_mode"])
    donor_meta = donor_meta_default[donor_meta_default["donor_id"].isin(use_ids)].copy()
    clone = build_clone_table(cells)
    donor_metrics, architecture = build_donor_metrics(clone, donor_meta)
    return donor_metrics, architecture, cells


def build_scenario_primary_ge50(primary_cells: pd.DataFrame, donor_meta_default: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    use_ids = donor_meta_default.loc[donor_meta_default["n_usable_bcr_primary"].fillna(0) >= PRIMARY_GE50_MIN_CELLS, "donor_id"]
    cells = primary_cells[primary_cells["donor_id"].isin(use_ids)].copy()
    if cells.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    donor_meta = donor_meta_default[donor_meta_default["donor_id"].isin(use_ids)].copy()
    clone = build_clone_table(cells)
    donor_metrics, architecture = build_donor_metrics(clone, donor_meta)
    return donor_metrics, architecture, cells


def build_scenario_memory_only(primary_cells: pd.DataFrame, donor_meta_default: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cells = primary_cells[primary_cells["author_cell_type"].astype("string").isin(MEMORY_LIKE_LABELS)].copy()
    counts = cells.groupby("donor_id", observed=False).size().rename("n_memory_cells").reset_index()
    use_ids = counts.loc[counts["n_memory_cells"] >= MEMORY_ONLY_MIN_CELLS, "donor_id"]
    cells = cells[cells["donor_id"].isin(use_ids)].copy()
    if cells.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    donor_meta = donor_meta_default[donor_meta_default["donor_id"].isin(use_ids)].copy()
    donor_meta = donor_meta.merge(counts, on="donor_id", how="left")
    clone = build_clone_table(cells)
    donor_metrics, architecture = build_donor_metrics(clone, donor_meta)
    return donor_metrics, architecture, cells


def compute_metrics_from_counts(counts: np.ndarray) -> dict[str, float]:
    counts = np.asarray(counts, dtype=float)
    counts = counts[counts > 0]
    n_cells = int(counts.sum())
    n_clones = int((counts > 0).sum())
    shannon = shannon_from_counts(counts)
    normalized_shannon = float(shannon / math.log(n_clones)) if (pd.notna(shannon) and n_clones > 1) else np.nan
    simpson = simpson_from_counts(counts)
    inverse_simpson = inverse_simpson_from_counts(counts)
    max_clone_fraction = float(np.max(counts) / n_cells) if n_cells > 0 else np.nan
    top5_clone_fraction = float(np.sort(counts)[::-1][:5].sum() / n_cells) if n_cells > 0 else np.nan
    expanded_fraction_ge2 = float(counts[counts >= 2].sum() / n_cells) if n_cells > 0 else np.nan
    expanded_fraction_ge5 = float(counts[counts >= 5].sum() / n_cells) if n_cells > 0 else np.nan
    singleton_fraction = float(counts[counts == 1].sum() / n_cells) if n_cells > 0 else np.nan
    clones_per_cell = float(n_clones / n_cells) if n_cells > 0 else np.nan
    d50 = d50_from_counts(counts)
    return {
        "n_analysis_cells": n_cells,
        "n_analysis_clones": n_clones,
        "clones_per_cell": clones_per_cell,
        "shannon": shannon,
        "normalized_shannon": normalized_shannon,
        "simpson": simpson,
        "inverse_simpson": inverse_simpson,
        "pielou_evenness": normalized_shannon,
        "max_clone_fraction": max_clone_fraction,
        "top5_clone_fraction": top5_clone_fraction,
        "expanded_fraction_ge2": expanded_fraction_ge2,
        "expanded_fraction_ge5": expanded_fraction_ge5,
        "singleton_fraction": singleton_fraction,
        "d50": d50,
    }


def build_scenario_downsampled(primary_cells: pd.DataFrame, donor_meta_default: pd.DataFrame, downsample_n: int, n_iter: int, seed: int) -> pd.DataFrame:
    cells = primary_cells.copy()
    donor_sizes = cells.groupby("donor_id", observed=False).size().rename("n_analysis_cells_full")
    use_ids = donor_sizes[donor_sizes >= downsample_n].index.astype("string")
    donor_meta = donor_meta_default[donor_meta_default["donor_id"].isin(use_ids)].copy().set_index("donor_id")
    if donor_meta.empty:
        return pd.DataFrame()

    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []

    grouped = {donor_id: sub.reset_index(drop=True) for donor_id, sub in cells[cells["donor_id"].isin(use_ids)].groupby("donor_id", observed=False)}
    for donor_id, sub in grouped.items():
        idx = np.arange(len(sub))
        metrics_list: list[dict[str, float]] = []
        for _ in range(n_iter):
            take = rng.choice(idx, size=downsample_n, replace=False)
            sampled = sub.iloc[take].copy()
            counts = sampled.groupby("analysis_clone_id", observed=False).size().to_numpy(dtype=float)
            metrics_list.append(compute_metrics_from_counts(counts))
        mdf = pd.DataFrame(metrics_list)
        meta = donor_meta.loc[donor_id].to_dict()
        row = {
            "donor_id": donor_id,
            **meta,
            "n_analysis_cells_full": int(len(sub)),
            "downsample_n": int(downsample_n),
            "downsample_iter": int(n_iter),
        }
        for metric in ALL_METRICS:
            if metric in mdf.columns:
                row[f"{metric}_mean"] = safe_float(mdf[metric].mean())
                row[f"{metric}_sd"] = safe_float(mdf[metric].std(ddof=1))
        rows.append(row)
    out = pd.DataFrame(rows)
    return set_orders(out)


# =========================
# MODELING
# =========================
def run_binary_models(df: pd.DataFrame, metric_map: dict[str, str], scenario: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    base = set_orders(df.copy())

    for metric_label, value_col in metric_map.items():
        if value_col not in base.columns:
            continue
        sub = base[base[value_col].notna() & base["age_group2"].astype("string").isin(AGE2_ORDER)].copy()
        row: dict[str, Any] = {
            "scenario": scenario,
            "age_lens": "binary_age_group2",
            "metric": metric_label,
            "value_col": value_col,
            "is_primary_metric": metric_label in PRIMARY_METRICS,
            "n_donors": int(sub["donor_id"].nunique()),
            "n_young": int((sub["age_group2"].astype("string") == "young_under50").sum()),
            "n_old": int((sub["age_group2"].astype("string") == "old_50plus").sum()),
            "median_young": safe_float(sub.loc[sub["age_group2"].astype("string") == "young_under50", value_col].median()),
            "median_old": safe_float(sub.loc[sub["age_group2"].astype("string") == "old_50plus", value_col].median()),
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
                y = sub.loc[sub["age_group2"].astype("string") == "young_under50", value_col]
                o = sub.loc[sub["age_group2"].astype("string") == "old_50plus", value_col]
                row["mw_pvalue"] = float(mannwhitneyu(y, o, alternative="two-sided").pvalue)
            except Exception:
                pass
        if STATSMODELS_AVAILABLE and row["n_young"] >= MIN_DONORS_PER_AGE_GROUP_FOR_MODEL and row["n_old"] >= MIN_DONORS_PER_AGE_GROUP_FOR_MODEL:
            covs = choose_covariates(sub)
            formula = f"{value_col} ~ " + " + ".join(["C(age_group2)"] + covs)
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


def run_continuous_models(df: pd.DataFrame, metric_map: dict[str, str], scenario: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    base = df.copy()
    for metric_label, value_col in metric_map.items():
        if value_col not in base.columns:
            continue
        sub = base[base[value_col].notna() & base["age_years"].notna()].copy()
        row: dict[str, Any] = {
            "scenario": scenario,
            "age_lens": "continuous_age",
            "metric": metric_label,
            "value_col": value_col,
            "is_primary_metric": metric_label in PRIMARY_METRICS,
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
                r, p = spearmanr(sub["age_years"], sub[value_col], nan_policy="omit")
                row["spearman_r"] = float(r)
                row["spearman_pvalue"] = float(p)
            except Exception:
                pass
        if STATSMODELS_AVAILABLE and row["n_donors"] >= MIN_DONORS_FOR_CONTINUOUS_MODEL:
            covs = choose_covariates(sub)
            formula = f"{value_col} ~ " + " + ".join(["age_years"] + covs)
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


# =========================
# FIGURES
# =========================
def plot_depth_vs_diversity_raw(df: pd.DataFrame, out_path: Path) -> None:
    if df.empty or "n_analysis_cells" not in df.columns or "normalized_shannon" not in df.columns:
        return
    sub = df[df["n_analysis_cells"].notna() & df["normalized_shannon"].notna()].copy()
    if sub.empty:
        return
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.scatter(sub["n_analysis_cells"], sub["normalized_shannon"], alpha=0.7)
    ax.set_xlabel("Analysis cells per donor")
    ax.set_ylabel("Normalized Shannon")
    ax.set_title("Raw depth vs diversity")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _boxplot(df: pd.DataFrame, group_col: str, value_col: str, order: list[str], title: str, ylab: str, out_path: Path) -> None:
    sub = df[df[group_col].notna() & df[value_col].notna()].copy()
    if sub.empty:
        return
    data_kept = []
    order_kept = []
    for grp in order:
        vals = pd.to_numeric(sub.loc[sub[group_col].astype("string") == grp, value_col], errors="coerce").dropna().tolist()
        if vals:
            data_kept.append(vals)
            order_kept.append(grp)
    if not data_kept:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.boxplot(data_kept, tick_labels=order_kept, showfliers=True)
    ax.set_ylabel(ylab)
    ax.set_title(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_binary_effect_comparison(models: pd.DataFrame, out_path: Path) -> None:
    if models.empty:
        return
    sub = models[(models["age_lens"] == "binary_age_group2") & (models["metric"].isin(PRIMARY_METRICS))].copy()
    if sub.empty:
        return
    sub["label"] = sub["scenario"].astype(str) + " | " + sub["metric"].astype(str)
    sub = sub.sort_values(["metric", "scenario"]).reset_index(drop=True)
    y = np.arange(len(sub))
    coef = pd.to_numeric(sub["coef_old_vs_young"], errors="coerce")
    se = pd.to_numeric(sub["se_old_vs_young"], errors="coerce")
    fig_h = max(5, 0.35 * len(sub))
    fig, ax = plt.subplots(figsize=(9, fig_h))
    ax.errorbar(coef, y, xerr=1.96 * se, fmt='o')
    ax.axvline(0, linestyle='--')
    ax.set_yticks(y)
    ax.set_yticklabels(sub["label"])
    ax.set_xlabel("Binary age coefficient (old vs young)")
    ax.set_title("Sensitivity comparison across primary metrics")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


# =========================
# MAIN
# =========================
def main() -> None:
    args = parse_args()
    setup_logging()
    logging.info("Starting Script 14: BCR clonality/diversity sensitivity analysis")
    logging.info("Loading Script 12/13 outputs from %s and %s", args.audit_dir, args.out_dir)

    cell_qc, donor_qc, donor_master, qc_summary, primary_cells, donor_metrics_primary, primary_summary = load_upstream(args.audit_dir, args.out_dir)
    donor_meta_default = get_default_donor_meta(donor_master)
    primary_cells = ensure_primary_cells(primary_cells)

    logging.info(
        "Loaded upstream tables: %s cell_qc rows, %s donor_qc rows, %s donor_master rows, %s primary cells, %s primary donor metrics rows",
        f"{len(cell_qc):,}", f"{len(donor_qc):,}", f"{len(donor_master):,}", f"{len(primary_cells):,}", f"{len(donor_metrics_primary):,}"
    )

    outputs: dict[str, str] = {}
    scenario_summary_rows: list[dict[str, Any]] = []
    model_frames: list[pd.DataFrame] = []

    # Baseline scenario copied from Script 13 primary donor metrics.
    baseline = donor_metrics_primary[donor_metrics_primary["donor_id"].isin(donor_meta_default["donor_id"])].copy()
    baseline = set_orders(baseline)
    scenario_summary_rows.append({
        "scenario": "primary_default",
        "n_donors": int(baseline["donor_id"].nunique()),
        "median_n_analysis_cells": safe_float(baseline["n_analysis_cells"].median()) if "n_analysis_cells" in baseline.columns else np.nan,
        "median_n_analysis_clones": safe_float(baseline["n_analysis_clones"].median()) if "n_analysis_clones" in baseline.columns else np.nan,
        "median_normalized_shannon": safe_float(baseline["normalized_shannon"].median()) if "normalized_shannon" in baseline.columns else np.nan,
        "median_max_clone_fraction": safe_float(baseline["max_clone_fraction"].median()) if "max_clone_fraction" in baseline.columns else np.nan,
        "median_expanded_fraction_ge2": safe_float(baseline["expanded_fraction_ge2"].median()) if "expanded_fraction_ge2" in baseline.columns else np.nan,
        "analysis_clone_id_mode": mode_or_first(baseline["analysis_clone_id_mode"]) if "analysis_clone_id_mode" in baseline.columns else pd.NA,
        "notes": "Baseline Script 13 primary donor metrics",
    })
    model_frames.append(run_binary_models(baseline, {m: m for m in PRIMARY_METRICS}, "primary_default"))
    model_frames.append(run_continuous_models(baseline, {m: m for m in PRIMARY_METRICS}, "primary_default"))

    # strict usable definition
    strict_metrics, strict_arch, strict_cells = build_scenario_strict(cell_qc, donor_meta_default)
    if not strict_metrics.empty:
        outputs["donor_metrics_strict"] = str(save_table(strict_metrics, args.out_dir / "bcr_v1_donor_metrics_strict"))
        outputs["clone_size_architecture_strict"] = str(save_table(strict_arch, args.out_dir / "bcr_v1_clone_size_architecture_strict"))
        scenario_summary_rows.append({
            "scenario": "strict_usable_definition",
            "n_donors": int(strict_metrics["donor_id"].nunique()),
            "median_n_analysis_cells": safe_float(strict_metrics["n_analysis_cells"].median()),
            "median_n_analysis_clones": safe_float(strict_metrics["n_analysis_clones"].median()),
            "median_normalized_shannon": safe_float(strict_metrics["normalized_shannon"].median()),
            "median_max_clone_fraction": safe_float(strict_metrics["max_clone_fraction"].median()),
            "median_expanded_fraction_ge2": safe_float(strict_metrics["expanded_fraction_ge2"].median()),
            "analysis_clone_id_mode": mode_or_first(strict_metrics["analysis_clone_id_mode"]),
            "notes": f"Strict cells only; donors with >= {STRICT_MIN_CELLS} strict-usable cells",
        })
        model_frames.append(run_binary_models(strict_metrics, {m: m for m in PRIMARY_METRICS}, "strict_usable_definition"))
        model_frames.append(run_continuous_models(strict_metrics, {m: m for m in PRIMARY_METRICS}, "strict_usable_definition"))

    # primary threshold ge50
    ge50_metrics, ge50_arch, ge50_cells = build_scenario_primary_ge50(primary_cells, donor_meta_default)
    if not ge50_metrics.empty:
        outputs["donor_metrics_primary_ge50"] = str(save_table(ge50_metrics, args.out_dir / "bcr_v1_donor_metrics_primary_ge50"))
        outputs["clone_size_architecture_primary_ge50"] = str(save_table(ge50_arch, args.out_dir / "bcr_v1_clone_size_architecture_primary_ge50"))
        scenario_summary_rows.append({
            "scenario": "primary_threshold_ge50",
            "n_donors": int(ge50_metrics["donor_id"].nunique()),
            "median_n_analysis_cells": safe_float(ge50_metrics["n_analysis_cells"].median()),
            "median_n_analysis_clones": safe_float(ge50_metrics["n_analysis_clones"].median()),
            "median_normalized_shannon": safe_float(ge50_metrics["normalized_shannon"].median()),
            "median_max_clone_fraction": safe_float(ge50_metrics["max_clone_fraction"].median()),
            "median_expanded_fraction_ge2": safe_float(ge50_metrics["expanded_fraction_ge2"].median()),
            "analysis_clone_id_mode": mode_or_first(ge50_metrics["analysis_clone_id_mode"]),
            "notes": f"Primary cells only; donors with >= {PRIMARY_GE50_MIN_CELLS} primary analysis cells",
        })
        model_frames.append(run_binary_models(ge50_metrics, {m: m for m in PRIMARY_METRICS}, "primary_threshold_ge50"))
        model_frames.append(run_continuous_models(ge50_metrics, {m: m for m in PRIMARY_METRICS}, "primary_threshold_ge50"))

    # downsampled30 mean
    downsampled_metrics = build_scenario_downsampled(primary_cells, donor_meta_default, args.downsample_n, args.downsample_iter, args.random_seed)
    if not downsampled_metrics.empty:
        outputs["donor_metrics_downsampled30"] = str(save_table(downsampled_metrics, args.out_dir / f"bcr_v1_donor_metrics_downsampled{args.downsample_n}"))
        scenario_summary_rows.append({
            "scenario": f"downsampled{args.downsample_n}_mean",
            "n_donors": int(downsampled_metrics["donor_id"].nunique()),
            "median_n_analysis_cells": safe_float(downsampled_metrics["n_analysis_cells_full"].median()),
            "median_n_analysis_clones": safe_float(downsampled_metrics["n_analysis_clones_mean"].median()),
            "median_normalized_shannon": safe_float(downsampled_metrics["normalized_shannon_mean"].median()),
            "median_max_clone_fraction": safe_float(downsampled_metrics["max_clone_fraction_mean"].median()),
            "median_expanded_fraction_ge2": safe_float(downsampled_metrics["expanded_fraction_ge2_mean"].median()),
            "analysis_clone_id_mode": mode_or_first(downsampled_metrics["effective_clone_id_mode"] if "effective_clone_id_mode" in downsampled_metrics.columns else pd.Series(pd.NA, index=downsampled_metrics.index)),
            "notes": f"Primary cells downsampled to {args.downsample_n} cells per donor over {args.downsample_iter} iterations",
        })
        metric_map = {m: f"{m}_mean" for m in PRIMARY_METRICS}
        model_frames.append(run_binary_models(downsampled_metrics, metric_map, f"downsampled{args.downsample_n}_mean"))
        model_frames.append(run_continuous_models(downsampled_metrics, metric_map, f"downsampled{args.downsample_n}_mean"))

    # memory only
    memory_metrics, memory_arch, memory_cells = build_scenario_memory_only(primary_cells, donor_meta_default)
    if not memory_metrics.empty:
        outputs["donor_metrics_memory_only"] = str(save_table(memory_metrics, args.out_dir / "bcr_v1_donor_metrics_memory_only"))
        outputs["clone_size_architecture_memory_only"] = str(save_table(memory_arch, args.out_dir / "bcr_v1_clone_size_architecture_memory_only"))
        scenario_summary_rows.append({
            "scenario": "memory_only_primary",
            "n_donors": int(memory_metrics["donor_id"].nunique()),
            "median_n_analysis_cells": safe_float(memory_metrics["n_analysis_cells"].median()),
            "median_n_analysis_clones": safe_float(memory_metrics["n_analysis_clones"].median()),
            "median_normalized_shannon": safe_float(memory_metrics["normalized_shannon"].median()),
            "median_max_clone_fraction": safe_float(memory_metrics["max_clone_fraction"].median()),
            "median_expanded_fraction_ge2": safe_float(memory_metrics["expanded_fraction_ge2"].median()),
            "analysis_clone_id_mode": mode_or_first(memory_metrics["analysis_clone_id_mode"]),
            "notes": f"Primary cells restricted to memory-like labels; donors with >= {MEMORY_ONLY_MIN_CELLS} retained cells",
        })
        model_frames.append(run_binary_models(memory_metrics, {m: m for m in PRIMARY_METRICS}, "memory_only_primary"))
        model_frames.append(run_continuous_models(memory_metrics, {m: m for m in PRIMARY_METRICS}, "memory_only_primary"))

    scenario_summary = pd.DataFrame(scenario_summary_rows)
    outputs["sensitivity_scenario_summary"] = str(save_table(scenario_summary, args.out_dir / "bcr_v1_sensitivity_scenario_summary"))

    sensitivity_models = pd.concat([x for x in model_frames if not x.empty], ignore_index=True) if model_frames else pd.DataFrame()
    if not sensitivity_models.empty:
        outputs["sensitivity_models"] = str(save_table(sensitivity_models, args.out_dir / "bcr_v1_sensitivity_models"))

    if args.make_figures:
        fig_dir = args.out_dir / "figures"
        plot_depth_vs_diversity_raw(baseline, fig_dir / "FigS3A_depth_vs_diversity_raw.png")
        if not downsampled_metrics.empty:
            _boxplot(
                downsampled_metrics,
                "age_group2",
                "normalized_shannon_mean",
                AGE2_ORDER,
                f"Downsampled ({args.downsample_n}) normalized Shannon by age group",
                "Normalized Shannon (downsample mean)",
                fig_dir / "FigS3B_downsampled30_normalized_shannon_agegroup2.png",
            )
        if not sensitivity_models.empty:
            plot_binary_effect_comparison(sensitivity_models, fig_dir / "FigS3C_binary_age_effect_comparison.png")
        if not memory_metrics.empty:
            _boxplot(
                memory_metrics,
                "age_group2",
                "max_clone_fraction",
                AGE2_ORDER,
                "Memory-only max clone fraction by age group",
                "Max clone fraction",
                fig_dir / "FigS3D_memory_only_max_clone_fraction_agegroup2.png",
            )

    summary = {
        "upstream_qc_summary": qc_summary,
        "upstream_primary_summary": primary_summary,
        "downsample_n": int(args.downsample_n),
        "downsample_iter": int(args.downsample_iter),
        "scenarios": scenario_summary.to_dict(orient="records"),
        "n_sensitivity_model_rows": int(len(sensitivity_models)) if not sensitivity_models.empty else 0,
        "outputs": outputs,
    }
    summary_path = args.out_dir / "bcr_v1_sensitivity_summary.json"
    write_json(summary, summary_path)
    outputs["sensitivity_summary_json"] = str(summary_path)

    logging.info("Saved outputs: %s", outputs)
    logging.info("Scenario rows: %s", len(scenario_summary))
    logging.info("Sensitivity model rows: %s", len(sensitivity_models))
    logging.info("Script 14 completed successfully.")


if __name__ == "__main__":
    main()