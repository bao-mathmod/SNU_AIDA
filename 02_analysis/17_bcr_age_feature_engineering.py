#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =========================
# DEFAULT PATHS / CONFIG
# =========================
DEFAULT_AUDIT_DIR = Path("/mnt/18T/chibao/atlas/data/08_phase2_bcell_aim3_bcr_age_repertoire/audit")
DEFAULT_AIM1_OUT_DIR = Path("/mnt/18T/chibao/atlas/data/07_phase2_bcell_aim3_bcr_clonality_diversity")
DEFAULT_OUT_DIR = Path("/mnt/18T/chibao/atlas/data/08_phase2_bcell_aim3_bcr_age_repertoire")

AGE2_ORDER = ["young_under50", "old_50plus"]
AGE4_ORDER = ["19_32", "33_40", "41_49", "50_77"]
B_SUBTYPE_ORDER = [
    "naive_B",
    "memory_B_IGHMhi",
    "memory_B_IGHMlo",
    "memory_B_unknown",
    "atypical_B",
    "B_unknown",
]
ISOTYPE_ORDER = ["IGHM", "IGHD", "IGHA", "IGHG", "IGHE"]
LIGHT_LOCUS_ORDER = ["IGK", "IGL"]

# Registry thresholds for feature-level modeling.
# Example: if a heavy-V family is non-zero in >= 20 default-included donors and
# its mean donor-level count is >= 2, we keep it for formal model screening.
MIN_NONZERO_DONORS_FOR_MODEL = 20
MIN_MEAN_COUNT_FOR_MODEL = 2.0
MIN_NONZERO_DONORS_FOR_EXACT_J = 15
MIN_MEAN_COUNT_FOR_EXACT_J = 1.5
TOP_N_HEAVY_V_FAMILY_FIG = 8
TOP_N_LIGHT_V_FAMILY_FIG = 8
TOP_N_J_GENE_FIG = 8

PRIMARY_CLONE_METRICS = [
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

BASE_DONOR_META = [
    "donor_id",
    "age_years",
    "age_group2",
    "age_group4",
    "sex",
    "self_reported_ethnicity",
    "Country",
    "likely_control",
    "aim3_v1_age_include_default",
    "aim3_v1_age_include_isotype_default",
    "aim3_v1_age_include_light_default",
    "aim3_v1_age_include_maturity_default",
    "aim3_v1_age_include_clone_bridge_default",
    "n_total_b_cells",
    "n_bcr_descriptive_b_cells",
    "n_repertoire_primary",
    "n_repertoire_strict",
    "n_isotype_primary",
    "n_isotype_strict",
    "n_heavy_v_usage_primary",
    "n_light_v_usage_primary",
    "n_light_chain_balance",
    "n_maturity_proxy",
    "n_clone_bridge",
    "n_clone_bridge_strict",
]

# =========================
# IO / LOGGING
# =========================
def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Script 17: Build donor-level BCR repertoire feature matrices for age analysis."
    )
    parser.add_argument("--audit-dir", type=Path, default=DEFAULT_AUDIT_DIR)
    parser.add_argument("--aim1-out-dir", type=Path, default=DEFAULT_AIM1_OUT_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--make-figures", action="store_true")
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


def write_json(obj: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_any_table(path_no_suffix: Path, columns: list[str] | None = None) -> pd.DataFrame:
    candidates = [
        path_no_suffix.with_suffix(".parquet"),
        path_no_suffix.with_suffix(".csv.gz"),
        path_no_suffix.with_suffix(".csv"),
    ]
    for path in candidates:
        if not path.exists():
            continue
        suffix = "".join(path.suffixes)
        if suffix.endswith(".parquet"):
            return pd.read_parquet(path, columns=columns)
        df = pd.read_csv(path, compression="gzip" if suffix.endswith(".csv.gz") else None)
        if columns is not None:
            keep = [c for c in columns if c in df.columns]
            return df[keep].copy()
        return df
    raise FileNotFoundError(f"Could not find table for base path: {path_no_suffix}")


# =========================
# HELPERS
# =========================
def normalize_string_series(s: pd.Series) -> pd.Series:
    return s.astype("string").str.strip()


def first_non_null(x: pd.Series) -> Any:
    x = x.dropna()
    return x.iloc[0] if not x.empty else pd.NA


def safe_fraction(numer: pd.Series | np.ndarray | float | int, denom: pd.Series | np.ndarray | float | int):
    numer_s = pd.to_numeric(pd.Series(numer), errors="coerce")
    denom_s = pd.to_numeric(pd.Series(denom), errors="coerce")
    out = numer_s / denom_s.replace(0, np.nan)
    return out.where(denom_s > 0, np.nan)


def set_orders(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "age_group2" in out.columns:
        out["age_group2"] = pd.Categorical(out["age_group2"], categories=AGE2_ORDER, ordered=True)
    if "age_group4" in out.columns:
        out["age_group4"] = pd.Categorical(out["age_group4"], categories=AGE4_ORDER, ordered=True)
    if "subtype" in out.columns:
        out["subtype"] = pd.Categorical(out["subtype"], categories=B_SUBTYPE_ORDER, ordered=True)
    return out


def entropy_from_counts(counts: Iterable[float]) -> float:
    arr = np.asarray([float(x) for x in counts if pd.notna(x) and float(x) > 0], dtype=float)
    if arr.size == 0:
        return np.nan
    probs = arr / arr.sum()
    return float(-(probs * np.log(probs)).sum())


def simpson_from_counts(counts: Iterable[float]) -> float:
    arr = np.asarray([float(x) for x in counts if pd.notna(x) and float(x) > 0], dtype=float)
    if arr.size == 0:
        return np.nan
    probs = arr / arr.sum()
    return float((probs ** 2).sum())


def inverse_simpson_from_counts(counts: Iterable[float]) -> float:
    s = simpson_from_counts(counts)
    if pd.isna(s) or s <= 0:
        return np.nan
    return float(1.0 / s)


def normalized_shannon_from_counts(counts: Iterable[float]) -> float:
    arr = np.asarray([float(x) for x in counts if pd.notna(x) and float(x) > 0], dtype=float)
    if arr.size == 0:
        return np.nan
    if arr.size == 1:
        return 0.0
    h = entropy_from_counts(arr)
    return float(h / math.log(arr.size)) if arr.size > 1 else np.nan


def pielou_evenness_from_counts(counts: Iterable[float]) -> float:
    return normalized_shannon_from_counts(counts)


def d50_from_counts(counts: Iterable[float]) -> float:
    arr = np.asarray(sorted([float(x) for x in counts if pd.notna(x) and float(x) > 0], reverse=True), dtype=float)
    if arr.size == 0:
        return np.nan
    total = arr.sum()
    cumulative = np.cumsum(arr)
    idx = np.searchsorted(cumulative, 0.5 * total, side="left")
    return float(idx + 1)


def choose_donor_meta_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in BASE_DONOR_META if c in df.columns]


def category_order_key(values: list[str], preferred_order: list[str] | None = None) -> list[str]:
    observed = [str(x) for x in values if pd.notna(x)]
    if preferred_order is None:
        return sorted(set(observed))
    preferred = [x for x in preferred_order if x in set(observed)]
    remaining = sorted(set(observed) - set(preferred))
    return preferred + remaining


def summarize_composition_row(counts: np.ndarray) -> tuple[float, float, float, int]:
    counts = np.asarray(counts, dtype=float)
    counts = counts[np.isfinite(counts)]
    h = entropy_from_counts(counts)
    s = simpson_from_counts(counts)
    inv = inverse_simpson_from_counts(counts)
    richness = int(np.sum(counts > 0))
    return h, s, inv, richness


def extract_top_features_from_registry(
    registry: pd.DataFrame,
    family: str,
    top_n: int,
    retain_only: bool = True,
) -> list[str]:
    sub = registry[registry["feature_family"] == family].copy()
    if retain_only and "retain_for_modeling_default" in sub.columns:
        sub = sub[sub["retain_for_modeling_default"].fillna(False)]
    if sub.empty:
        return []
    sub = sub.sort_values(["n_default_nonzero_donors", "mean_default_count", "feature_name"], ascending=[False, False, True])
    return sub["feature_name"].head(top_n).astype(str).tolist()


# =========================
# DATA LOADING
# =========================
def load_script16_backbone(audit_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    cell_cols = [
        "cell_id",
        "donor_id",
        "author_cell_type",
        "major_cell_type",
        "age_years",
        "age_group2",
        "age_group4",
        "sex",
        "self_reported_ethnicity",
        "Country",
        "is_b_cell",
        "any_bcr_metadata",
        "heavy_v_call",
        "heavy_d_call",
        "heavy_j_call",
        "heavy_c_call",
        "light_v_call",
        "light_j_call",
        "light_c_call",
        "heavy_v_family",
        "heavy_d_gene",
        "heavy_j_gene",
        "light_v_family",
        "light_j_gene",
        "heavy_isotype_family",
        "light_locus",
        "has_switch_annotation",
        "switched_flag",
        "unswitched_flag",
        "class_switch_state",
        "mu_freq",
        "clone_size",
        "clonality",
        "effective_clone_id",
        "effective_clone_id_valid",
        "effective_clone_id_mode",
        "clone_bridge_source",
        "paired_chain_flag",
        "usable_bcr_descriptive",
        "usable_repertoire_primary",
        "usable_repertoire_strict",
        "usable_for_isotype_primary",
        "usable_for_isotype_strict",
        "usable_for_heavy_v_usage_primary",
        "usable_for_light_v_usage_primary",
        "usable_for_light_chain_balance",
        "usable_for_maturity_proxy",
        "usable_for_clone_bridge",
        "usable_for_clone_bridge_strict",
    ]
    cell_qc = load_any_table(audit_dir / "bcr_age_cell_qc_table", columns=cell_cols)
    donor_master = load_any_table(audit_dir / "bcr_age_donor_master")
    donor_subtype_coverage = load_any_table(audit_dir / "bcr_age_donor_subtype_coverage")

    summary_path = audit_dir / "bcr_age_qc_summary.json"
    qc_summary: dict[str, Any] = {}
    if summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            qc_summary = json.load(f)

    for df in [cell_qc, donor_master, donor_subtype_coverage]:
        for col in [c for c in ["donor_id", "author_cell_type", "major_cell_type", "sex", "self_reported_ethnicity", "Country", "effective_clone_id", "effective_clone_id_mode", "clone_bridge_source", "heavy_v_family", "heavy_j_gene", "light_v_family", "light_j_gene", "heavy_isotype_family", "light_locus", "class_switch_state", "age_group2", "age_group4"] if c in df.columns]:
            df[col] = normalize_string_series(df[col])

    return set_orders(cell_qc), set_orders(donor_master), set_orders(donor_subtype_coverage), qc_summary


def load_aim1_donor_metrics(aim1_out_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    metrics_path = aim1_out_dir / "bcr_v1_donor_metrics_primary"
    summary_path = aim1_out_dir / "bcr_v1_primary_summary.json"
    info: dict[str, Any] = {"aim1_metrics_available": False}

    if not (metrics_path.with_suffix(".parquet").exists() or metrics_path.with_suffix(".csv.gz").exists() or metrics_path.with_suffix(".csv").exists()):
        return pd.DataFrame(), info

    aim1 = load_any_table(metrics_path)
    if "donor_id" not in aim1.columns:
        return pd.DataFrame(), info

    aim1["donor_id"] = normalize_string_series(aim1["donor_id"])
    keep = ["donor_id"] + [c for c in PRIMARY_CLONE_METRICS if c in aim1.columns]
    aim1 = aim1[keep].drop_duplicates("donor_id").copy()
    info["aim1_metrics_available"] = True
    info["aim1_metric_columns"] = [c for c in keep if c != "donor_id"]

    if summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            aim1_summary = json.load(f)
        info["aim1_analysis_clone_id_mode"] = aim1_summary.get("analysis_clone_id_mode")
        info["aim1_important_caveat"] = aim1_summary.get("important_caveat")
    return aim1, info


# =========================
# CELL FEATURE TABLE
# =========================
def build_cell_feature_table(cell_qc: pd.DataFrame) -> pd.DataFrame:
    keep_mask = cell_qc["is_b_cell"].fillna(False) & (
        cell_qc["any_bcr_metadata"].fillna(False)
        | cell_qc["usable_repertoire_primary"].fillna(False)
        | cell_qc["usable_for_isotype_primary"].fillna(False)
        | cell_qc["usable_for_light_v_usage_primary"].fillna(False)
        | cell_qc["usable_for_maturity_proxy"].fillna(False)
        | cell_qc["usable_for_clone_bridge"].fillna(False)
    )
    out = cell_qc.loc[keep_mask].copy()

    out["is_switched"] = out["switched_flag"].fillna(False)
    out["is_unswitched"] = out["unswitched_flag"].fillna(False)
    out["is_kappa"] = out["light_locus"].eq("IGK")
    out["is_lambda"] = out["light_locus"].eq("IGL")

    for iso in ISOTYPE_ORDER:
        out[f"isotype__{iso}"] = out["heavy_isotype_family"].eq(iso)

    return set_orders(out.reset_index(drop=True))


# =========================
# GENERIC COMPOSITION BUILDERS
# =========================
def build_composition_outputs(
    cell_df: pd.DataFrame,
    donor_master: pd.DataFrame,
    subset_col: str,
    category_col: str,
    feature_family: str,
    denominator_col: str,
    default_include_flag: str,
    preferred_order: list[str] | None = None,
    min_nonzero_donors: int = MIN_NONZERO_DONORS_FOR_MODEL,
    min_mean_count: float = MIN_MEAN_COUNT_FOR_MODEL,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    donors = donor_master[donor_master[denominator_col].fillna(0).gt(0)].copy()
    donor_meta_cols = choose_donor_meta_cols(donor_master)
    donor_meta = donors[donor_meta_cols].drop_duplicates("donor_id")

    sub = cell_df[cell_df[subset_col].fillna(False) & cell_df[category_col].notna()].copy()
    if sub.empty:
        long_out = donor_meta[["donor_id"]].copy()
        long_out["feature_family"] = feature_family
        wide_out = donor_meta.copy()
        registry = pd.DataFrame(columns=[
            "feature_family",
            "feature_name",
            "denominator_col",
            "n_total_eligible_donors",
            "n_default_eligible_donors",
            "n_total_nonzero_donors",
            "n_default_nonzero_donors",
            "mean_total_count",
            "mean_default_count",
            "mean_total_fraction",
            "mean_default_fraction",
            "retain_for_modeling_default",
        ])
        return long_out, wide_out, registry

    categories = category_order_key(sub[category_col].dropna().astype(str).tolist(), preferred_order)

    counts = (
        sub.groupby(["donor_id", category_col], observed=False)
        .size()
        .reset_index(name="n_cells")
        .rename(columns={category_col: "feature_name"})
    )
    counts["feature_name"] = counts["feature_name"].astype(str)

    skeleton = pd.MultiIndex.from_product(
        [donors["donor_id"].astype(str).tolist(), categories],
        names=["donor_id", "feature_name"],
    ).to_frame(index=False)
    long_out = skeleton.merge(counts, on=["donor_id", "feature_name"], how="left")
    long_out["n_cells"] = pd.to_numeric(long_out["n_cells"], errors="coerce").fillna(0).astype(int)
    long_out = long_out.merge(
        donor_meta,
        on="donor_id",
        how="left",
        validate="many_to_one",
    )
    long_out["denominator_cells"] = pd.to_numeric(long_out[denominator_col], errors="coerce")
    long_out["fraction"] = safe_fraction(long_out["n_cells"], long_out["denominator_cells"])
    long_out["feature_family"] = feature_family
    long_out = set_orders(long_out)

    wide_counts = long_out.pivot(index="donor_id", columns="feature_name", values="n_cells").fillna(0)
    wide_fracs = long_out.pivot(index="donor_id", columns="feature_name", values="fraction").fillna(0.0)
    wide_counts.columns = [f"count__{feature_family}__{c}" for c in wide_counts.columns]
    wide_fracs.columns = [f"frac__{feature_family}__{c}" for c in wide_fracs.columns]
    wide_out = donor_meta.set_index("donor_id").join(wide_counts, how="left").join(wide_fracs, how="left").reset_index()
    wide_out = set_orders(wide_out)

    # Registry
    default_mask = long_out[default_include_flag].fillna(False) if default_include_flag in long_out.columns else pd.Series(False, index=long_out.index)
    rows: list[dict[str, Any]] = []
    n_total_eligible = int(donors["donor_id"].nunique())
    n_default_eligible = int(donors[default_include_flag].fillna(False).sum()) if default_include_flag in donors.columns else 0
    for feat in categories:
        subf = long_out[long_out["feature_name"] == feat].copy()
        subf_default = subf[default_mask.loc[subf.index]] if len(subf) else subf.iloc[0:0].copy()
        n_total_nonzero = int(subf["n_cells"].gt(0).sum())
        n_default_nonzero = int(subf_default["n_cells"].gt(0).sum()) if len(subf_default) else 0
        mean_total_count = float(pd.to_numeric(subf["n_cells"], errors="coerce").mean()) if len(subf) else np.nan
        mean_default_count = float(pd.to_numeric(subf_default["n_cells"], errors="coerce").mean()) if len(subf_default) else np.nan
        mean_total_fraction = float(pd.to_numeric(subf["fraction"], errors="coerce").mean()) if len(subf) else np.nan
        mean_default_fraction = float(pd.to_numeric(subf_default["fraction"], errors="coerce").mean()) if len(subf_default) else np.nan
        retain = bool(
            (n_default_nonzero >= min_nonzero_donors) and
            (pd.notna(mean_default_count) and mean_default_count >= min_mean_count)
        )
        rows.append({
            "feature_family": feature_family,
            "feature_name": feat,
            "denominator_col": denominator_col,
            "n_total_eligible_donors": n_total_eligible,
            "n_default_eligible_donors": n_default_eligible,
            "n_total_nonzero_donors": n_total_nonzero,
            "n_default_nonzero_donors": n_default_nonzero,
            "mean_total_count": mean_total_count,
            "mean_default_count": mean_default_count,
            "mean_total_fraction": mean_total_fraction,
            "mean_default_fraction": mean_default_fraction,
            "retain_for_modeling_default": retain,
        })
    registry = pd.DataFrame(rows)
    return long_out.reset_index(drop=True), wide_out.reset_index(drop=True), registry


# =========================
# CLONE BRIDGE FEATURES
# =========================
def compute_local_clone_bridge_metrics(cell_df: pd.DataFrame) -> pd.DataFrame:
    sub = cell_df[
        cell_df["usable_for_clone_bridge"].fillna(False)
        & cell_df["effective_clone_id_valid"].fillna(False)
        & cell_df["effective_clone_id"].notna()
    ].copy()
    if sub.empty:
        cols = ["donor_id"] + [f"clone_bridge_{m}" for m in PRIMARY_CLONE_METRICS] + ["clone_bridge_metric_source", "clone_bridge_mode", "clone_bridge_source"]
        return pd.DataFrame(columns=cols)

    clone_sizes = (
        sub.groupby(["donor_id", "effective_clone_id"], observed=False)
        .size()
        .reset_index(name="clone_size_local")
    )

    rows: list[dict[str, Any]] = []
    for donor_id, g in clone_sizes.groupby("donor_id", observed=False):
        sizes = g["clone_size_local"].astype(float).sort_values(ascending=False).to_numpy()
        total_cells = float(sizes.sum())
        n_clones = int(len(sizes))
        shannon = entropy_from_counts(sizes)
        simpson = simpson_from_counts(sizes)
        inv_simpson = inverse_simpson_from_counts(sizes)
        normalized_shannon = normalized_shannon_from_counts(sizes)
        pielou = pielou_evenness_from_counts(sizes)
        top5 = float(sizes[:5].sum() / total_cells) if total_cells > 0 else np.nan
        max_clone = float(sizes[0] / total_cells) if total_cells > 0 and len(sizes) else np.nan
        expanded_ge2 = float(sizes[sizes >= 2].sum() / total_cells) if total_cells > 0 else np.nan
        expanded_ge5 = float(sizes[sizes >= 5].sum() / total_cells) if total_cells > 0 else np.nan
        singleton = float(sizes[sizes == 1].sum() / total_cells) if total_cells > 0 else np.nan
        d50 = d50_from_counts(sizes)
        rows.append({
            "donor_id": donor_id,
            "clone_bridge_n_analysis_cells": total_cells,
            "clone_bridge_n_analysis_clones": n_clones,
            "clone_bridge_clones_per_cell": float(n_clones / total_cells) if total_cells > 0 else np.nan,
            "clone_bridge_normalized_shannon": normalized_shannon,
            "clone_bridge_shannon": shannon,
            "clone_bridge_simpson": simpson,
            "clone_bridge_inverse_simpson": inv_simpson,
            "clone_bridge_pielou_evenness": pielou,
            "clone_bridge_max_clone_fraction": max_clone,
            "clone_bridge_top5_clone_fraction": top5,
            "clone_bridge_expanded_fraction_ge2": expanded_ge2,
            "clone_bridge_expanded_fraction_ge5": expanded_ge5,
            "clone_bridge_singleton_fraction": singleton,
            "clone_bridge_d50": d50,
            "clone_bridge_metric_source": "script17_local_recompute",
            "clone_bridge_mode": str(first_non_null(sub.loc[sub["donor_id"] == donor_id, "effective_clone_id_mode"])),
            "clone_bridge_source": str(first_non_null(sub.loc[sub["donor_id"] == donor_id, "clone_bridge_source"])),
        })
    return pd.DataFrame(rows)


def merge_aim1_clone_bridge(local_df: pd.DataFrame, aim1_df: pd.DataFrame) -> pd.DataFrame:
    if aim1_df.empty:
        return local_df.copy()

    out = local_df.merge(aim1_df, on="donor_id", how="outer", validate="one_to_one", suffixes=("", "__aim1_raw"))
    for metric in PRIMARY_CLONE_METRICS:
        final_col = f"clone_bridge_{metric}"
        local_col = final_col
        aim1_col = metric
        if aim1_col in out.columns:
            out[f"aim1_{metric}"] = pd.to_numeric(out[aim1_col], errors="coerce")
        if local_col in out.columns:
            out[f"local_{metric}"] = pd.to_numeric(out[local_col], errors="coerce")
        choose_aim1 = out.get(f"aim1_{metric}", pd.Series(np.nan, index=out.index)).notna()
        if local_col not in out.columns:
            out[local_col] = np.nan
        out[local_col] = np.where(
            choose_aim1,
            out.get(f"aim1_{metric}", pd.Series(np.nan, index=out.index)),
            out.get(local_col, pd.Series(np.nan, index=out.index)),
        )
    out["clone_bridge_metric_source"] = np.where(
        out[[f"aim1_{m}" for m in PRIMARY_CLONE_METRICS if f"aim1_{m}" in out.columns]].notna().any(axis=1),
        "aim1_script13_primary_preferred",
        out.get("clone_bridge_metric_source", pd.Series("script17_local_recompute", index=out.index)).fillna("script17_local_recompute"),
    )
    drop_raw = [c for c in PRIMARY_CLONE_METRICS if c in out.columns]
    out = out.drop(columns=drop_raw, errors="ignore")
    return out


# =========================
# DONOR FEATURE MATRIX
# =========================
def build_donor_feature_matrix(
    donor_master: pd.DataFrame,
    cell_feature_table: pd.DataFrame,
    isotype_wide: pd.DataFrame,
    heavy_v_wide: pd.DataFrame,
    heavy_j_wide: pd.DataFrame,
    light_v_wide: pd.DataFrame,
    light_j_wide: pd.DataFrame,
    clone_bridge_df: pd.DataFrame,
    donor_subtype_coverage: pd.DataFrame,
) -> pd.DataFrame:
    donor_meta_cols = choose_donor_meta_cols(donor_master)
    out = donor_master[donor_meta_cols].drop_duplicates("donor_id").copy()

    # Isotype-level summary features.
    for iso in ISOTYPE_ORDER:
        out[f"isotype_frac__{iso}"] = safe_fraction(out.get(f"n_{iso.lower()}"), out["n_isotype_primary"])
    out["isotype_switched_fraction"] = safe_fraction(out.get("n_switched_cells"), out.get("n_isotype_primary"))
    out["isotype_unswitched_fraction"] = safe_fraction(out.get("n_unswitched_cells"), out.get("n_isotype_primary"))
    out["light_kappa_fraction"] = safe_fraction(out.get("n_igk"), out.get("n_light_chain_balance"))
    out["light_lambda_fraction"] = safe_fraction(out.get("n_igl"), out.get("n_light_chain_balance"))
    out["light_kappa_lambda_log2_ratio"] = np.log2((pd.to_numeric(out.get("n_igk"), errors="coerce") + 0.5) / (pd.to_numeric(out.get("n_igl"), errors="coerce") + 0.5))
    out["maturity_mu_freq_median"] = pd.to_numeric(out.get("median_mu_freq"), errors="coerce")
    out["maturity_mu_freq_mean"] = pd.to_numeric(out.get("mean_mu_freq"), errors="coerce")

    # Richness / entropy summaries from wide matrices.
    def _add_matrix_summaries(wide_df: pd.DataFrame, prefix: str) -> None:
        nonlocal out
        if wide_df.empty:
            return
        feature_cols = [c for c in wide_df.columns if c.startswith("frac__")]
        if not feature_cols:
            return
        tmp = wide_df[["donor_id"] + feature_cols].copy()
        vals = tmp[feature_cols].to_numpy(dtype=float)
        summary_rows = []
        for donor_id, row in zip(tmp["donor_id"].astype(str), vals, strict=False):
            h, s, inv, richness = summarize_composition_row(row)
            summary_rows.append({
                "donor_id": donor_id,
                f"{prefix}_entropy": h,
                f"{prefix}_simpson": s,
                f"{prefix}_inverse_simpson": inv,
                f"{prefix}_richness": richness,
                f"{prefix}_dominant_fraction": float(np.nanmax(row)) if len(row) else np.nan,
            })
        out = out.merge(pd.DataFrame(summary_rows), on="donor_id", how="left", validate="one_to_one")

    _add_matrix_summaries(isotype_wide, "isotype")
    _add_matrix_summaries(heavy_v_wide, "heavy_v_family")
    _add_matrix_summaries(heavy_j_wide, "heavy_j")
    _add_matrix_summaries(light_v_wide, "light_v_family")
    _add_matrix_summaries(light_j_wide, "light_j")

    # Dominant isotype identity.
    if not isotype_wide.empty:
        frac_cols = [c for c in isotype_wide.columns if c.startswith("frac__isotype__")]
        if frac_cols:
            tmp = isotype_wide[["donor_id"] + frac_cols].copy()
            tmp["donor_id"] = tmp["donor_id"].astype("string")
            tmp = tmp.groupby("donor_id", as_index=False)[frac_cols].max()
            tmp_idx = tmp.set_index("donor_id")
            dominant_col = tmp_idx.idxmax(axis=1).replace({np.nan: pd.NA})
            dominant_col = dominant_col.str.replace("frac__isotype__", "", regex=False)
            dominant_val = tmp_idx.max(axis=1)
            dom_df = pd.DataFrame({
                "donor_id": pd.Index(tmp_idx.index.astype(str), name=None),
                "dominant_isotype": dominant_col.astype("string").reset_index(drop=True),
                "dominant_isotype_fraction": pd.to_numeric(dominant_val, errors="coerce").reset_index(drop=True),
            }).reset_index(drop=True)
            out = out.merge(dom_df, on="donor_id", how="left", validate="one_to_one")

    # Subtype-aware coverage summaries to support Script 20.
    if not donor_subtype_coverage.empty:
        subtype_cov = donor_subtype_coverage.copy()
        subtype_cov["donor_id"] = subtype_cov["donor_id"].astype("string")
        subtype_cov["subtype"] = subtype_cov["subtype"].astype("string")

        if {"n_repertoire_primary_cells", "n_repertoire_primary"}.issubset(subtype_cov.columns):
            subtype_cov = (
                subtype_cov.groupby(["donor_id", "subtype"], as_index=False)
                .agg(
                    n_repertoire_primary_cells=("n_repertoire_primary_cells", "sum"),
                    n_repertoire_primary=("n_repertoire_primary", "max"),
                )
            )
            subtype_cov["subtype_frac_within_repertoire_primary"] = safe_fraction(
                subtype_cov["n_repertoire_primary_cells"],
                subtype_cov["n_repertoire_primary"],
            )
        else:
            subtype_cov = (
                subtype_cov.groupby(["donor_id", "subtype"], as_index=False)["subtype_frac_within_repertoire_primary"]
                .mean()
            )

        subtype_wide = (
            subtype_cov.pivot_table(
                index="donor_id",
                columns="subtype",
                values="subtype_frac_within_repertoire_primary",
                aggfunc="max",
                fill_value=0.0,
            )
            .reset_index()
        )
        subtype_wide.columns = ["donor_id"] + [f"subtype_frac__{c}" for c in subtype_wide.columns[1:]]
        out = out.merge(subtype_wide, on="donor_id", how="left", validate="one_to_one")

    if not clone_bridge_df.empty:
        clone_bridge_df = clone_bridge_df.copy()
        if "donor_id" in clone_bridge_df.index.names:
            clone_bridge_df = clone_bridge_df.reset_index(drop=True)
        clone_bridge_df = clone_bridge_df.drop_duplicates(subset=["donor_id"], keep="first")
        out = out.merge(clone_bridge_df, on="donor_id", how="left", validate="one_to_one")

    return set_orders(out)


# =========================
# FIGURES
# =========================
def plot_group_mean_stacked(
    long_df: pd.DataFrame,
    group_col: str,
    feature_name_col: str,
    value_col: str,
    out_path: Path,
    title: str,
    feature_order: list[str] | None = None,
) -> None:
    if long_df.empty:
        return
    tmp = long_df.copy()
    tmp = tmp[tmp[group_col].notna()].copy()
    if tmp.empty:
        return
    summary = tmp.groupby([group_col, feature_name_col], observed=False)[value_col].mean().reset_index()
    pivot = summary.pivot(index=group_col, columns=feature_name_col, values=value_col).fillna(0.0)
    ordered_features = category_order_key(pivot.columns.astype(str).tolist(), feature_order)
    pivot = pivot.reindex(columns=ordered_features)
    pivot = pivot.reindex(AGE2_ORDER if set(AGE2_ORDER).intersection(set(pivot.index.astype(str))) else pivot.index)

    ax = pivot.plot(kind="bar", stacked=True, figsize=(8, 5))
    ax.set_ylabel("Mean donor fraction")
    ax.set_title(title)
    ax.legend(title="Feature", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_top_feature_group_means(
    long_df: pd.DataFrame,
    registry: pd.DataFrame,
    feature_family: str,
    out_path: Path,
    title: str,
    top_n: int,
) -> None:
    top_features = extract_top_features_from_registry(registry, family=feature_family, top_n=top_n)
    if not top_features:
        top_features = registry.loc[registry["feature_family"] == feature_family, "feature_name"].astype(str).head(top_n).tolist()
    tmp = long_df[long_df["feature_name"].astype(str).isin(top_features)].copy()
    if tmp.empty:
        return
    plot_group_mean_stacked(
        long_df=tmp,
        group_col="age_group2",
        feature_name_col="feature_name",
        value_col="fraction",
        out_path=out_path,
        title=title,
        feature_order=top_features,
    )


def plot_box_by_agegroup2(df: pd.DataFrame, value_col: str, out_path: Path, title: str, ylabel: str) -> None:
    if value_col not in df.columns:
        return
    tmp = df[df["age_group2"].notna() & pd.to_numeric(df[value_col], errors="coerce").notna()].copy()
    if tmp.empty:
        return
    vals = [pd.to_numeric(tmp.loc[tmp["age_group2"].astype(str) == grp, value_col], errors="coerce").dropna().to_numpy() for grp in AGE2_ORDER]
    if all(len(v) == 0 for v in vals):
        return
    plt.figure(figsize=(6, 4.5))
    plt.boxplot(vals, labels=AGE2_ORDER)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


# =========================
# MAIN
# =========================
def main() -> None:
    args = parse_args()
    setup_logging()

    out_dir = args.out_dir
    fig_dir = out_dir / "figures"

    logging.info("Starting Script 17: BCR age-associated repertoire feature engineering")
    logging.info("Audit directory: %s", args.audit_dir)
    logging.info("Aim 1 output directory (optional): %s", args.aim1_out_dir)
    logging.info("Output directory: %s", out_dir)

    cell_qc, donor_master, donor_subtype_coverage, qc_summary = load_script16_backbone(args.audit_dir)
    aim1_metrics, aim1_info = load_aim1_donor_metrics(args.aim1_out_dir)

    logging.info("Loaded Script 16 cell QC: %s rows", f"{len(cell_qc):,}")
    logging.info("Loaded donor master: %s donors", f"{donor_master['donor_id'].nunique():,}")
    logging.info("Aim 1 donor metrics available: %s", aim1_info.get("aim1_metrics_available", False))

    cell_feature_table = build_cell_feature_table(cell_qc)
    logging.info("Retained B-cell feature table: %s cells", f"{len(cell_feature_table):,}")

    isotype_long, isotype_wide, registry_isotype = build_composition_outputs(
        cell_df=cell_feature_table,
        donor_master=donor_master,
        subset_col="usable_for_isotype_primary",
        category_col="heavy_isotype_family",
        feature_family="isotype",
        denominator_col="n_isotype_primary",
        default_include_flag="aim3_v1_age_include_isotype_default",
        preferred_order=ISOTYPE_ORDER,
        min_nonzero_donors=MIN_NONZERO_DONORS_FOR_MODEL,
        min_mean_count=MIN_MEAN_COUNT_FOR_MODEL,
    )

    heavy_v_long, heavy_v_wide, registry_heavy_v = build_composition_outputs(
        cell_df=cell_feature_table,
        donor_master=donor_master,
        subset_col="usable_for_heavy_v_usage_primary",
        category_col="heavy_v_family",
        feature_family="heavy_v_family",
        denominator_col="n_heavy_v_usage_primary",
        default_include_flag="aim3_v1_age_include_default",
        preferred_order=None,
        min_nonzero_donors=MIN_NONZERO_DONORS_FOR_MODEL,
        min_mean_count=MIN_MEAN_COUNT_FOR_MODEL,
    )

    heavy_j_long, heavy_j_wide, registry_heavy_j = build_composition_outputs(
        cell_df=cell_feature_table,
        donor_master=donor_master,
        subset_col="usable_repertoire_primary",
        category_col="heavy_j_gene",
        feature_family="heavy_j_gene",
        denominator_col="n_repertoire_primary",
        default_include_flag="aim3_v1_age_include_default",
        preferred_order=None,
        min_nonzero_donors=MIN_NONZERO_DONORS_FOR_EXACT_J,
        min_mean_count=MIN_MEAN_COUNT_FOR_EXACT_J,
    )

    light_v_long, light_v_wide, registry_light_v = build_composition_outputs(
        cell_df=cell_feature_table,
        donor_master=donor_master,
        subset_col="usable_for_light_v_usage_primary",
        category_col="light_v_family",
        feature_family="light_v_family",
        denominator_col="n_light_v_usage_primary",
        default_include_flag="aim3_v1_age_include_light_default",
        preferred_order=None,
        min_nonzero_donors=MIN_NONZERO_DONORS_FOR_MODEL,
        min_mean_count=MIN_MEAN_COUNT_FOR_MODEL,
    )

    light_j_long, light_j_wide, registry_light_j = build_composition_outputs(
        cell_df=cell_feature_table,
        donor_master=donor_master,
        subset_col="usable_for_light_v_usage_primary",
        category_col="light_j_gene",
        feature_family="light_j_gene",
        denominator_col="n_light_v_usage_primary",
        default_include_flag="aim3_v1_age_include_light_default",
        preferred_order=None,
        min_nonzero_donors=MIN_NONZERO_DONORS_FOR_EXACT_J,
        min_mean_count=MIN_MEAN_COUNT_FOR_EXACT_J,
    )

    clone_bridge_local = compute_local_clone_bridge_metrics(cell_feature_table)
    clone_bridge_final = merge_aim1_clone_bridge(clone_bridge_local, aim1_metrics)

    donor_feature_matrix = build_donor_feature_matrix(
        donor_master=donor_master,
        cell_feature_table=cell_feature_table,
        isotype_wide=isotype_wide,
        heavy_v_wide=heavy_v_wide,
        heavy_j_wide=heavy_j_wide,
        light_v_wide=light_v_wide,
        light_j_wide=light_j_wide,
        clone_bridge_df=clone_bridge_final,
        donor_subtype_coverage=donor_subtype_coverage,
    )

    feature_registry = pd.concat(
        [registry_isotype, registry_heavy_v, registry_heavy_j, registry_light_v, registry_light_j],
        axis=0,
        ignore_index=True,
    )
    feature_registry = feature_registry.sort_values(["feature_family", "n_default_nonzero_donors", "mean_default_count", "feature_name"], ascending=[True, False, False, True]).reset_index(drop=True)

    model_feature_sets = {
        "analysis_input_mode": qc_summary.get("analysis_input_mode", "metadata_exposed_v1_mode"),
        "clone_bridge_mode": qc_summary.get("cell_summary", {}).get("clone_bridge_mode", qc_summary.get("clone_bridge_mode")),
        "isotype_retained_default": feature_registry.loc[(feature_registry["feature_family"] == "isotype") & feature_registry["retain_for_modeling_default"], "feature_name"].astype(str).tolist(),
        "heavy_v_family_retained_default": feature_registry.loc[(feature_registry["feature_family"] == "heavy_v_family") & feature_registry["retain_for_modeling_default"], "feature_name"].astype(str).tolist(),
        "heavy_j_gene_retained_default": feature_registry.loc[(feature_registry["feature_family"] == "heavy_j_gene") & feature_registry["retain_for_modeling_default"], "feature_name"].astype(str).tolist(),
        "light_v_family_retained_default": feature_registry.loc[(feature_registry["feature_family"] == "light_v_family") & feature_registry["retain_for_modeling_default"], "feature_name"].astype(str).tolist(),
        "light_j_gene_retained_default": feature_registry.loc[(feature_registry["feature_family"] == "light_j_gene") & feature_registry["retain_for_modeling_default"], "feature_name"].astype(str).tolist(),
        "clone_bridge_metrics": [f"clone_bridge_{m}" for m in PRIMARY_CLONE_METRICS],
        "donor_feature_matrix_priority_metrics": [
            "isotype_switched_fraction",
            "isotype_unswitched_fraction",
            "light_kappa_fraction",
            "light_lambda_fraction",
            "maturity_mu_freq_median",
            "clone_bridge_normalized_shannon",
            "clone_bridge_max_clone_fraction",
            "clone_bridge_expanded_fraction_ge2",
        ],
    }

    summary = {
        "analysis_input_mode": qc_summary.get("analysis_input_mode", "metadata_exposed_v1_mode"),
        "n_cell_qc_rows": int(len(cell_qc)),
        "n_cell_feature_rows": int(len(cell_feature_table)),
        "n_donors_total": int(donor_master["donor_id"].nunique()),
        "n_default_include_repertoire": int(donor_master.get("aim3_v1_age_include_default", pd.Series(False, index=donor_master.index)).fillna(False).sum()),
        "n_default_include_isotype": int(donor_master.get("aim3_v1_age_include_isotype_default", pd.Series(False, index=donor_master.index)).fillna(False).sum()),
        "n_default_include_light": int(donor_master.get("aim3_v1_age_include_light_default", pd.Series(False, index=donor_master.index)).fillna(False).sum()),
        "n_isotype_features_retained_default": int(sum(feature_registry.loc[feature_registry["feature_family"] == "isotype", "retain_for_modeling_default"].fillna(False))),
        "n_heavy_v_family_retained_default": int(sum(feature_registry.loc[feature_registry["feature_family"] == "heavy_v_family", "retain_for_modeling_default"].fillna(False))),
        "n_heavy_j_gene_retained_default": int(sum(feature_registry.loc[feature_registry["feature_family"] == "heavy_j_gene", "retain_for_modeling_default"].fillna(False))),
        "n_light_v_family_retained_default": int(sum(feature_registry.loc[feature_registry["feature_family"] == "light_v_family", "retain_for_modeling_default"].fillna(False))),
        "n_light_j_gene_retained_default": int(sum(feature_registry.loc[feature_registry["feature_family"] == "light_j_gene", "retain_for_modeling_default"].fillna(False))),
        "aim1_metrics_available": bool(aim1_info.get("aim1_metrics_available", False)),
        "clone_bridge_metric_source_counts": clone_bridge_final.get("clone_bridge_metric_source", pd.Series(dtype="string")).astype("string").value_counts(dropna=False).to_dict(),
        "outputs": {
            "cell_feature_table": "bcr_age_cell_feature_table",
            "donor_feature_matrix": "bcr_age_donor_feature_matrix",
            "feature_registry": "bcr_age_feature_registry",
            "isotype_long": "bcr_age_donor_isotype_matrix_long",
            "isotype_wide": "bcr_age_donor_isotype_fraction_wide",
            "heavy_v_long": "bcr_age_donor_heavy_vfamily_matrix_long",
            "heavy_v_wide": "bcr_age_donor_heavy_vfamily_fraction_wide",
            "heavy_j_long": "bcr_age_donor_heavy_j_matrix_long",
            "heavy_j_wide": "bcr_age_donor_heavy_j_fraction_wide",
            "light_v_long": "bcr_age_donor_light_vfamily_matrix_long",
            "light_v_wide": "bcr_age_donor_light_vfamily_fraction_wide",
            "light_j_long": "bcr_age_donor_light_j_matrix_long",
            "light_j_wide": "bcr_age_donor_light_j_fraction_wide",
            "clone_bridge_matrix": "bcr_age_donor_clone_bridge_matrix",
            "model_feature_sets_json": "bcr_age_model_feature_sets.json",
        },
        **aim1_info,
    }

    # Save outputs.
    save_table(cell_feature_table, out_dir / "bcr_age_cell_feature_table")
    save_table(donor_feature_matrix, out_dir / "bcr_age_donor_feature_matrix")
    save_table(feature_registry, out_dir / "bcr_age_feature_registry")

    save_table(isotype_long, out_dir / "bcr_age_donor_isotype_matrix_long")
    save_table(isotype_wide, out_dir / "bcr_age_donor_isotype_fraction_wide")
    save_table(heavy_v_long, out_dir / "bcr_age_donor_heavy_vfamily_matrix_long")
    save_table(heavy_v_wide, out_dir / "bcr_age_donor_heavy_vfamily_fraction_wide")
    save_table(heavy_j_long, out_dir / "bcr_age_donor_heavy_j_matrix_long")
    save_table(heavy_j_wide, out_dir / "bcr_age_donor_heavy_j_fraction_wide")
    save_table(light_v_long, out_dir / "bcr_age_donor_light_vfamily_matrix_long")
    save_table(light_v_wide, out_dir / "bcr_age_donor_light_vfamily_fraction_wide")
    save_table(light_j_long, out_dir / "bcr_age_donor_light_j_matrix_long")
    save_table(light_j_wide, out_dir / "bcr_age_donor_light_j_fraction_wide")
    save_table(clone_bridge_final, out_dir / "bcr_age_donor_clone_bridge_matrix")

    write_json(model_feature_sets, out_dir / "bcr_age_model_feature_sets.json")
    write_json(summary, out_dir / "bcr_age_feature_engineering_summary.json")

    if args.make_figures:
        plot_group_mean_stacked(
            long_df=isotype_long[isotype_long["aim3_v1_age_include_isotype_default"].fillna(False)].copy(),
            group_col="age_group2",
            feature_name_col="feature_name",
            value_col="fraction",
            out_path=fig_dir / "feat_isotype_composition_mean_by_agegroup2.png",
            title="Mean donor isotype composition by age group",
            feature_order=ISOTYPE_ORDER,
        )
        plot_top_feature_group_means(
            long_df=heavy_v_long[heavy_v_long["aim3_v1_age_include_default"].fillna(False)].copy(),
            registry=feature_registry,
            feature_family="heavy_v_family",
            out_path=fig_dir / "feat_top_heavy_vfamily_mean_by_agegroup2.png",
            title="Top heavy-V family usage by age group",
            top_n=TOP_N_HEAVY_V_FAMILY_FIG,
        )
        plot_top_feature_group_means(
            long_df=light_v_long[light_v_long["aim3_v1_age_include_light_default"].fillna(False)].copy(),
            registry=feature_registry,
            feature_family="light_v_family",
            out_path=fig_dir / "feat_top_light_vfamily_mean_by_agegroup2.png",
            title="Top light-V family usage by age group",
            top_n=TOP_N_LIGHT_V_FAMILY_FIG,
        )
        plot_top_feature_group_means(
            long_df=heavy_j_long[heavy_j_long["aim3_v1_age_include_default"].fillna(False)].copy(),
            registry=feature_registry,
            feature_family="heavy_j_gene",
            out_path=fig_dir / "feat_top_heavy_jgene_mean_by_agegroup2.png",
            title="Top heavy-J gene usage by age group",
            top_n=TOP_N_J_GENE_FIG,
        )
        plot_box_by_agegroup2(
            df=donor_feature_matrix[donor_feature_matrix["aim3_v1_age_include_isotype_default"].fillna(False)].copy(),
            value_col="isotype_switched_fraction",
            out_path=fig_dir / "feat_switched_fraction_by_agegroup2.png",
            title="Switched fraction by age group",
            ylabel="Switched fraction",
        )
        plot_box_by_agegroup2(
            df=donor_feature_matrix[donor_feature_matrix["aim3_v1_age_include_light_default"].fillna(False)].copy(),
            value_col="light_kappa_fraction",
            out_path=fig_dir / "feat_kappa_fraction_by_agegroup2.png",
            title="Kappa fraction by age group",
            ylabel="Kappa fraction",
        )
        plot_box_by_agegroup2(
            df=donor_feature_matrix[donor_feature_matrix["aim3_v1_age_include_clone_bridge_default"].fillna(False)].copy(),
            value_col="clone_bridge_normalized_shannon",
            out_path=fig_dir / "feat_clonebridge_normalized_shannon_by_agegroup2.png",
            title="Clone-bridge normalized Shannon by age group",
            ylabel="Normalized Shannon",
        )

    logging.info("Saved cell feature table, donor feature matrix, composition matrices, clone bridge matrix, registry, and manifests.")
    logging.info("Retained donor-level modeling features: isotype=%d, heavy_v_family=%d, heavy_j_gene=%d, light_v_family=%d, light_j_gene=%d",
                 summary["n_isotype_features_retained_default"],
                 summary["n_heavy_v_family_retained_default"],
                 summary["n_heavy_j_gene_retained_default"],
                 summary["n_light_v_family_retained_default"],
                 summary["n_light_j_gene_retained_default"])
    logging.info("Aim 1 clone metrics available: %s", summary["aim1_metrics_available"])


if __name__ == "__main__":
    main()