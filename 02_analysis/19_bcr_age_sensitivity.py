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

try:
    from scipy.spatial.distance import pdist, squareform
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
# CONFIG
# =========================
DEFAULT_IN_DIR = Path("/mnt/18T/chibao/atlas/data/08_phase2_bcell_aim3_bcr_age_repertoire")
DEFAULT_OUT_DIR = DEFAULT_IN_DIR

AGE2_ORDER = ["young_under50", "old_50plus"]
AGE4_ORDER = ["19_32", "33_40", "41_49", "50_77"]
EXTREME_BINS = ["19_32", "50_77"]
ISOTYPE_ORDER = ["IGHM", "IGHD", "IGHG", "IGHA", "IGHE"]
PRIMARY_CLONE_METRICS = [
    "normalized_shannon",
    "max_clone_fraction",
    "expanded_fraction_ge2",
]

STRICT_MIN_CELLS = 50
PRIMARY_GE50_MIN_CELLS = 50
DOWNSAMPLE_N = 30
DOWNSAMPLE_ITER = 100
MIN_DONORS_FOR_MODEL = 20
MIN_DONORS_PER_GROUP = 8
CLR_PSEUDOCOUNT = 0.5

SCALAR_MODEL_COLS = [
    "scenario", "feature_name", "feature_family", "age_lens", "transform",
    "coef", "se", "pvalue", "omnibus_pvalue", "fdr_bh", "direction",
    "model_status", "formula", "n_donors", "r2"
]

COMPOSITION_MODEL_COLS = [
    "scenario", "feature_name", "feature_family", "age_lens", "transform",
    "coef", "se", "pvalue", "omnibus_pvalue", "fdr_bh", "direction",
    "model_status", "formula", "n_donors", "mean_fraction_default"
]

GLOBAL_COLS = [
    "scenario", "feature_family", "age_lens", "distance_metric", "n_donors",
    "permanova_status", "permanova_pvalue", "permanova_stat", "permanova_r2",
    "permdisp_status", "permdisp_pvalue", "permdisp_stat"
]

STABILITY_COLS = [
    "feature_name", "feature_family", "age_lens", "primary_coef", "primary_fdr_bh",
    "primary_direction", "n_supportive_scenarios", "supportive_scenarios",
    "any_sensitivity_significant", "direction_consistent_all_estimable",
    "consensus_label"
]

# =========================
# LOGGING / IO
# =========================
def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Script 19: Sensitivity analyses for age-associated BCR repertoire remodeling."
    )
    parser.add_argument("--in-dir", type=Path, default=DEFAULT_IN_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--include-country-in-model", action="store_true")
    parser.add_argument("--downsample-n", type=int, default=DOWNSAMPLE_N)
    parser.add_argument("--downsample-iter", type=int, default=DOWNSAMPLE_ITER)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--make-figures", action="store_true")
    return parser.parse_args()


def load_any_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix in {".csv", ".gz"}:
        return pd.read_csv(path)
    if path.with_suffix(".parquet").exists():
        return pd.read_parquet(path.with_suffix(".parquet"))
    if path.with_suffix(".csv.gz").exists():
        return pd.read_csv(path.with_suffix(".csv.gz"))
    if path.with_suffix(".csv").exists():
        return pd.read_csv(path.with_suffix(".csv"))
    raise FileNotFoundError(f"Could not load table from {path}")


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


def ensure_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    numeric_cols = {
        "coef", "se", "pvalue", "omnibus_pvalue", "fdr_bh", "r2",
        "n_donors", "mean_fraction_default", "permanova_pvalue",
        "permanova_stat", "permanova_r2", "permdisp_pvalue", "permdisp_stat",
        "primary_coef", "primary_fdr_bh", "n_supportive_scenarios"
    }
    for col in columns:
        if col not in out.columns:
            out[col] = pd.Series(dtype="float64" if col in numeric_cols else "object")
    return out[columns]

# =========================
# HELPERS
# =========================
def set_orders(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "age_group2" in out.columns:
        out["age_group2"] = pd.Categorical(out["age_group2"], categories=AGE2_ORDER, ordered=True)
    if "age_group4" in out.columns:
        out["age_group4"] = pd.Categorical(out["age_group4"], categories=AGE4_ORDER, ordered=True)
    if "age_extreme" in out.columns:
        out["age_extreme"] = pd.Categorical(out["age_extreme"], categories=EXTREME_BINS, ordered=True)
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


def direction_label(x: float | None) -> str:
    if x is None or pd.isna(x):
        return "NA"
    if x > 0:
        return "higher"
    if x < 0:
        return "lower"
    return "no_change"


def bounded_logit(series: pd.Series, pseudo: float = 1e-3) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce").clip(0.0, 1.0)
    return np.log((s + pseudo) / (1.0 - s + pseudo))


def choose_covariates(df: pd.DataFrame, include_country: bool = False, exclude: set[str] | None = None) -> list[str]:
    exclude = exclude or set()
    covs: list[str] = []
    for col in ["sex", "self_reported_ethnicity"]:
        if col in exclude:
            continue
        if col in df.columns and df[col].astype("string").nunique(dropna=True) > 1:
            covs.append(f"C({col})")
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


def find_first_term(params_index: pd.Index, patterns: list[str]) -> str | None:
    for patt in patterns:
        hits = [x for x in params_index if patt in str(x)]
        if hits:
            return hits[0]
    return None


def infer_scalar_feature_family(feature_name: str) -> str:
    if feature_name.startswith("clone_bridge_"):
        return "clone_bridge"
    if feature_name.startswith("isotype_") or feature_name.startswith("dominant_isotype"):
        return "isotype_scalar"
    if feature_name.startswith("light_"):
        return "light_chain_balance"
    if feature_name.startswith("maturity_"):
        return "maturity_proxy"
    if feature_name.startswith("subtype_frac__"):
        return "subtype_bridge"
    return "scalar_other"


def safe_fraction(num: Any, den: Any) -> float:
    try:
        numf = float(num)
        denf = float(den)
        if denf <= 0 or pd.isna(numf) or pd.isna(denf):
            return np.nan
        return numf / denf
    except Exception:
        return np.nan


def entropy_from_counts(counts: Iterable[float]) -> float:
    arr = np.asarray([float(x) for x in counts if pd.notna(x) and float(x) > 0], dtype=float)
    if arr.size == 0:
        return np.nan
    p = arr / arr.sum()
    return float(-(p * np.log(p)).sum())


def simpson_from_counts(counts: Iterable[float]) -> float:
    arr = np.asarray([float(x) for x in counts if pd.notna(x) and float(x) > 0], dtype=float)
    if arr.size == 0:
        return np.nan
    p = arr / arr.sum()
    return float((p ** 2).sum())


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


def d50_from_counts(counts: Iterable[float]) -> float:
    arr = np.asarray(sorted([float(x) for x in counts if pd.notna(x) and float(x) > 0], reverse=True), dtype=float)
    if arr.size == 0:
        return np.nan
    total = arr.sum()
    cumulative = np.cumsum(arr)
    idx = np.searchsorted(cumulative, 0.5 * total, side="left")
    return float(idx + 1)


def clr_transform(comp: pd.DataFrame, pseudocount: float = CLR_PSEUDOCOUNT) -> pd.DataFrame:
    x = comp.astype(float).copy() + pseudocount
    x = x.div(x.sum(axis=1), axis=0)
    gm = np.exp(np.log(x).mean(axis=1))
    return np.log(x.div(gm, axis=0))


def _distance_matrix_euclidean(x: np.ndarray) -> np.ndarray:
    if not SCIPY_AVAILABLE:
        raise RuntimeError("scipy is required for the custom PERMANOVA / PERMDISP implementation")
    return squareform(pdist(x, metric="euclidean"))


def custom_permanova(dist_mat: np.ndarray, groups: np.ndarray, n_perm: int = 999, seed: int = 42) -> tuple[float, float, float]:
    groups = np.asarray(groups)
    n = dist_mat.shape[0]
    if n < 3:
        return np.nan, np.nan, np.nan
    a = -0.5 * (dist_mat ** 2)
    h = np.eye(n) - np.ones((n, n)) / n
    g = h @ a @ h

    def _ss_for_groups(labels: np.ndarray) -> tuple[float, float, float]:
        uniq = pd.Series(labels).dropna().unique().tolist()
        if len(uniq) < 2:
            return np.nan, np.nan, np.nan
        x = np.zeros((n, len(uniq)))
        for j, lev in enumerate(uniq):
            x[:, j] = (labels == lev).astype(float)
        hat = x @ np.linalg.pinv(x.T @ x) @ x.T
        ss_between = float(np.trace(hat @ g))
        ss_total = float(np.trace(g))
        ss_within = ss_total - ss_between
        return ss_between, ss_within, ss_total

    ss_b, ss_w, ss_t = _ss_for_groups(groups)
    uniq = pd.Series(groups).dropna().unique().tolist()
    if len(uniq) < 2 or pd.isna(ss_b):
        return np.nan, np.nan, np.nan
    df_b = len(uniq) - 1
    df_w = n - len(uniq)
    if df_w <= 0:
        return np.nan, np.nan, np.nan
    f_obs = (ss_b / df_b) / (ss_w / df_w) if ss_w > 0 else np.nan
    r2 = ss_b / ss_t if ss_t > 0 else np.nan

    rng = np.random.default_rng(seed)
    ge = 0
    valid_perm = 0
    for _ in range(int(n_perm)):
        perm = rng.permutation(groups)
        ss_b_p, ss_w_p, _ = _ss_for_groups(perm)
        if pd.isna(ss_b_p) or ss_w_p <= 0:
            continue
        f_perm = (ss_b_p / df_b) / (ss_w_p / df_w)
        valid_perm += 1
        if pd.notna(f_obs) and f_perm >= f_obs:
            ge += 1
    pval = (ge + 1) / (valid_perm + 1) if valid_perm >= 0 else np.nan
    return f_obs, pval, r2


def custom_permdisp(dist_mat: np.ndarray, groups: np.ndarray, n_perm: int = 999, seed: int = 42) -> tuple[float, float]:
    groups = np.asarray(groups)
    uniq = pd.Series(groups).dropna().unique().tolist()
    if len(uniq) < 2:
        return np.nan, np.nan

    dvals = []
    glabs = []
    for lev in uniq:
        idx = np.where(groups == lev)[0]
        if len(idx) < 2:
            continue
        sub = dist_mat[np.ix_(idx, idx)]
        centroid_dist = sub.mean(axis=1)
        dvals.extend(centroid_dist.tolist())
        glabs.extend([lev] * len(idx))
    dvals = np.asarray(dvals, dtype=float)
    glabs = np.asarray(glabs)
    uniq2 = pd.Series(glabs).dropna().unique().tolist()
    if len(uniq2) < 2 or len(dvals) == 0:
        return np.nan, np.nan

    overall = float(dvals.mean())
    ss_b = 0.0
    ss_w = 0.0
    for lev in uniq2:
        vals = dvals[glabs == lev]
        if len(vals) == 0:
            continue
        ss_b += len(vals) * (float(vals.mean()) - overall) ** 2
        ss_w += float(((vals - vals.mean()) ** 2).sum())
    df_b = len(uniq2) - 1
    df_w = len(dvals) - len(uniq2)
    if df_w <= 0:
        return np.nan, np.nan
    f_obs = (ss_b / df_b) / (ss_w / df_w) if ss_w > 0 else np.nan

    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(int(n_perm)):
        perm = rng.permutation(glabs)
        ss_b_p = 0.0
        ss_w_p = 0.0
        overall_p = float(dvals.mean())
        for lev in uniq2:
            vals = dvals[perm == lev]
            if len(vals) == 0:
                continue
            ss_b_p += len(vals) * (float(vals.mean()) - overall_p) ** 2
            ss_w_p += float(((vals - vals.mean()) ** 2).sum())
        if ss_w_p <= 0:
            continue
        f_perm = (ss_b_p / df_b) / (ss_w_p / df_w)
        if pd.notna(f_obs) and f_perm >= f_obs:
            ge += 1
    pval = (ge + 1) / (n_perm + 1)
    return f_obs, pval

# =========================
# LOADING
# =========================
def load_inputs(in_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any], pd.DataFrame]:
    donor_feature_matrix = load_any_table(in_dir / "bcr_age_donor_feature_matrix")
    cell_feature_table = load_any_table(in_dir / "bcr_age_cell_feature_table")
    feature_registry = load_any_table(in_dir / "bcr_age_feature_registry")
    primary_evidence = load_any_table(in_dir / "bcr_age_primary_evidence_summary")

    feature_set_path = in_dir / "bcr_age_model_feature_sets.json"
    model_feature_sets: dict[str, Any] = {}
    if feature_set_path.exists():
        with open(feature_set_path, "r", encoding="utf-8") as f:
            model_feature_sets = json.load(f)

    for df in [donor_feature_matrix, cell_feature_table, feature_registry, primary_evidence]:
        for col in [c for c in ["donor_id", "sex", "self_reported_ethnicity", "Country", "author_cell_type", "age_group2", "age_group4", "age_extreme", "heavy_isotype_family", "heavy_v_family", "heavy_j_gene", "light_v_family", "light_j_gene", "light_locus", "effective_clone_id"] if c in df.columns]:
            df[col] = df[col].astype("string").str.strip()

    donor_feature_matrix = set_orders(donor_feature_matrix)
    cell_feature_table = set_orders(cell_feature_table)
    return donor_feature_matrix, cell_feature_table, feature_registry, model_feature_sets, primary_evidence

# =========================
# PRIMARY FILTERED SCENARIO
# =========================
def build_primary_ge50_donor_matrix(donor_df: pd.DataFrame) -> pd.DataFrame:
    out = donor_df.copy()
    out["scenario"] = "primary_threshold_ge50"
    if "n_repertoire_primary" in out.columns:
        out["scenario_include_repertoire"] = pd.to_numeric(out["n_repertoire_primary"], errors="coerce").ge(PRIMARY_GE50_MIN_CELLS)
    else:
        out["scenario_include_repertoire"] = False
    if "n_isotype_primary" in out.columns:
        out["scenario_include_isotype"] = pd.to_numeric(out["n_isotype_primary"], errors="coerce").ge(PRIMARY_GE50_MIN_CELLS)
    else:
        out["scenario_include_isotype"] = False
    if "n_light_v_usage_primary" in out.columns:
        out["scenario_include_light"] = pd.to_numeric(out["n_light_v_usage_primary"], errors="coerce").ge(PRIMARY_GE50_MIN_CELLS)
    else:
        out["scenario_include_light"] = False
    return out

# =========================
# STRICT / DOWNSAMPLED FEATURE AGGREGATION
# =========================
def _clone_metrics_from_sample(sample_df: pd.DataFrame) -> dict[str, float]:
    sub = sample_df[
        sample_df["effective_clone_id"].notna()
        & sample_df.get("effective_clone_id_valid", pd.Series(True, index=sample_df.index)).fillna(False)
    ].copy()
    if sub.empty:
        return {f"clone_bridge_{m}": np.nan for m in [
            "n_analysis_cells", "n_analysis_clones", "clones_per_cell", "normalized_shannon",
            "max_clone_fraction", "expanded_fraction_ge2", "expanded_fraction_ge5",
            "singleton_fraction", "top5_clone_fraction", "d50"
        ]}
    counts = sub.groupby("effective_clone_id", observed=False).size().astype(float).sort_values(ascending=False).to_numpy()
    total = float(counts.sum())
    return {
        "clone_bridge_n_analysis_cells": total,
        "clone_bridge_n_analysis_clones": float(len(counts)),
        "clone_bridge_clones_per_cell": float(len(counts) / total) if total > 0 else np.nan,
        "clone_bridge_normalized_shannon": normalized_shannon_from_counts(counts),
        "clone_bridge_max_clone_fraction": float(counts[0] / total) if total > 0 else np.nan,
        "clone_bridge_expanded_fraction_ge2": float(counts[counts >= 2].sum() / total) if total > 0 else np.nan,
        "clone_bridge_expanded_fraction_ge5": float(counts[counts >= 5].sum() / total) if total > 0 else np.nan,
        "clone_bridge_singleton_fraction": float(counts[counts == 1].sum() / total) if total > 0 else np.nan,
        "clone_bridge_top5_clone_fraction": float(counts[:5].sum() / total) if total > 0 else np.nan,
        "clone_bridge_d50": d50_from_counts(counts),
    }


def _composition_to_long(wide_df: pd.DataFrame, family: str, feature_cols: list[str], fraction_prefix: str) -> pd.DataFrame:
    rows = []
    for feat in feature_cols:
        if feat not in wide_df.columns:
            continue
        label = feat.replace(fraction_prefix, "")
        tmp = wide_df[["donor_id", feat, "age_years", "age_group2", "age_group4", "age_extreme", "sex", "self_reported_ethnicity", "Country"]].copy()
        tmp = tmp.rename(columns={feat: "fraction"})
        tmp["feature_name"] = label
        tmp["feature_family"] = family
        rows.append(tmp)
    if not rows:
        return pd.DataFrame(columns=["donor_id", "feature_name", "feature_family", "fraction"])
    out = pd.concat(rows, axis=0, ignore_index=True)
    return set_orders(out)


def build_recomputed_scenario(
    donor_meta: pd.DataFrame,
    cell_df: pd.DataFrame,
    scenario: str,
    mode: str,
    downsample_n: int,
    downsample_iter: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], pd.DataFrame]:
    """
    Returns:
        donor_df_sensitivity,
        composition_long_by_family,
        scenario_summary_df
    """
    rng = np.random.default_rng(seed)
    donors = donor_meta.copy()

    if mode == "strict":
        rep_flag = "usable_repertoire_strict"
        iso_flag = "usable_for_isotype_strict" if "usable_for_isotype_strict" in cell_df.columns else "usable_for_isotype_primary"
        clone_flag = "usable_for_clone_bridge_strict" if "usable_for_clone_bridge_strict" in cell_df.columns else "usable_for_clone_bridge"
        light_flag = "usable_for_light_v_usage_primary"
        min_n = STRICT_MIN_CELLS
    elif mode == "downsample":
        rep_flag = "usable_repertoire_primary"
        iso_flag = "usable_for_isotype_primary"
        clone_flag = "usable_for_clone_bridge"
        light_flag = "usable_for_light_v_usage_primary"
        min_n = downsample_n
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    rep_cells = cell_df[cell_df[rep_flag].fillna(False)].copy()
    iso_cells = cell_df[cell_df[iso_flag].fillna(False)].copy()
    light_cells = cell_df[cell_df[light_flag].fillna(False)].copy()
    clone_cells = cell_df[cell_df[clone_flag].fillna(False)].copy()

    donor_rows: list[dict[str, Any]] = []
    iso_comp_rows: list[dict[str, Any]] = []
    hv_comp_rows: list[dict[str, Any]] = []
    hj_comp_rows: list[dict[str, Any]] = []
    lv_comp_rows: list[dict[str, Any]] = []
    lj_comp_rows: list[dict[str, Any]] = []

    for _, drow in donors.iterrows():
        donor_id = str(drow["donor_id"])
        rep_sub = rep_cells[rep_cells["donor_id"].astype(str) == donor_id].copy()
        iso_sub = iso_cells[iso_cells["donor_id"].astype(str) == donor_id].copy()
        light_sub = light_cells[light_cells["donor_id"].astype(str) == donor_id].copy()
        clone_sub = clone_cells[clone_cells["donor_id"].astype(str) == donor_id].copy()

        row = drow.to_dict()
        row["scenario"] = scenario
        row["n_repertoire_scenario"] = len(rep_sub)
        row["n_isotype_scenario"] = len(iso_sub)
        row["n_light_scenario"] = len(light_sub)
        row["n_clone_scenario"] = len(clone_sub)
        row["scenario_include_repertoire"] = len(rep_sub) >= min_n
        row["scenario_include_isotype"] = len(iso_sub) >= min_n
        row["scenario_include_light"] = len(light_sub) >= min_n

        if mode == "strict":
            rep_work = rep_sub
            iso_work = iso_sub
            light_work = light_sub
            clone_work = clone_sub
            n_iter_eff = 1
        else:
            n_iter_eff = int(downsample_iter)

        scalar_rows = []
        iso_iter_rows = []
        hv_iter_rows = []
        hj_iter_rows = []
        lv_iter_rows = []
        lj_iter_rows = []

        if mode == "strict":
            # scalar from strict/full sets
            rr = {
                "isotype_switched_fraction": safe_fraction(iso_work["switched_flag"].fillna(False).sum(), len(iso_work)),
                "isotype_unswitched_fraction": safe_fraction(iso_work["unswitched_flag"].fillna(False).sum(), len(iso_work)),
                "light_kappa_fraction": safe_fraction(light_work["light_locus"].eq("IGK").sum(), len(light_work)),
                "light_lambda_fraction": safe_fraction(light_work["light_locus"].eq("IGL").sum(), len(light_work)),
                "light_kappa_lambda_log2_ratio": np.log2((light_work["light_locus"].eq("IGK").sum() + 0.5) / (light_work["light_locus"].eq("IGL").sum() + 0.5)) if len(light_work) > 0 else np.nan,
                "maturity_mu_freq_median": pd.to_numeric(rep_work.get("mu_freq"), errors="coerce").median() if len(rep_work) else np.nan,
                "maturity_mu_freq_mean": pd.to_numeric(rep_work.get("mu_freq"), errors="coerce").mean() if len(rep_work) else np.nan,
            }
            rr.update(_clone_metrics_from_sample(clone_work))
            scalar_rows.append(rr)

            for family_name, subdf, catcol, sink in [
                ("isotype", iso_work, "heavy_isotype_family", iso_iter_rows),
                ("heavy_v_family", rep_work, "heavy_v_family", hv_iter_rows),
                ("heavy_j_gene", rep_work, "heavy_j_gene", hj_iter_rows),
                ("light_v_family", light_work, "light_v_family", lv_iter_rows),
                ("light_j_gene", light_work, "light_j_gene", lj_iter_rows),
            ]:
                if len(subdf):
                    counts = subdf[catcol].astype("string").dropna().value_counts()
                    total = counts.sum()
                    for feat, cnt in counts.items():
                        sink.append({"feature_name": str(feat), "fraction": float(cnt / total) if total > 0 else np.nan})
        else:
            # repeated downsampling
            for i in range(n_iter_eff):
                iso_work = iso_sub.sample(n=downsample_n, replace=False, random_state=int(rng.integers(0, 2**31-1))) if len(iso_sub) >= downsample_n else iso_sub.iloc[0:0].copy()
                rep_work = rep_sub.sample(n=downsample_n, replace=False, random_state=int(rng.integers(0, 2**31-1))) if len(rep_sub) >= downsample_n else rep_sub.iloc[0:0].copy()
                light_work = light_sub.sample(n=downsample_n, replace=False, random_state=int(rng.integers(0, 2**31-1))) if len(light_sub) >= downsample_n else light_sub.iloc[0:0].copy()
                clone_work = clone_sub.sample(n=downsample_n, replace=False, random_state=int(rng.integers(0, 2**31-1))) if len(clone_sub) >= downsample_n else clone_sub.iloc[0:0].copy()
                rr = {
                    "isotype_switched_fraction": safe_fraction(iso_work["switched_flag"].fillna(False).sum(), len(iso_work)),
                    "isotype_unswitched_fraction": safe_fraction(iso_work["unswitched_flag"].fillna(False).sum(), len(iso_work)),
                    "light_kappa_fraction": safe_fraction(light_work["light_locus"].eq("IGK").sum(), len(light_work)),
                    "light_lambda_fraction": safe_fraction(light_work["light_locus"].eq("IGL").sum(), len(light_work)),
                    "light_kappa_lambda_log2_ratio": np.log2((light_work["light_locus"].eq("IGK").sum() + 0.5) / (light_work["light_locus"].eq("IGL").sum() + 0.5)) if len(light_work) > 0 else np.nan,
                    "maturity_mu_freq_median": pd.to_numeric(rep_work.get("mu_freq"), errors="coerce").median() if len(rep_work) else np.nan,
                    "maturity_mu_freq_mean": pd.to_numeric(rep_work.get("mu_freq"), errors="coerce").mean() if len(rep_work) else np.nan,
                }
                rr.update(_clone_metrics_from_sample(clone_work))
                scalar_rows.append(rr)
                for subdf, catcol, sink in [
                    (iso_work, "heavy_isotype_family", iso_iter_rows),
                    (rep_work, "heavy_v_family", hv_iter_rows),
                    (rep_work, "heavy_j_gene", hj_iter_rows),
                    (light_work, "light_v_family", lv_iter_rows),
                    (light_work, "light_j_gene", lj_iter_rows),
                ]:
                    if len(subdf):
                        counts = subdf[catcol].astype("string").dropna().value_counts()
                        total = counts.sum()
                        for feat, cnt in counts.items():
                            sink.append({"feature_name": str(feat), "fraction": float(cnt / total) if total > 0 else np.nan})

        if scalar_rows:
            s_df = pd.DataFrame(scalar_rows)
            for col in s_df.columns:
                row[col] = pd.to_numeric(s_df[col], errors="coerce").mean()

        for sink_name, sink_rows, out_rows in [
            ("isotype", iso_iter_rows, iso_comp_rows),
            ("heavy_v_family", hv_iter_rows, hv_comp_rows),
            ("heavy_j_gene", hj_iter_rows, hj_comp_rows),
            ("light_v_family", lv_iter_rows, lv_comp_rows),
            ("light_j_gene", lj_iter_rows, lj_comp_rows),
        ]:
            if sink_rows:
                tmp = pd.DataFrame(sink_rows).groupby("feature_name", observed=False)["fraction"].mean().reset_index()
                for _, tr in tmp.iterrows():
                    out_rows.append({
                        "donor_id": donor_id,
                        "feature_name": str(tr["feature_name"]),
                        "fraction": float(tr["fraction"]),
                        "feature_family": sink_name,
                        "age_years": drow.get("age_years"),
                        "age_group2": drow.get("age_group2"),
                        "age_group4": drow.get("age_group4"),
                        "age_extreme": drow.get("age_extreme"),
                        "sex": drow.get("sex"),
                        "self_reported_ethnicity": drow.get("self_reported_ethnicity"),
                        "Country": drow.get("Country"),
                    })

        donor_rows.append(row)

    donor_df = set_orders(pd.DataFrame(donor_rows))
    comp = {
        "isotype": set_orders(pd.DataFrame(iso_comp_rows)),
        "heavy_v_family": set_orders(pd.DataFrame(hv_comp_rows)),
        "heavy_j_gene": set_orders(pd.DataFrame(hj_comp_rows)),
        "light_v_family": set_orders(pd.DataFrame(lv_comp_rows)),
        "light_j_gene": set_orders(pd.DataFrame(lj_comp_rows)),
    }
    summary = pd.DataFrame([{
        "scenario": scenario,
        "mode": mode,
        "n_donors_total": int(donor_df["donor_id"].nunique()) if not donor_df.empty else 0,
        "n_repertoire_ge_threshold": int(donor_df["scenario_include_repertoire"].fillna(False).sum()) if "scenario_include_repertoire" in donor_df.columns else 0,
        "n_isotype_ge_threshold": int(donor_df["scenario_include_isotype"].fillna(False).sum()) if "scenario_include_isotype" in donor_df.columns else 0,
        "n_light_ge_threshold": int(donor_df["scenario_include_light"].fillna(False).sum()) if "scenario_include_light" in donor_df.columns else 0,
        "threshold_or_downsample_n": int(min_n),
        "downsample_iter": int(n_iter_eff),
    }])
    return donor_df, comp, summary

# =========================
# MODELING
# =========================
def fit_scalar_models_for_scenario(
    donor_df: pd.DataFrame,
    scenario: str,
    feature_names: list[str],
    include_country: bool,
    subtype_adjusted: bool = False,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    subtype_covs = []
    if subtype_adjusted:
        subtype_covs = [c for c in donor_df.columns if c.startswith("subtype_frac__")]
        subtype_covs = [c for c in subtype_covs if pd.to_numeric(donor_df[c], errors="coerce").notna().sum() >= MIN_DONORS_FOR_MODEL]
        subtype_covs = subtype_covs[:4]

    for feat in feature_names:
        if feat not in donor_df.columns:
            continue
        sub = donor_df[["donor_id", "age_years", "age_group2", "age_group4", "age_extreme", "sex", "self_reported_ethnicity", "Country", feat] + subtype_covs].copy()
        sub = sub[pd.to_numeric(sub[feat], errors="coerce").notna()].copy()
        if len(sub) < MIN_DONORS_FOR_MODEL:
            continue

        feature_family = infer_scalar_feature_family(feat)
        transform = "identity"
        if any(key in feat for key in ["fraction", "simpson", "shannon", "evenness"]) or feat.startswith("isotype_frac__"):
            sub["y"] = bounded_logit(sub[feat])
            transform = "bounded_logit"
        else:
            sub["y"] = pd.to_numeric(sub[feat], errors="coerce")
        sub = sub[sub["y"].notna()].copy()
        if len(sub) < MIN_DONORS_FOR_MODEL:
            continue

        common_covs = choose_covariates(sub, include_country=include_country)
        if subtype_adjusted:
            common_covs += subtype_covs

        # binary
        if sub["age_group2"].notna().sum() >= MIN_DONORS_FOR_MODEL:
            grp_counts = sub.groupby("age_group2", observed=False)["donor_id"].nunique()
            if all(int(grp_counts.get(g, 0)) >= MIN_DONORS_PER_GROUP for g in AGE2_ORDER):
                rhs = ["C(age_group2)"] + common_covs
                formula = "y ~ " + " + ".join(rhs)
                reduced = "y ~ " + " + ".join(common_covs) if common_covs else "y ~ 1"
                try:
                    fit = smf.ols(formula=formula, data=sub).fit(cov_type="HC3")
                    term = find_first_term(fit.params.index, ["old_50plus"])
                    coef = float(fit.params.get(term, np.nan)) if term else np.nan
                    se = float(fit.bse.get(term, np.nan)) if term else np.nan
                    pval = float(fit.pvalues.get(term, np.nan)) if term else np.nan
                    omni = compare_models_pvalue(formula, reduced, sub)
                    rows.append({
                        "scenario": scenario,
                        "feature_name": feat,
                        "feature_family": feature_family,
                        "age_lens": "binary_age_group2",
                        "transform": transform,
                        "coef": coef,
                        "se": se,
                        "pvalue": pval,
                        "omnibus_pvalue": omni,
                        "direction": direction_label(coef),
                        "model_status": "ok",
                        "formula": formula,
                        "n_donors": int(sub["donor_id"].nunique()),
                        "r2": float(getattr(fit, "rsquared", np.nan)),
                    })
                except Exception as e:
                    rows.append({"scenario": scenario, "feature_name": feat, "feature_family": feature_family, "age_lens": "binary_age_group2", "transform": transform, "model_status": f"model_failed:{type(e).__name__}"})

        # continuous
        if sub["age_years"].notna().sum() >= MIN_DONORS_FOR_MODEL:
            rhs = ["age_years"] + common_covs
            formula = "y ~ " + " + ".join(rhs)
            reduced = "y ~ " + " + ".join(common_covs) if common_covs else "y ~ 1"
            try:
                fit = smf.ols(formula=formula, data=sub).fit(cov_type="HC3")
                coef = float(fit.params.get("age_years", np.nan))
                se = float(fit.bse.get("age_years", np.nan))
                pval = float(fit.pvalues.get("age_years", np.nan))
                omni = compare_models_pvalue(formula, reduced, sub)
                rows.append({
                    "scenario": scenario,
                    "feature_name": feat,
                    "feature_family": feature_family,
                    "age_lens": "continuous_age_years",
                    "transform": transform,
                    "coef": coef,
                    "se": se,
                    "pvalue": pval,
                    "omnibus_pvalue": omni,
                    "direction": direction_label(coef),
                    "model_status": "ok",
                    "formula": formula,
                    "n_donors": int(sub["donor_id"].nunique()),
                    "r2": float(getattr(fit, "rsquared", np.nan)),
                })
            except Exception as e:
                rows.append({"scenario": scenario, "feature_name": feat, "feature_family": feature_family, "age_lens": "continuous_age_years", "transform": transform, "model_status": f"model_failed:{type(e).__name__}"})

    out = pd.DataFrame(rows)
    if out.empty:
        return ensure_columns(pd.DataFrame(), SCALAR_MODEL_COLS)
    out = ensure_columns(out, SCALAR_MODEL_COLS)
    out["pvalue"] = pd.to_numeric(out["pvalue"], errors="coerce")
    out["fdr_bh"] = np.nan
    for age_lens in out["age_lens"].dropna().unique().tolist():
        mask = out["age_lens"].eq(age_lens) & out["pvalue"].notna()
        out.loc[mask, "fdr_bh"] = benjamini_hochberg(out.loc[mask, "pvalue"])
    return ensure_columns(out, SCALAR_MODEL_COLS)


def fit_composition_models_for_scenario(
    comp_long: pd.DataFrame,
    scenario: str,
    include_country: bool,
    subtype_covariates: list[str] | None = None,
) -> pd.DataFrame:
    if comp_long.empty:
        return ensure_columns(pd.DataFrame(), COMPOSITION_MODEL_COLS)
    rows: list[dict[str, Any]] = []
    subtype_covariates = subtype_covariates or []
    for (family, feat), sub in comp_long.groupby(["feature_family", "feature_name"], observed=False):
        sub = sub.copy()
        sub["y"] = bounded_logit(sub["fraction"])
        sub = sub[sub["y"].notna()].copy()
        if len(sub) < MIN_DONORS_FOR_MODEL:
            continue
        common_covs = choose_covariates(sub, include_country=include_country) + subtype_covariates

        grp_counts = sub.groupby("age_group2", observed=False)["donor_id"].nunique()
        if all(int(grp_counts.get(g, 0)) >= MIN_DONORS_PER_GROUP for g in AGE2_ORDER):
            rhs = ["C(age_group2)"] + common_covs
            formula = "y ~ " + " + ".join(rhs)
            reduced = "y ~ " + " + ".join(common_covs) if common_covs else "y ~ 1"
            try:
                fit = smf.ols(formula=formula, data=sub).fit(cov_type="HC3")
                term = find_first_term(fit.params.index, ["old_50plus"])
                coef = float(fit.params.get(term, np.nan)) if term else np.nan
                se = float(fit.bse.get(term, np.nan)) if term else np.nan
                pval = float(fit.pvalues.get(term, np.nan)) if term else np.nan
                omni = compare_models_pvalue(formula, reduced, sub)
                rows.append({
                    "scenario": scenario,
                    "feature_name": feat,
                    "feature_family": family,
                    "age_lens": "binary_age_group2",
                    "transform": "bounded_logit",
                    "coef": coef,
                    "se": se,
                    "pvalue": pval,
                    "omnibus_pvalue": omni,
                    "direction": direction_label(coef),
                    "model_status": "ok",
                    "formula": formula,
                    "n_donors": int(sub["donor_id"].nunique()),
                    "mean_fraction_default": float(pd.to_numeric(sub["fraction"], errors="coerce").mean()),
                })
            except Exception as e:
                rows.append({"scenario": scenario, "feature_name": feat, "feature_family": family, "age_lens": "binary_age_group2", "transform": "bounded_logit", "model_status": f"model_failed:{type(e).__name__}"})

        if sub["age_years"].notna().sum() >= MIN_DONORS_FOR_MODEL:
            rhs = ["age_years"] + common_covs
            formula = "y ~ " + " + ".join(rhs)
            reduced = "y ~ " + " + ".join(common_covs) if common_covs else "y ~ 1"
            try:
                fit = smf.ols(formula=formula, data=sub).fit(cov_type="HC3")
                coef = float(fit.params.get("age_years", np.nan))
                se = float(fit.bse.get("age_years", np.nan))
                pval = float(fit.pvalues.get("age_years", np.nan))
                omni = compare_models_pvalue(formula, reduced, sub)
                rows.append({
                    "scenario": scenario,
                    "feature_name": feat,
                    "feature_family": family,
                    "age_lens": "continuous_age_years",
                    "transform": "bounded_logit",
                    "coef": coef,
                    "se": se,
                    "pvalue": pval,
                    "omnibus_pvalue": omni,
                    "direction": direction_label(coef),
                    "model_status": "ok",
                    "formula": formula,
                    "n_donors": int(sub["donor_id"].nunique()),
                    "mean_fraction_default": float(pd.to_numeric(sub["fraction"], errors="coerce").mean()),
                })
            except Exception as e:
                rows.append({"scenario": scenario, "feature_name": feat, "feature_family": family, "age_lens": "continuous_age_years", "transform": "bounded_logit", "model_status": f"model_failed:{type(e).__name__}"})

    out = pd.DataFrame(rows)
    if out.empty:
        return ensure_columns(pd.DataFrame(), COMPOSITION_MODEL_COLS)
    out = ensure_columns(out, COMPOSITION_MODEL_COLS)
    out["pvalue"] = pd.to_numeric(out["pvalue"], errors="coerce")
    out["fdr_bh"] = np.nan
    for age_lens in out["age_lens"].dropna().unique().tolist():
        mask = out["age_lens"].eq(age_lens) & out["pvalue"].notna()
        out.loc[mask, "fdr_bh"] = benjamini_hochberg(out.loc[mask, "pvalue"])
    return ensure_columns(out, COMPOSITION_MODEL_COLS)


def run_global_tests_for_scenario(
    donor_df: pd.DataFrame,
    comp_by_family: dict[str, pd.DataFrame],
    scenario: str,
    seed: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for family, long_df in comp_by_family.items():
        if long_df.empty:
            continue
        pivot = long_df.pivot_table(index="donor_id", columns="feature_name", values="fraction", aggfunc="mean", fill_value=0.0)
        meta = donor_df[["donor_id", "age_group2", "age_years"]].drop_duplicates("donor_id").set_index("donor_id")
        common = pivot.index.intersection(meta.index)
        if len(common) < MIN_DONORS_FOR_MODEL:
            continue
        pivot = pivot.loc[common]
        meta = meta.loc[common]
        clr = clr_transform(pivot)
        try:
            dist = _distance_matrix_euclidean(clr.to_numpy(dtype=float))
            groups = meta["age_group2"].astype("string").to_numpy()
            valid = pd.Series(groups).isin(AGE2_ORDER).to_numpy()
            if valid.sum() >= MIN_DONORS_FOR_MODEL:
                fstat, pval, r2 = custom_permanova(dist[np.ix_(valid, valid)], groups[valid], n_perm=999, seed=seed)
                dstat, dp = custom_permdisp(dist[np.ix_(valid, valid)], groups[valid], n_perm=999, seed=seed)
                rows.append({
                    "scenario": scenario,
                    "feature_family": family,
                    "age_lens": "binary_age_group2",
                    "distance_metric": "euclidean_on_clr",
                    "n_donors": int(valid.sum()),
                    "permanova_status": "ok",
                    "permanova_pvalue": pval,
                    "permanova_stat": fstat,
                    "permanova_r2": r2,
                    "permdisp_status": "ok",
                    "permdisp_pvalue": dp,
                    "permdisp_stat": dstat,
                })
        except Exception as e:
            rows.append({
                "scenario": scenario,
                "feature_family": family,
                "age_lens": "binary_age_group2",
                "distance_metric": "euclidean_on_clr",
                "n_donors": int(len(common)),
                "permanova_status": f"failed:{type(e).__name__}",
                "permdisp_status": f"failed:{type(e).__name__}",
            })
    return ensure_columns(pd.DataFrame(rows), GLOBAL_COLS)

# =========================
# STABILITY SYNTHESIS
# =========================
def _normalize_primary_for_stability(primary_evidence: pd.DataFrame) -> pd.DataFrame:
    if primary_evidence is None or primary_evidence.empty:
        return pd.DataFrame(columns=["feature_name", "feature_family", "age_lens", "primary_coef", "primary_fdr_bh", "primary_direction"])

    primary = primary_evidence.copy()

    # Case 1: already lens-resolved primary rows.
    if {"feature_name", "feature_family", "age_lens"}.issubset(primary.columns):
        coef_col = "primary_coef" if "primary_coef" in primary.columns else ("coef" if "coef" in primary.columns else None)
        fdr_col = "primary_fdr_bh" if "primary_fdr_bh" in primary.columns else ("fdr_bh" if "fdr_bh" in primary.columns else None)
        dir_col = "primary_direction" if "primary_direction" in primary.columns else ("direction" if "direction" in primary.columns else None)
        keep = ["feature_name", "feature_family", "age_lens"]
        out = primary[keep].copy()
        out["primary_coef"] = pd.to_numeric(primary[coef_col], errors="coerce") if coef_col else np.nan
        out["primary_fdr_bh"] = pd.to_numeric(primary[fdr_col], errors="coerce") if fdr_col else np.nan
        out["primary_direction"] = primary[dir_col].astype("string") if dir_col else pd.Series("NA", index=primary.index, dtype="string")
        return out.drop_duplicates(["feature_name", "feature_family", "age_lens"]).reset_index(drop=True)

    # Case 2: Script 18 evidence summary style: binary/continuous columns without age_lens.
    rows: list[dict[str, Any]] = []
    fam_mask = primary.get("analysis_family", pd.Series(index=primary.index, dtype="object")).astype("string").isin(["scalar", "composition_feature"])
    primary = primary[fam_mask].copy()
    for _, row in primary.iterrows():
        feat = row.get("feature_name")
        fam = row.get("feature_family")
        for lens, fdr_col, dir_col in [
            ("binary_age_group2", "binary_fdr_bh", "binary_direction"),
            ("continuous_age_years", "continuous_fdr_bh", "continuous_direction"),
        ]:
            rows.append({
                "feature_name": feat,
                "feature_family": fam,
                "age_lens": lens,
                "primary_coef": np.nan,
                "primary_fdr_bh": pd.to_numeric(row.get(fdr_col, np.nan), errors="coerce"),
                "primary_direction": str(row.get(dir_col, "NA")) if pd.notna(row.get(dir_col, pd.NA)) else "NA",
            })
    return pd.DataFrame(rows).drop_duplicates(["feature_name", "feature_family", "age_lens"]).reset_index(drop=True)


def build_feature_stability(primary_evidence: pd.DataFrame, scalar_sens: pd.DataFrame, comp_sens: pd.DataFrame) -> pd.DataFrame:
    all_sens = pd.concat([scalar_sens, comp_sens], axis=0, ignore_index=True)
    if primary_evidence.empty or all_sens.empty:
        return ensure_columns(pd.DataFrame(), STABILITY_COLS)

    primary = _normalize_primary_for_stability(primary_evidence)
    if primary.empty or not {"feature_name", "feature_family", "age_lens"}.issubset(primary.columns):
        return ensure_columns(pd.DataFrame(), STABILITY_COLS)

    rows = []
    grouped = all_sens.groupby(["feature_name", "feature_family", "age_lens"], observed=False)
    for (feat, fam, lens), sub in grouped:
        psub = primary[(primary["feature_name"] == feat) & (primary["feature_family"] == fam) & (primary["age_lens"] == lens)]
        if psub.empty:
            continue
        p = psub.iloc[0]
        estimable = sub[sub["coef"].notna() & sub["direction"].notna()].copy()
        supportive = estimable[estimable["direction"] == p.get("primary_direction")]
        supportive = supportive[pd.to_numeric(supportive["fdr_bh"], errors="coerce").fillna(1.0) < 0.10]
        n_supportive = int(supportive["scenario"].nunique())
        support_list = sorted(supportive["scenario"].dropna().astype(str).unique().tolist())
        direction_consistent = bool(len(estimable) == 0 or estimable["direction"].eq(p.get("primary_direction")).all())
        any_sig = bool((pd.to_numeric(estimable["fdr_bh"], errors="coerce").fillna(1.0) < 0.05).any())
        if pd.notna(p.get("primary_fdr_bh")) and float(p.get("primary_fdr_bh")) < 0.05 and n_supportive >= 2:
            label = "robust_across_sensitivity"
        elif pd.notna(p.get("primary_fdr_bh")) and float(p.get("primary_fdr_bh")) < 0.05 and direction_consistent:
            label = "directionally_supported"
        elif any_sig:
            label = "sensitivity_only_signal"
        else:
            label = "not_reinforced"
        rows.append({
            "feature_name": feat,
            "feature_family": fam,
            "age_lens": lens,
            "primary_coef": p.get("primary_coef"),
            "primary_fdr_bh": p.get("primary_fdr_bh"),
            "primary_direction": p.get("primary_direction"),
            "n_supportive_scenarios": n_supportive,
            "supportive_scenarios": "; ".join(support_list),
            "any_sensitivity_significant": any_sig,
            "direction_consistent_all_estimable": direction_consistent,
            "consensus_label": label,
        })
    return ensure_columns(pd.DataFrame(rows), STABILITY_COLS)

# =========================
# FIGURES
# =========================
def plot_stability_counts(stability_df: pd.DataFrame, out_path: Path) -> None:
    if stability_df.empty or "consensus_label" not in stability_df.columns:
        return
    counts = stability_df["consensus_label"].astype("string").value_counts().sort_index()
    plt.figure(figsize=(8, 4.5))
    plt.bar(counts.index.astype(str), counts.values)
    plt.ylabel("Feature-age tests")
    plt.title("Sensitivity consensus labels")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_primary_vs_sensitivity(primary_evidence: pd.DataFrame, sens_df: pd.DataFrame, out_path: Path) -> None:
    if primary_evidence.empty or sens_df.empty:
        return
    # Script 18 evidence summary does not retain per-lens coefficients, so skip this figure gracefully.
    if not {"feature_name", "feature_family", "age_lens", "coef"}.issubset(primary_evidence.columns):
        return
    prim = primary_evidence[["feature_name", "feature_family", "age_lens", "coef"]].drop_duplicates(["feature_name", "feature_family", "age_lens"])
    prim = prim.rename(columns={"coef": "primary_coef"})
    summ = sens_df.groupby(["feature_name", "feature_family", "age_lens"], observed=False)["coef"].mean().reset_index().rename(columns={"coef": "mean_sensitivity_coef"})
    merged = prim.merge(summ, on=["feature_name", "feature_family", "age_lens"], how="inner")
    if merged.empty:
        return
    plt.figure(figsize=(5.5, 5.5))
    plt.scatter(pd.to_numeric(merged["primary_coef"], errors="coerce"), pd.to_numeric(merged["mean_sensitivity_coef"], errors="coerce"), alpha=0.7)
    lims = [
        np.nanmin([merged["primary_coef"].min(), merged["mean_sensitivity_coef"].min()]),
        np.nanmax([merged["primary_coef"].max(), merged["mean_sensitivity_coef"].max()]),
    ]
    if np.isfinite(lims).all():
        plt.plot(lims, lims, linestyle="--")
    plt.xlabel("Primary coefficient")
    plt.ylabel("Mean sensitivity coefficient")
    plt.title("Primary vs sensitivity effect concordance")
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

    logging.info("Starting Script 19: sensitivity analyses for age-associated BCR repertoire remodeling")
    logging.info("Input directory: %s", args.in_dir)
    logging.info("Output directory: %s", out_dir)

    donor_df, cell_df, feature_registry, model_feature_sets, primary_evidence = load_inputs(args.in_dir)
    logging.info("Loaded donor feature matrix: %s donors", f"{donor_df['donor_id'].nunique():,}")
    logging.info("Loaded cell feature table: %s cells", f"{len(cell_df):,}")
    logging.info("Loaded feature registry rows: %s", f"{len(feature_registry):,}")

    donor_df = donor_df.copy()
    donor_df["age_extreme"] = np.where(
        donor_df["age_group4"].astype("string") == "19_32",
        "19_32",
        np.where(donor_df["age_group4"].astype("string") == "50_77", "50_77", pd.NA),
    )
    donor_df["age_extreme"] = pd.Series(donor_df["age_extreme"], index=donor_df.index, dtype="string")
    donor_df = set_orders(donor_df)

    scalar_primary_features = model_feature_sets.get("donor_feature_matrix_priority_metrics", [])
    scalar_primary_features += [f"clone_bridge_{m}" for m in PRIMARY_CLONE_METRICS if f"clone_bridge_{m}" in donor_df.columns]
    scalar_primary_features = [f for f in pd.unique(pd.Series(scalar_primary_features, dtype="string")).tolist() if f in donor_df.columns]

    retained_comp = {
        "isotype": model_feature_sets.get("isotype_retained_default", []),
        "heavy_v_family": model_feature_sets.get("heavy_v_family_retained_default", []),
        "heavy_j_gene": model_feature_sets.get("heavy_j_gene_retained_default", []),
        "light_v_family": model_feature_sets.get("light_v_family_retained_default", []),
        "light_j_gene": model_feature_sets.get("light_j_gene_retained_default", []),
    }

    # Scenario 1: stronger donor-depth threshold on primary donor matrix
    ge50_df = build_primary_ge50_donor_matrix(donor_df)
    scalar_ge50 = fit_scalar_models_for_scenario(
        donor_df=ge50_df[ge50_df["scenario_include_repertoire"].fillna(False)].copy(),
        scenario="primary_threshold_ge50",
        feature_names=scalar_primary_features,
        include_country=args.include_country_in_model,
    )

    comp_frames_ge50 = []
    for family, feats in retained_comp.items():
        prefix = f"frac__{family}__"
        scenario_features = [f"{prefix}{x}" for x in feats if f"{prefix}{x}" in ge50_df.columns]
        if not scenario_features:
            continue
        wide = ge50_df[["donor_id", "age_years", "age_group2", "age_group4", "age_extreme", "sex", "self_reported_ethnicity", "Country"] + scenario_features].copy()
        comp_frames_ge50.append(_composition_to_long(wide, family, scenario_features, prefix))
    comp_ge50_long = pd.concat(comp_frames_ge50, axis=0, ignore_index=True) if comp_frames_ge50 else pd.DataFrame()
    comp_ge50 = fit_composition_models_for_scenario(comp_ge50_long, scenario="primary_threshold_ge50", include_country=args.include_country_in_model)
    global_ge50 = run_global_tests_for_scenario(ge50_df[ge50_df["scenario_include_repertoire"].fillna(False)].copy(), {fam: df for fam, df in comp_ge50_long.groupby("feature_family", observed=False)}, scenario="primary_threshold_ge50", seed=args.random_seed) if not comp_ge50_long.empty else ensure_columns(pd.DataFrame(), GLOBAL_COLS)

    # Scenario 2: strict usable-definition recompute
    donor_meta_cols = [c for c in ["donor_id", "age_years", "age_group2", "age_group4", "age_extreme", "sex", "self_reported_ethnicity", "Country"] if c in donor_df.columns]
    strict_df, strict_comp_dict, strict_summary = build_recomputed_scenario(
        donor_meta=donor_df[donor_meta_cols].drop_duplicates("donor_id"),
        cell_df=cell_df,
        scenario="strict_usable_definition",
        mode="strict",
        downsample_n=args.downsample_n,
        downsample_iter=args.downsample_iter,
        seed=args.random_seed,
    )
    scalar_strict = fit_scalar_models_for_scenario(
        donor_df=strict_df[strict_df["scenario_include_repertoire"].fillna(False)].copy(),
        scenario="strict_usable_definition",
        feature_names=scalar_primary_features,
        include_country=args.include_country_in_model,
    )
    comp_strict_long = pd.concat(list(strict_comp_dict.values()), axis=0, ignore_index=True) if strict_comp_dict else pd.DataFrame()
    comp_strict = fit_composition_models_for_scenario(comp_strict_long, scenario="strict_usable_definition", include_country=args.include_country_in_model)
    global_strict = run_global_tests_for_scenario(strict_df[strict_df["scenario_include_repertoire"].fillna(False)].copy(), strict_comp_dict, scenario="strict_usable_definition", seed=args.random_seed)

    # Scenario 3: repeated downsampling
    down_df, down_comp_dict, down_summary = build_recomputed_scenario(
        donor_meta=donor_df[donor_meta_cols].drop_duplicates("donor_id"),
        cell_df=cell_df,
        scenario="downsampled30_mean",
        mode="downsample",
        downsample_n=args.downsample_n,
        downsample_iter=args.downsample_iter,
        seed=args.random_seed,
    )
    scalar_down = fit_scalar_models_for_scenario(
        donor_df=down_df[down_df["scenario_include_repertoire"].fillna(False)].copy(),
        scenario="downsampled30_mean",
        feature_names=scalar_primary_features,
        include_country=args.include_country_in_model,
    )
    comp_down_long = pd.concat(list(down_comp_dict.values()), axis=0, ignore_index=True) if down_comp_dict else pd.DataFrame()
    comp_down = fit_composition_models_for_scenario(comp_down_long, scenario="downsampled30_mean", include_country=args.include_country_in_model)
    global_down = run_global_tests_for_scenario(down_df[down_df["scenario_include_repertoire"].fillna(False)].copy(), down_comp_dict, scenario="downsampled30_mean", seed=args.random_seed)

    # Scenario 4: subtype-adjusted primary
    scalar_subtype = fit_scalar_models_for_scenario(
        donor_df=donor_df.copy(),
        scenario="subtype_adjusted_primary",
        feature_names=scalar_primary_features,
        include_country=args.include_country_in_model,
        subtype_adjusted=True,
    )
    subtype_covs = [c for c in donor_df.columns if c.startswith("subtype_frac__")]
    subtype_covs = subtype_covs[:4]
    comp_frames_primary = []
    for family, feats in retained_comp.items():
        prefix = f"frac__{family}__"
        scenario_features = [f"{prefix}{x}" for x in feats if f"{prefix}{x}" in donor_df.columns]
        if not scenario_features:
            continue
        wide = donor_df[["donor_id", "age_years", "age_group2", "age_group4", "age_extreme", "sex", "self_reported_ethnicity", "Country"] + scenario_features].copy()
        comp_frames_primary.append(_composition_to_long(wide, family, scenario_features, prefix))
    comp_primary_long = pd.concat(comp_frames_primary, axis=0, ignore_index=True) if comp_frames_primary else pd.DataFrame()
    comp_subtype = fit_composition_models_for_scenario(comp_primary_long, scenario="subtype_adjusted_primary", include_country=args.include_country_in_model, subtype_covariates=subtype_covs)
    global_subtype = ensure_columns(pd.DataFrame(), GLOBAL_COLS)

    scalar_all = pd.concat([scalar_ge50, scalar_strict, scalar_down, scalar_subtype], axis=0, ignore_index=True)
    comp_all = pd.concat([comp_ge50, comp_strict, comp_down, comp_subtype], axis=0, ignore_index=True)
    global_all = pd.concat([global_ge50, global_strict, global_down, global_subtype], axis=0, ignore_index=True)

    scenario_summary = pd.concat([
        pd.DataFrame([{
            "scenario": "primary_threshold_ge50",
            "mode": "primary_filter",
            "n_donors_total": int(ge50_df["donor_id"].nunique()),
            "n_repertoire_ge_threshold": int(ge50_df["scenario_include_repertoire"].fillna(False).sum()),
            "n_isotype_ge_threshold": int(ge50_df["scenario_include_isotype"].fillna(False).sum()),
            "n_light_ge_threshold": int(ge50_df["scenario_include_light"].fillna(False).sum()),
            "threshold_or_downsample_n": PRIMARY_GE50_MIN_CELLS,
            "downsample_iter": 1,
        }]),
        strict_summary,
        down_summary,
        pd.DataFrame([{
            "scenario": "subtype_adjusted_primary",
            "mode": "primary_plus_subtype_covariates",
            "n_donors_total": int(donor_df["donor_id"].nunique()),
            "n_repertoire_ge_threshold": int(donor_df["donor_id"].nunique()),
            "n_isotype_ge_threshold": int(donor_df["donor_id"].nunique()),
            "n_light_ge_threshold": int(donor_df["donor_id"].nunique()),
            "threshold_or_downsample_n": np.nan,
            "downsample_iter": 1,
        }]),
    ], axis=0, ignore_index=True)

    stability = build_feature_stability(primary_evidence, scalar_all, comp_all)

    save_table(scenario_summary, out_dir / "bcr_age_sensitivity_scenario_summary")
    save_table(ensure_columns(scalar_all, SCALAR_MODEL_COLS), out_dir / "bcr_age_sensitivity_scalar_models")
    save_table(ensure_columns(comp_all, COMPOSITION_MODEL_COLS), out_dir / "bcr_age_sensitivity_composition_models")
    save_table(ensure_columns(global_all, GLOBAL_COLS), out_dir / "bcr_age_sensitivity_global_tests")
    save_table(ensure_columns(stability, STABILITY_COLS), out_dir / "bcr_age_sensitivity_feature_stability")

    summary_json = {
        "n_scenarios": int(scenario_summary["scenario"].nunique()) if not scenario_summary.empty else 0,
        "scenario_names": sorted(scenario_summary["scenario"].dropna().astype(str).unique().tolist()) if not scenario_summary.empty else [],
        "n_scalar_model_rows": int(len(scalar_all)),
        "n_composition_model_rows": int(len(comp_all)),
        "n_global_test_rows": int(len(global_all)),
        "n_stability_rows": int(len(stability)),
        "downsample_n": int(args.downsample_n),
        "downsample_iter": int(args.downsample_iter),
        "random_seed": int(args.random_seed),
    }
    write_json(summary_json, out_dir / "bcr_age_sensitivity_summary.json")

    if args.make_figures:
        plot_stability_counts(stability, fig_dir / "sens_consensus_label_counts.png")
        plot_primary_vs_sensitivity(primary_evidence, pd.concat([scalar_all, comp_all], axis=0, ignore_index=True), fig_dir / "sens_primary_vs_sensitivity_coef.png")

    logging.info("Saved sensitivity scenario summary, scalar/composition sensitivity models, global tests, stability table, and summary JSON.")
    logging.info("Scenario rows: scalar=%s, composition=%s, global=%s", f"{len(scalar_all):,}", f"{len(comp_all):,}", f"{len(global_all):,}")
    logging.info("Stability synthesis rows: %s", f"{len(stability):,}")


if __name__ == "__main__":
    main()