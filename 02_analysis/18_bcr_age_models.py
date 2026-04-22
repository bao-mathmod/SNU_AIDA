#!/usr/bin/env python3
from __future__ import annotations


import argparse
import json
import logging
import math
import re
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

CLR_PSEUDOCOUNT = 0.5
PERMUTATIONS = 999
MIN_DONORS_FOR_MODEL = 20
MIN_DONORS_PER_GROUP = 8

SCALAR_MODEL_COLS = [
    "feature_name", "feature_family", "age_lens", "transform",
    "coef", "se", "pvalue", "omnibus_pvalue", "fdr_bh", "direction",
    "model_status", "formula", "n_donors", "r2"
]

COMPOSITION_MODEL_COLS = [
    "feature_name", "feature_family", "age_lens", "transform",
    "coef", "se", "pvalue", "omnibus_pvalue", "fdr_bh", "direction",
    "model_status", "formula", "n_donors", "mean_fraction_default"
]

GLOBAL_COLS = [
    "feature_family", "age_lens", "distance_metric", "n_donors",
    "permanova_status", "permanova_pvalue", "permanova_stat", "permanova_r2",
    "permdisp_status", "permdisp_pvalue", "permdisp_stat"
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
        description="Script 18: Fit donor-level age models for BCR repertoire features."
    )
    parser.add_argument("--in-dir", type=Path, default=DEFAULT_IN_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--include-country-in-model", action="store_true")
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
        "permanova_stat", "permanova_r2", "permdisp_pvalue", "permdisp_stat"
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
    s = pd.to_numeric(series, errors="coerce")
    s = s.clip(lower=0.0, upper=1.0)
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
        return "light_scalar"
    if feature_name.startswith("maturity_"):
        return "maturity_scalar"
    if feature_name.startswith("heavy_v_family_"):
        return "heavy_v_scalar"
    if feature_name.startswith("heavy_j_gene_"):
        return "heavy_j_scalar"
    if feature_name.startswith("light_v_family_"):
        return "light_v_scalar"
    if feature_name.startswith("light_j_gene_"):
        return "light_j_scalar"
    return "other_scalar"


def pick_include_flag(feature_family: str) -> str:
    mapping = {
        "isotype": "aim3_v1_age_include_isotype_default",
        "heavy_v_family": "aim3_v1_age_include_default",
        "heavy_j_gene": "aim3_v1_age_include_default",
        "light_v_family": "aim3_v1_age_include_light_default",
        "light_j_gene": "aim3_v1_age_include_light_default",
        "clone_bridge": "aim3_v1_age_include_clone_bridge_default",
        "isotype_scalar": "aim3_v1_age_include_isotype_default",
        "light_scalar": "aim3_v1_age_include_light_default",
        "maturity_scalar": "aim3_v1_age_include_maturity_default",
        "heavy_v_scalar": "aim3_v1_age_include_default",
        "heavy_j_scalar": "aim3_v1_age_include_default",
        "light_v_scalar": "aim3_v1_age_include_light_default",
        "light_j_scalar": "aim3_v1_age_include_light_default",
    }
    return mapping.get(feature_family, "aim3_v1_age_include_default")


def transform_endpoint(series: pd.Series, feature_name: str) -> tuple[pd.Series, str]:
    s = pd.to_numeric(series, errors="coerce")
    finite = s[np.isfinite(s)]
    if finite.empty:
        return s.astype(float), "raw"

    # Bounded [0,1] metrics: fractions, normalized shannon, simpson-like terms.
    if finite.min() >= 0 and finite.max() <= 1:
        if re.search(r"fraction|normalized_shannon|simpson|evenness|switched|unswitched|kappa|lambda|dominant_fraction", feature_name):
            return bounded_logit(s), "bounded_logit"

    # Positive count-like / skewed metrics.
    if re.search(r"d50|richness|n_analysis_|n_.*cells|n_.*clones|inverse_simpson|clones_per_cell", feature_name):
        return np.log1p(s.clip(lower=0)), "log1p"

    return s.astype(float), "raw"

# =========================
# GLOBAL COMPOSITION TESTS
# =========================
def _distance_matrix_euclidean(x: np.ndarray) -> np.ndarray:
    if not SCIPY_AVAILABLE:
        raise RuntimeError("scipy is required for custom PERMANOVA/PERMDISP")
    return squareform(pdist(x, metric="euclidean"))


def _gower_centered_from_dist(d: np.ndarray) -> np.ndarray:
    a = -(d ** 2) / 2.0
    row_means = a.mean(axis=1, keepdims=True)
    col_means = a.mean(axis=0, keepdims=True)
    grand_mean = a.mean()
    return a - row_means - col_means + grand_mean


def permanova_one_factor(x: np.ndarray, groups: Iterable[str], permutations: int = PERMUTATIONS, seed: int = 42) -> dict[str, Any]:
    groups = np.asarray(list(groups))
    x = np.asarray(x, dtype=float)
    n = x.shape[0]
    if n < 3:
        return {"status": "insufficient_samples", "pvalue": np.nan, "stat": np.nan, "r2": np.nan}
    uniq, inv = np.unique(groups, return_inverse=True)
    g = len(uniq)
    if g < 2:
        return {"status": "insufficient_groups", "pvalue": np.nan, "stat": np.nan, "r2": np.nan}

    d = _distance_matrix_euclidean(x)
    G = _gower_centered_from_dist(d)
    H = np.zeros((n, n), dtype=float)
    for k in range(g):
        idx = np.where(inv == k)[0]
        H[np.ix_(idx, idx)] = 1.0 / len(idx)
    I = np.eye(n)
    ss_between = np.trace(H @ G)
    ss_total = np.trace(G)
    ss_within = np.trace((I - H) @ G)
    df_between = g - 1
    df_within = n - g
    if df_within <= 0:
        return {"status": "bad_df", "pvalue": np.nan, "stat": np.nan, "r2": np.nan}
    ms_between = ss_between / df_between
    ms_within = ss_within / df_within
    F_obs = ms_between / ms_within if ms_within > 0 else np.nan
    r2 = ss_between / ss_total if ss_total > 0 else np.nan

    rng = np.random.default_rng(seed)
    perm_stats = []
    for _ in range(permutations):
        perm = rng.permutation(inv)
        H_perm = np.zeros((n, n), dtype=float)
        for k in range(g):
            idx = np.where(perm == k)[0]
            H_perm[np.ix_(idx, idx)] = 1.0 / len(idx)
        ss_b = np.trace(H_perm @ G)
        ss_w = np.trace((np.eye(n) - H_perm) @ G)
        ms_b = ss_b / df_between
        ms_w = ss_w / df_within
        perm_stats.append(ms_b / ms_w if ms_w > 0 else np.nan)
    perm_stats = np.asarray(perm_stats, dtype=float)
    pvalue = (1.0 + np.sum(perm_stats >= F_obs)) / (1.0 + np.sum(~np.isnan(perm_stats)))
    return {"status": "ok", "pvalue": float(pvalue), "stat": float(F_obs), "r2": float(r2)}


def permdisp_one_factor(x: np.ndarray, groups: Iterable[str], permutations: int = PERMUTATIONS, seed: int = 42) -> dict[str, Any]:
    groups = np.asarray(list(groups))
    x = np.asarray(x, dtype=float)
    uniq = np.unique(groups)
    if len(uniq) < 2:
        return {"status": "insufficient_groups", "pvalue": np.nan, "stat": np.nan}
    centroids = {g: x[groups == g].mean(axis=0) for g in uniq}
    distances = np.array([np.linalg.norm(x[i] - centroids[groups[i]]) for i in range(x.shape[0])], dtype=float)
    grand_mean = distances.mean()

    ss_between = 0.0
    ss_within = 0.0
    n = len(distances)
    for g in uniq:
        vals = distances[groups == g]
        mu = vals.mean()
        ss_between += len(vals) * (mu - grand_mean) ** 2
        ss_within += np.sum((vals - mu) ** 2)
    df_between = len(uniq) - 1
    df_within = n - len(uniq)
    if df_within <= 0:
        return {"status": "bad_df", "pvalue": np.nan, "stat": np.nan}
    F_obs = (ss_between / df_between) / (ss_within / df_within) if ss_within > 0 else np.nan

    rng = np.random.default_rng(seed)
    perm_stats = []
    for _ in range(permutations):
        perm_groups = rng.permutation(groups)
        ss_b = 0.0
        ss_w = 0.0
        for g in uniq:
            vals = distances[perm_groups == g]
            mu = vals.mean()
            ss_b += len(vals) * (mu - grand_mean) ** 2
            ss_w += np.sum((vals - mu) ** 2)
        perm_stats.append((ss_b / df_between) / (ss_w / df_within) if ss_w > 0 else np.nan)
    perm_stats = np.asarray(perm_stats, dtype=float)
    pvalue = (1.0 + np.sum(perm_stats >= F_obs)) / (1.0 + np.sum(~np.isnan(perm_stats)))
    return {"status": "ok", "pvalue": float(pvalue), "stat": float(F_obs)}


def clr_transform(comp: pd.DataFrame, pseudocount: float = CLR_PSEUDOCOUNT) -> pd.DataFrame:
    x = comp.astype(float).copy() + pseudocount
    x = x.div(x.sum(axis=1), axis=0)
    gm = np.exp(np.log(x).mean(axis=1))
    return np.log(x.div(gm, axis=0))

# =========================
# DATA LOADING
# =========================
def load_inputs(in_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    donor_feature_matrix = load_any_table(in_dir / "bcr_age_donor_feature_matrix")
    feature_registry = load_any_table(in_dir / "bcr_age_feature_registry")
    with open(in_dir / "bcr_age_model_feature_sets.json", "r", encoding="utf-8") as f:
        model_feature_sets = json.load(f)

    wide_mats = {
        "isotype": load_any_table(in_dir / "bcr_age_donor_isotype_fraction_wide"),
        "heavy_v_family": load_any_table(in_dir / "bcr_age_donor_heavy_vfamily_fraction_wide"),
        "heavy_j_gene": load_any_table(in_dir / "bcr_age_donor_heavy_j_fraction_wide"),
        "light_v_family": load_any_table(in_dir / "bcr_age_donor_light_vfamily_fraction_wide"),
        "light_j_gene": load_any_table(in_dir / "bcr_age_donor_light_j_fraction_wide"),
    }
    long_mats = {
        "isotype": load_any_table(in_dir / "bcr_age_donor_isotype_matrix_long"),
        "heavy_v_family": load_any_table(in_dir / "bcr_age_donor_heavy_vfamily_matrix_long"),
        "heavy_j_gene": load_any_table(in_dir / "bcr_age_donor_heavy_j_matrix_long"),
        "light_v_family": load_any_table(in_dir / "bcr_age_donor_light_vfamily_matrix_long"),
        "light_j_gene": load_any_table(in_dir / "bcr_age_donor_light_j_matrix_long"),
    }

    donor_feature_matrix = set_orders(donor_feature_matrix)
    for k in long_mats:
        long_mats[k] = set_orders(long_mats[k])
    for k in wide_mats:
        wide_mats[k] = set_orders(wide_mats[k])

    donor_feature_matrix["age_extreme"] = np.where(
        donor_feature_matrix["age_group4"].astype("string") == "19_32",
        "19_32",
        np.where(donor_feature_matrix["age_group4"].astype("string") == "50_77", "50_77", pd.NA),
    )
    donor_feature_matrix["age_extreme"] = pd.Series(donor_feature_matrix["age_extreme"], dtype="string")
    donor_feature_matrix = set_orders(donor_feature_matrix)

    return donor_feature_matrix, feature_registry, model_feature_sets, long_mats, wide_mats

# =========================
# SCALAR FEATURE MODELS
# =========================
def collect_scalar_features(donor_feature_matrix: pd.DataFrame, model_feature_sets: dict[str, Any]) -> list[str]:
    priority = [x for x in model_feature_sets.get("donor_feature_matrix_priority_metrics", []) if x in donor_feature_matrix.columns]
    clone_bridge = [x for x in model_feature_sets.get("clone_bridge_metrics", []) if x in donor_feature_matrix.columns]
    extra_prefixes = (
        "isotype_", "light_", "maturity_", "heavy_v_family_", "heavy_j_gene_", "light_v_family_", "light_j_gene_", "dominant_isotype"
    )
    extras = [
        c for c in donor_feature_matrix.columns
        if c.startswith(extra_prefixes)
        and c not in set(priority + clone_bridge)
        and not c.startswith(("isotype_frac__",))
    ]
    # keep useful summaries, avoid raw donor-count metadata columns
    exclude = {
        "isotype_frac__IGHM", "isotype_frac__IGHD", "isotype_frac__IGHA", "isotype_frac__IGHG", "isotype_frac__IGHE",
        "light_kappa_fraction", "light_lambda_fraction"  # added back via priority
    }
    out = []
    for x in priority + clone_bridge + extras:
        if x in donor_feature_matrix.columns and x not in exclude:
            out.append(x)
    # de-duplicate preserving order
    seen = set()
    ordered = []
    for x in out:
        if x not in seen:
            seen.add(x)
            ordered.append(x)
    return ordered


def fit_ols_endpoint(df: pd.DataFrame, y_col: str, rhs: str) -> dict[str, Any]:
    if not STATSMODELS_AVAILABLE:
        return {"model_status": "missing_statsmodels"}
    tmp = df[df[y_col].notna()].copy()
    if len(tmp) < MIN_DONORS_FOR_MODEL:
        return {"model_status": "insufficient_donors"}
    try:
        fit = smf.ols(formula=f"{y_col} ~ {rhs}", data=tmp).fit(cov_type="HC3")
        return {
            "model_status": "ok",
            "formula": f"{y_col} ~ {rhs}",
            "n_donors": int(tmp["donor_id"].nunique()),
            "params": fit.params.to_dict(),
            "bse": fit.bse.to_dict(),
            "pvalues": fit.pvalues.to_dict(),
            "r2": float(getattr(fit, "rsquared", np.nan)),
        }
    except Exception as e:
        return {"model_status": f"model_failed:{type(e).__name__}"}


def build_scalar_model_rows(
    donor_feature_matrix: pd.DataFrame,
    scalar_features: list[str],
    include_country: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    binary_rows: list[dict[str, Any]] = []
    cont_rows: list[dict[str, Any]] = []
    age4_rows: list[dict[str, Any]] = []
    extreme_rows: list[dict[str, Any]] = []

    for feature in scalar_features:
        family = infer_scalar_feature_family(feature)
        include_flag = pick_include_flag(family)
        df = donor_feature_matrix.copy()
        if include_flag in df.columns:
            df = df[df[include_flag].fillna(False)].copy()

        if feature not in df.columns:
            continue

        y, transform = transform_endpoint(df[feature], feature)
        df = df.assign(y=y)

        covs = choose_covariates(df, include_country=include_country)

        # binary
        tmp = df[df["age_group2"].notna()].copy()
        if len(tmp) >= MIN_DONORS_FOR_MODEL and tmp["age_group2"].astype("string").nunique(dropna=True) == 2:
            group_counts = tmp["age_group2"].astype("string").value_counts(dropna=True)
            if all(int(group_counts.get(g, 0)) >= MIN_DONORS_PER_GROUP for g in AGE2_ORDER):
                rhs = "C(age_group2)" + (" + " + " + ".join(covs) if covs else "")
                fit = fit_ols_endpoint(tmp, "y", rhs)
                coef = se = pval = np.nan
                if fit.get("model_status") == "ok":
                    term = find_first_term(pd.Index(fit["params"].keys()), ["old_50plus", "T.old_50plus"])
                    if term is not None:
                        coef = float(fit["params"].get(term, np.nan))
                        se = float(fit["bse"].get(term, np.nan))
                        pval = float(fit["pvalues"].get(term, np.nan))
                binary_rows.append({
                    "feature_name": feature,
                    "feature_family": family,
                    "age_lens": "binary_age_group2",
                    "transform": transform,
                    "coef": coef,
                    "se": se,
                    "pvalue": pval,
                    "omnibus_pvalue": pval,
                    "direction": direction_label(coef),
                    "model_status": fit.get("model_status"),
                    "formula": fit.get("formula"),
                    "n_donors": fit.get("n_donors", np.nan),
                    "r2": fit.get("r2", np.nan),
                })
            else:
                binary_rows.append({
                    "feature_name": feature,
                    "feature_family": family,
                    "age_lens": "binary_age_group2",
                    "transform": transform,
                    "model_status": "insufficient_group_sizes",
                })
        else:
            binary_rows.append({
                "feature_name": feature,
                "feature_family": family,
                "age_lens": "binary_age_group2",
                "transform": transform,
                "model_status": "insufficient_donors",
            })

        # continuous
        tmp = df[df["age_years"].notna()].copy()
        if len(tmp) >= MIN_DONORS_FOR_MODEL and tmp["age_years"].nunique(dropna=True) >= 10:
            rhs = "age_years" + (" + " + " + ".join(covs) if covs else "")
            fit = fit_ols_endpoint(tmp, "y", rhs)
            coef = se = pval = np.nan
            if fit.get("model_status") == "ok":
                coef = float(fit["params"].get("age_years", np.nan))
                se = float(fit["bse"].get("age_years", np.nan))
                pval = float(fit["pvalues"].get("age_years", np.nan))
            cont_rows.append({
                "feature_name": feature,
                "feature_family": family,
                "age_lens": "continuous_age_years",
                "transform": transform,
                "coef": coef,
                "se": se,
                "pvalue": pval,
                "omnibus_pvalue": pval,
                "direction": direction_label(coef),
                "model_status": fit.get("model_status"),
                "formula": fit.get("formula"),
                "n_donors": fit.get("n_donors", np.nan),
                "r2": fit.get("r2", np.nan),
            })
        else:
            cont_rows.append({
                "feature_name": feature,
                "feature_family": family,
                "age_lens": "continuous_age_years",
                "transform": transform,
                "model_status": "insufficient_donors",
            })

        # age4 omnibus + oldest-vs-youngest term extraction
        tmp = df[df["age_group4"].notna()].copy()
        if len(tmp) >= MIN_DONORS_FOR_MODEL and tmp["age_group4"].astype("string").nunique(dropna=True) >= 3:
            group_counts = tmp["age_group4"].astype("string").value_counts(dropna=True)
            if group_counts.max() >= MIN_DONORS_PER_GROUP:
                rhs_age = "C(age_group4)"
                rhs_full = rhs_age + (" + " + " + ".join(covs) if covs else "")
                fit = fit_ols_endpoint(tmp, "y", rhs_full)
                reduced_rhs = " + ".join(covs) if covs else "1"
                omnibus_p = compare_models_pvalue(f"y ~ {rhs_full}", f"y ~ {reduced_rhs}", tmp)
                coef = se = pval = np.nan
                if fit.get("model_status") == "ok":
                    term = find_first_term(pd.Index(fit["params"].keys()), ["50_77", "T.50_77"])
                    if term is not None:
                        coef = float(fit["params"].get(term, np.nan))
                        se = float(fit["bse"].get(term, np.nan))
                        pval = float(fit["pvalues"].get(term, np.nan))
                age4_rows.append({
                    "feature_name": feature,
                    "feature_family": family,
                    "age_lens": "age_group4",
                    "transform": transform,
                    "coef": coef,
                    "se": se,
                    "pvalue": pval,
                    "omnibus_pvalue": omnibus_p,
                    "direction": direction_label(coef),
                    "model_status": fit.get("model_status"),
                    "formula": fit.get("formula"),
                    "n_donors": fit.get("n_donors", np.nan),
                    "r2": fit.get("r2", np.nan),
                })
            else:
                age4_rows.append({
                    "feature_name": feature,
                    "feature_family": family,
                    "age_lens": "age_group4",
                    "transform": transform,
                    "model_status": "insufficient_group_sizes",
                })
        else:
            age4_rows.append({
                "feature_name": feature,
                "feature_family": family,
                "age_lens": "age_group4",
                "transform": transform,
                "model_status": "insufficient_donors",
            })

        # extreme
        tmp = df[df["age_extreme"].notna()].copy()
        if len(tmp) >= MIN_DONORS_FOR_MODEL and tmp["age_extreme"].astype("string").nunique(dropna=True) == 2:
            group_counts = tmp["age_extreme"].astype("string").value_counts(dropna=True)
            if all(int(group_counts.get(g, 0)) >= MIN_DONORS_PER_GROUP for g in EXTREME_BINS):
                rhs = "C(age_extreme)" + (" + " + " + ".join(covs) if covs else "")
                fit = fit_ols_endpoint(tmp, "y", rhs)
                coef = se = pval = np.nan
                if fit.get("model_status") == "ok":
                    term = find_first_term(pd.Index(fit["params"].keys()), ["50_77", "T.50_77"])
                    if term is not None:
                        coef = float(fit["params"].get(term, np.nan))
                        se = float(fit["bse"].get(term, np.nan))
                        pval = float(fit["pvalues"].get(term, np.nan))
                extreme_rows.append({
                    "feature_name": feature,
                    "feature_family": family,
                    "age_lens": "extreme_19_32_vs_50_77",
                    "transform": transform,
                    "coef": coef,
                    "se": se,
                    "pvalue": pval,
                    "omnibus_pvalue": pval,
                    "direction": direction_label(coef),
                    "model_status": fit.get("model_status"),
                    "formula": fit.get("formula"),
                    "n_donors": fit.get("n_donors", np.nan),
                    "r2": fit.get("r2", np.nan),
                })
            else:
                extreme_rows.append({
                    "feature_name": feature,
                    "feature_family": family,
                    "age_lens": "extreme_19_32_vs_50_77",
                    "transform": transform,
                    "model_status": "insufficient_group_sizes",
                })
        else:
            extreme_rows.append({
                "feature_name": feature,
                "feature_family": family,
                "age_lens": "extreme_19_32_vs_50_77",
                "transform": transform,
                "model_status": "insufficient_donors",
            })

    out_bin = ensure_columns(pd.DataFrame(binary_rows), SCALAR_MODEL_COLS)
    out_cont = ensure_columns(pd.DataFrame(cont_rows), SCALAR_MODEL_COLS)
    out_age4 = ensure_columns(pd.DataFrame(age4_rows), SCALAR_MODEL_COLS)
    out_ext = ensure_columns(pd.DataFrame(extreme_rows), SCALAR_MODEL_COLS)
    for df in [out_bin, out_cont, out_age4, out_ext]:
        df["fdr_bh"] = benjamini_hochberg(df["omnibus_pvalue"] if "age_group4" in df["age_lens"].astype(str).unique() else df["pvalue"])
    return out_bin, out_cont, out_age4, out_ext

# =========================
# COMPOSITION FEATURE MODELS
# =========================
def build_composition_model_rows(
    feature_registry: pd.DataFrame,
    wide_mats: dict[str, pd.DataFrame],
    include_country: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    binary_rows: list[dict[str, Any]] = []
    cont_rows: list[dict[str, Any]] = []
    age4_rows: list[dict[str, Any]] = []
    extreme_rows: list[dict[str, Any]] = []

    reg = feature_registry.copy()
    reg["retain_for_modeling_default"] = reg["retain_for_modeling_default"].fillna(False)

    for family, wide in wide_mats.items():
        subreg = reg[(reg["feature_family"] == family) & reg["retain_for_modeling_default"]].copy()
        if subreg.empty:
            continue
        include_flag = pick_include_flag(family)
        base = wide.copy()
        if include_flag in base.columns:
            base = base[base[include_flag].fillna(False)].copy()
        base["age_extreme"] = np.where(
            base["age_group4"].astype("string") == "19_32",
            "19_32",
            np.where(base["age_group4"].astype("string") == "50_77", "50_77", pd.NA),
        )
        base["age_extreme"] = pd.Series(base["age_extreme"], dtype="string")
        base = set_orders(base)
        covs = choose_covariates(base, include_country=include_country)

        for _, rr in subreg.iterrows():
            feat = str(rr["feature_name"])
            col = f"frac__{family}__{feat}"
            if col not in base.columns:
                continue
            tmp0 = base.copy()
            tmp0["y"] = bounded_logit(pd.to_numeric(tmp0[col], errors="coerce"))

            # binary
            tmp = tmp0[tmp0["age_group2"].notna()].copy()
            if len(tmp) >= MIN_DONORS_FOR_MODEL and tmp["age_group2"].astype("string").nunique(dropna=True) == 2:
                group_counts = tmp["age_group2"].astype("string").value_counts(dropna=True)
                if all(int(group_counts.get(g, 0)) >= MIN_DONORS_PER_GROUP for g in AGE2_ORDER):
                    rhs = "C(age_group2)" + (" + " + " + ".join(covs) if covs else "")
                    fit = fit_ols_endpoint(tmp, "y", rhs)
                    coef = se = pval = np.nan
                    if fit.get("model_status") == "ok":
                        term = find_first_term(pd.Index(fit["params"].keys()), ["old_50plus", "T.old_50plus"])
                        if term is not None:
                            coef = float(fit["params"].get(term, np.nan))
                            se = float(fit["bse"].get(term, np.nan))
                            pval = float(fit["pvalues"].get(term, np.nan))
                    binary_rows.append({
                        "feature_name": feat,
                        "feature_family": family,
                        "age_lens": "binary_age_group2",
                        "transform": "bounded_logit",
                        "coef": coef,
                        "se": se,
                        "pvalue": pval,
                        "omnibus_pvalue": pval,
                        "direction": direction_label(coef),
                        "model_status": fit.get("model_status"),
                        "formula": fit.get("formula"),
                        "n_donors": fit.get("n_donors", np.nan),
                        "mean_fraction_default": rr.get("mean_default_fraction", np.nan),
                    })
                else:
                    binary_rows.append({
                        "feature_name": feat, "feature_family": family, "age_lens": "binary_age_group2", "transform": "bounded_logit", "model_status": "insufficient_group_sizes", "mean_fraction_default": rr.get("mean_default_fraction", np.nan)
                    })
            else:
                binary_rows.append({
                    "feature_name": feat, "feature_family": family, "age_lens": "binary_age_group2", "transform": "bounded_logit", "model_status": "insufficient_donors", "mean_fraction_default": rr.get("mean_default_fraction", np.nan)
                })

            # continuous
            tmp = tmp0[tmp0["age_years"].notna()].copy()
            if len(tmp) >= MIN_DONORS_FOR_MODEL and tmp["age_years"].nunique(dropna=True) >= 10:
                rhs = "age_years" + (" + " + " + ".join(covs) if covs else "")
                fit = fit_ols_endpoint(tmp, "y", rhs)
                coef = se = pval = np.nan
                if fit.get("model_status") == "ok":
                    coef = float(fit["params"].get("age_years", np.nan))
                    se = float(fit["bse"].get("age_years", np.nan))
                    pval = float(fit["pvalues"].get("age_years", np.nan))
                cont_rows.append({
                    "feature_name": feat,
                    "feature_family": family,
                    "age_lens": "continuous_age_years",
                    "transform": "bounded_logit",
                    "coef": coef,
                    "se": se,
                    "pvalue": pval,
                    "omnibus_pvalue": pval,
                    "direction": direction_label(coef),
                    "model_status": fit.get("model_status"),
                    "formula": fit.get("formula"),
                    "n_donors": fit.get("n_donors", np.nan),
                    "mean_fraction_default": rr.get("mean_default_fraction", np.nan),
                })
            else:
                cont_rows.append({
                    "feature_name": feat, "feature_family": family, "age_lens": "continuous_age_years", "transform": "bounded_logit", "model_status": "insufficient_donors", "mean_fraction_default": rr.get("mean_default_fraction", np.nan)
                })

            # age4
            tmp = tmp0[tmp0["age_group4"].notna()].copy()
            if len(tmp) >= MIN_DONORS_FOR_MODEL and tmp["age_group4"].astype("string").nunique(dropna=True) >= 3:
                rhs_age = "C(age_group4)"
                rhs_full = rhs_age + (" + " + " + ".join(covs) if covs else "")
                fit = fit_ols_endpoint(tmp, "y", rhs_full)
                reduced_rhs = " + ".join(covs) if covs else "1"
                omnibus_p = compare_models_pvalue(f"y ~ {rhs_full}", f"y ~ {reduced_rhs}", tmp)
                coef = se = pval = np.nan
                if fit.get("model_status") == "ok":
                    term = find_first_term(pd.Index(fit["params"].keys()), ["50_77", "T.50_77"])
                    if term is not None:
                        coef = float(fit["params"].get(term, np.nan))
                        se = float(fit["bse"].get(term, np.nan))
                        pval = float(fit["pvalues"].get(term, np.nan))
                age4_rows.append({
                    "feature_name": feat,
                    "feature_family": family,
                    "age_lens": "age_group4",
                    "transform": "bounded_logit",
                    "coef": coef,
                    "se": se,
                    "pvalue": pval,
                    "omnibus_pvalue": omnibus_p,
                    "direction": direction_label(coef),
                    "model_status": fit.get("model_status"),
                    "formula": fit.get("formula"),
                    "n_donors": fit.get("n_donors", np.nan),
                    "mean_fraction_default": rr.get("mean_default_fraction", np.nan),
                })
            else:
                age4_rows.append({
                    "feature_name": feat, "feature_family": family, "age_lens": "age_group4", "transform": "bounded_logit", "model_status": "insufficient_donors", "mean_fraction_default": rr.get("mean_default_fraction", np.nan)
                })

            # extreme
            tmp = tmp0[tmp0["age_extreme"].notna()].copy()
            if len(tmp) >= MIN_DONORS_FOR_MODEL and tmp["age_extreme"].astype("string").nunique(dropna=True) == 2:
                group_counts = tmp["age_extreme"].astype("string").value_counts(dropna=True)
                if all(int(group_counts.get(g, 0)) >= MIN_DONORS_PER_GROUP for g in EXTREME_BINS):
                    rhs = "C(age_extreme)" + (" + " + " + ".join(covs) if covs else "")
                    fit = fit_ols_endpoint(tmp, "y", rhs)
                    coef = se = pval = np.nan
                    if fit.get("model_status") == "ok":
                        term = find_first_term(pd.Index(fit["params"].keys()), ["50_77", "T.50_77"])
                        if term is not None:
                            coef = float(fit["params"].get(term, np.nan))
                            se = float(fit["bse"].get(term, np.nan))
                            pval = float(fit["pvalues"].get(term, np.nan))
                    extreme_rows.append({
                        "feature_name": feat,
                        "feature_family": family,
                        "age_lens": "extreme_19_32_vs_50_77",
                        "transform": "bounded_logit",
                        "coef": coef,
                        "se": se,
                        "pvalue": pval,
                        "omnibus_pvalue": pval,
                        "direction": direction_label(coef),
                        "model_status": fit.get("model_status"),
                        "formula": fit.get("formula"),
                        "n_donors": fit.get("n_donors", np.nan),
                        "mean_fraction_default": rr.get("mean_default_fraction", np.nan),
                    })
                else:
                    extreme_rows.append({
                        "feature_name": feat, "feature_family": family, "age_lens": "extreme_19_32_vs_50_77", "transform": "bounded_logit", "model_status": "insufficient_group_sizes", "mean_fraction_default": rr.get("mean_default_fraction", np.nan)
                    })
            else:
                extreme_rows.append({
                    "feature_name": feat, "feature_family": family, "age_lens": "extreme_19_32_vs_50_77", "transform": "bounded_logit", "model_status": "insufficient_donors", "mean_fraction_default": rr.get("mean_default_fraction", np.nan)
                })

    out_bin = ensure_columns(pd.DataFrame(binary_rows), COMPOSITION_MODEL_COLS)
    out_cont = ensure_columns(pd.DataFrame(cont_rows), COMPOSITION_MODEL_COLS)
    out_age4 = ensure_columns(pd.DataFrame(age4_rows), COMPOSITION_MODEL_COLS)
    out_ext = ensure_columns(pd.DataFrame(extreme_rows), COMPOSITION_MODEL_COLS)
    for df in [out_bin, out_cont, out_age4, out_ext]:
        df["fdr_bh"] = benjamini_hochberg(df["omnibus_pvalue"] if "age_group4" in df["age_lens"].astype(str).unique() else df["pvalue"])
    return out_bin, out_cont, out_age4, out_ext

# =========================
# GLOBAL TESTS
# =========================
def run_global_composition_tests(feature_registry: pd.DataFrame, wide_mats: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for family, wide in wide_mats.items():
        reg = feature_registry[(feature_registry["feature_family"] == family) & feature_registry["retain_for_modeling_default"].fillna(False)].copy()
        features = [str(x) for x in reg["feature_name"].tolist() if f"frac__{family}__{x}" in wide.columns]
        if len(features) < 2:
            rows.extend([
                {
                    "feature_family": family,
                    "age_lens": age_lens,
                    "distance_metric": "euclidean_clr",
                    "n_donors": 0,
                    "permanova_status": "insufficient_features",
                    "permanova_pvalue": np.nan,
                    "permanova_stat": np.nan,
                    "permanova_r2": np.nan,
                    "permdisp_status": "insufficient_features",
                    "permdisp_pvalue": np.nan,
                    "permdisp_stat": np.nan,
                }
                for age_lens in ["binary_age_group2", "age_group4", "extreme_19_32_vs_50_77"]
            ])
            continue
        include_flag = pick_include_flag(family)
        base = wide.copy()
        if include_flag in base.columns:
            base = base[base[include_flag].fillna(False)].copy()
        base["age_extreme"] = np.where(
            base["age_group4"].astype("string") == "19_32",
            "19_32",
            np.where(base["age_group4"].astype("string") == "50_77", "50_77", pd.NA),
        )
        base["age_extreme"] = pd.Series(base["age_extreme"], dtype="string")
        base = set_orders(base)
        frac_cols = [f"frac__{family}__{x}" for x in features]

        for age_lens, group_col in [
            ("binary_age_group2", "age_group2"),
            ("age_group4", "age_group4"),
            ("extreme_19_32_vs_50_77", "age_extreme"),
        ]:
            tmp = base[base[group_col].notna()].copy()
            tmp = tmp[[group_col] + frac_cols + ["donor_id"]].dropna(subset=frac_cols, how="all")
            if group_col == "age_extreme":
                need_n_groups = 2
            elif group_col == "age_group2":
                need_n_groups = 2
            else:
                need_n_groups = 3
            if len(tmp) < MIN_DONORS_FOR_MODEL or tmp[group_col].astype("string").nunique(dropna=True) < need_n_groups:
                rows.append({
                    "feature_family": family,
                    "age_lens": age_lens,
                    "distance_metric": "euclidean_clr",
                    "n_donors": int(tmp["donor_id"].nunique()) if "donor_id" in tmp.columns else 0,
                    "permanova_status": "insufficient_donors",
                    "permanova_pvalue": np.nan,
                    "permanova_stat": np.nan,
                    "permanova_r2": np.nan,
                    "permdisp_status": "insufficient_donors",
                    "permdisp_pvalue": np.nan,
                    "permdisp_stat": np.nan,
                })
                continue
            x = clr_transform(tmp[frac_cols]).to_numpy(dtype=float)
            g = tmp[group_col].astype("string").to_numpy()
            try:
                perm = permanova_one_factor(x, g)
                disp = permdisp_one_factor(x, g)
            except Exception as e:
                rows.append({
                    "feature_family": family,
                    "age_lens": age_lens,
                    "distance_metric": "euclidean_clr",
                    "n_donors": int(tmp["donor_id"].nunique()),
                    "permanova_status": f"failed:{type(e).__name__}",
                    "permanova_pvalue": np.nan,
                    "permanova_stat": np.nan,
                    "permanova_r2": np.nan,
                    "permdisp_status": f"failed:{type(e).__name__}",
                    "permdisp_pvalue": np.nan,
                    "permdisp_stat": np.nan,
                })
                continue
            rows.append({
                "feature_family": family,
                "age_lens": age_lens,
                "distance_metric": "euclidean_clr",
                "n_donors": int(tmp["donor_id"].nunique()),
                "permanova_status": perm.get("status"),
                "permanova_pvalue": perm.get("pvalue", np.nan),
                "permanova_stat": perm.get("stat", np.nan),
                "permanova_r2": perm.get("r2", np.nan),
                "permdisp_status": disp.get("status"),
                "permdisp_pvalue": disp.get("pvalue", np.nan),
                "permdisp_stat": disp.get("stat", np.nan),
            })
    return ensure_columns(pd.DataFrame(rows), GLOBAL_COLS)

# =========================
# DESCRIPTIVE TABLES
# =========================
def build_scalar_descriptives(donor_feature_matrix: pd.DataFrame, scalar_features: list[str], group_col: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for feature in scalar_features:
        family = infer_scalar_feature_family(feature)
        include_flag = pick_include_flag(family)
        df = donor_feature_matrix.copy()
        if include_flag in df.columns:
            df = df[df[include_flag].fillna(False)].copy()
        df = df[df[group_col].notna()].copy()
        if feature not in df.columns:
            continue
        for grp, sub in df.groupby(group_col, observed=False):
            vals = pd.to_numeric(sub[feature], errors="coerce")
            rows.append({
                "feature_name": feature,
                "feature_family": family,
                "group_col": group_col,
                "group": str(grp),
                "n_donors": int(sub["donor_id"].nunique()),
                "mean": float(vals.mean()) if vals.notna().any() else np.nan,
                "median": float(vals.median()) if vals.notna().any() else np.nan,
                "sd": float(vals.std(ddof=1)) if vals.notna().sum() > 1 else np.nan,
                "q25": float(vals.quantile(0.25)) if vals.notna().any() else np.nan,
                "q75": float(vals.quantile(0.75)) if vals.notna().any() else np.nan,
            })
    return pd.DataFrame(rows)


def build_composition_descriptives(long_mats: dict[str, pd.DataFrame], feature_registry: pd.DataFrame, group_col: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    reg = feature_registry.copy()
    for family, long_df in long_mats.items():
        keep = reg[(reg["feature_family"] == family) & reg["retain_for_modeling_default"].fillna(False)]["feature_name"].astype(str).tolist()
        if not keep:
            continue
        include_flag = pick_include_flag(family)
        df = long_df.copy()
        if include_flag in df.columns:
            df = df[df[include_flag].fillna(False)].copy()
        df = df[df[group_col].notna() & df["feature_name"].astype(str).isin(keep)].copy()
        for (feat, grp), sub in df.groupby(["feature_name", group_col], observed=False):
            vals = pd.to_numeric(sub["fraction"], errors="coerce")
            rows.append({
                "feature_name": str(feat),
                "feature_family": family,
                "group_col": group_col,
                "group": str(grp),
                "n_donors": int(sub["donor_id"].nunique()),
                "mean_fraction": float(vals.mean()) if vals.notna().any() else np.nan,
                "median_fraction": float(vals.median()) if vals.notna().any() else np.nan,
                "q25_fraction": float(vals.quantile(0.25)) if vals.notna().any() else np.nan,
                "q75_fraction": float(vals.quantile(0.75)) if vals.notna().any() else np.nan,
                "mean_count": float(pd.to_numeric(sub["n_cells"], errors="coerce").mean()) if "n_cells" in sub.columns else np.nan,
            })
    return pd.DataFrame(rows)

# =========================
# EVIDENCE SUMMARY
# =========================
def build_evidence_summary(
    scalar_binary: pd.DataFrame,
    scalar_cont: pd.DataFrame,
    comp_binary: pd.DataFrame,
    comp_cont: pd.DataFrame,
    global_tests: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    def _summarize_pair(bin_df: pd.DataFrame, cont_df: pd.DataFrame, analysis_family: str) -> None:
        feats = sorted(set(bin_df["feature_name"].astype(str)).union(set(cont_df["feature_name"].astype(str))))
        for feat in feats:
            rb = bin_df[bin_df["feature_name"].astype(str) == feat]
            rc = cont_df[cont_df["feature_name"].astype(str) == feat]
            b = rb.iloc[0] if len(rb) else pd.Series(dtype=object)
            c = rc.iloc[0] if len(rc) else pd.Series(dtype=object)
            robust = (
                pd.notna(b.get("fdr_bh")) and float(b.get("fdr_bh")) < 0.05 and
                pd.notna(c.get("fdr_bh")) and float(c.get("fdr_bh")) < 0.05 and
                str(b.get("direction")) == str(c.get("direction")) and
                str(b.get("direction")) in {"higher", "lower"}
            )
            supportive = (
                (pd.notna(b.get("fdr_bh")) and float(b.get("fdr_bh")) < 0.05) or
                (pd.notna(c.get("fdr_bh")) and float(c.get("fdr_bh")) < 0.05)
            )
            rows.append({
                "analysis_family": analysis_family,
                "feature_name": feat,
                "feature_family": b.get("feature_family", c.get("feature_family", np.nan)),
                "binary_fdr_bh": b.get("fdr_bh", np.nan),
                "binary_direction": b.get("direction", "NA"),
                "continuous_fdr_bh": c.get("fdr_bh", np.nan),
                "continuous_direction": c.get("direction", "NA"),
                "evidence_label": "robust_concordant" if robust else ("supportive_single_lens" if supportive else "not_supported"),
            })

    _summarize_pair(scalar_binary, scalar_cont, "scalar")
    _summarize_pair(comp_binary, comp_cont, "composition_feature")

    g = global_tests.copy()
    for fam in sorted(g["feature_family"].astype(str).unique()):
        sub = g[g["feature_family"].astype(str) == fam].copy()
        age2 = sub[sub["age_lens"] == "binary_age_group2"]
        age4 = sub[sub["age_lens"] == "age_group4"]
        rows.append({
            "analysis_family": "global_composition",
            "feature_name": fam,
            "feature_family": fam,
            "binary_fdr_bh": age2["permanova_pvalue"].iloc[0] if len(age2) else np.nan,
            "binary_direction": "NA",
            "continuous_fdr_bh": np.nan,
            "continuous_direction": "NA",
            "evidence_label": "global_shift_detected" if ((len(age2) and pd.notna(age2["permanova_pvalue"].iloc[0]) and float(age2["permanova_pvalue"].iloc[0]) < 0.05) or (len(age4) and pd.notna(age4["permanova_pvalue"].iloc[0]) and float(age4["permanova_pvalue"].iloc[0]) < 0.05)) else "global_shift_not_detected",
        })

    return pd.DataFrame(rows)

# =========================
# FIGURES
# =========================
def plot_box_agegroup2(df: pd.DataFrame, value_col: str, out_path: Path, title: str) -> None:
    sub = df[df["age_group2"].notna() & pd.to_numeric(df[value_col], errors="coerce").notna()].copy()
    if sub.empty:
        return
    vals = [pd.to_numeric(sub.loc[sub["age_group2"].astype("string") == grp, value_col], errors="coerce").dropna().to_numpy() for grp in AGE2_ORDER]
    if not any(len(x) for x in vals):
        return
    plt.figure(figsize=(5, 4))
    plt.boxplot(vals, tick_labels=AGE2_ORDER)
    plt.ylabel(value_col)
    plt.title(title)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_scatter_continuous(df: pd.DataFrame, value_col: str, out_path: Path, title: str) -> None:
    sub = df[df["age_years"].notna() & pd.to_numeric(df[value_col], errors="coerce").notna()].copy()
    if sub.empty:
        return
    x = pd.to_numeric(sub["age_years"], errors="coerce")
    y = pd.to_numeric(sub[value_col], errors="coerce")
    plt.figure(figsize=(5, 4))
    plt.scatter(x, y, s=14, alpha=0.7)
    if x.notna().sum() >= 2 and y.notna().sum() >= 2:
        try:
            coeff = np.polyfit(x.to_numpy(dtype=float), y.to_numpy(dtype=float), 1)
            xx = np.linspace(float(x.min()), float(x.max()), 100)
            yy = coeff[0] * xx + coeff[1]
            plt.plot(xx, yy)
        except Exception:
            pass
    plt.xlabel("age_years")
    plt.ylabel(value_col)
    plt.title(title)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_effect_heatmap(model_df: pd.DataFrame, out_path: Path, title: str) -> None:
    sub = model_df[(model_df["model_status"] == "ok") & model_df["fdr_bh"].notna()].copy()
    if sub.empty:
        return
    sub["signed_score"] = -np.log10(sub["fdr_bh"].clip(lower=1e-300)) * np.sign(pd.to_numeric(sub["coef"], errors="coerce").fillna(0.0))
    families = [x for x in ["isotype", "heavy_v_family", "heavy_j_gene", "light_v_family", "light_j_gene"] if x in sub["feature_family"].astype(str).unique()]
    if not families:
        return
    sub = sub[sub["feature_family"].astype(str).isin(families)].copy()
    matrix = sub.pivot_table(index="feature_name", columns="feature_family", values="signed_score", aggfunc="mean").fillna(0.0)
    if matrix.empty:
        return
    plt.figure(figsize=(max(5, 1.4 * matrix.shape[1]), max(5, 0.22 * matrix.shape[0])))
    plt.imshow(matrix.to_numpy(dtype=float), aspect="auto")
    plt.xticks(range(matrix.shape[1]), matrix.columns, rotation=45, ha="right")
    plt.yticks(range(matrix.shape[0]), matrix.index)
    plt.colorbar(label="signed -log10(FDR)")
    plt.title(title)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()

# =========================
# MAIN
# =========================
def main() -> None:
    args = parse_args()
    setup_logging()

    out_dir = args.out_dir
    fig_dir = out_dir / "figures"

    logging.info("Starting Script 18: primary age modeling for BCR repertoire")
    logging.info("Input directory: %s", args.in_dir)
    logging.info("Output directory: %s", out_dir)

    donor_feature_matrix, feature_registry, model_feature_sets, long_mats, wide_mats = load_inputs(args.in_dir)
    logging.info("Loaded donor feature matrix: %s donors", f"{donor_feature_matrix['donor_id'].nunique():,}")
    logging.info("Loaded feature registry rows: %s", f"{len(feature_registry):,}")

    scalar_features = collect_scalar_features(donor_feature_matrix, model_feature_sets)
    logging.info("Scalar features selected for modeling: %s", len(scalar_features))

    scalar_bin, scalar_cont, scalar_age4, scalar_ext = build_scalar_model_rows(
        donor_feature_matrix=donor_feature_matrix,
        scalar_features=scalar_features,
        include_country=args.include_country_in_model,
    )
    comp_bin, comp_cont, comp_age4, comp_ext = build_composition_model_rows(
        feature_registry=feature_registry,
        wide_mats=wide_mats,
        include_country=args.include_country_in_model,
    )
    global_tests = run_global_composition_tests(feature_registry, wide_mats)

    scalar_desc_age2 = build_scalar_descriptives(donor_feature_matrix, scalar_features, "age_group2")
    scalar_desc_age4 = build_scalar_descriptives(donor_feature_matrix, scalar_features, "age_group4")
    comp_desc_age2 = build_composition_descriptives(long_mats, feature_registry, "age_group2")
    comp_desc_age4 = build_composition_descriptives(long_mats, feature_registry, "age_group4")

    evidence = build_evidence_summary(
        scalar_binary=scalar_bin,
        scalar_cont=scalar_cont,
        comp_binary=comp_bin,
        comp_cont=comp_cont,
        global_tests=global_tests,
    )

    summary = {
        "n_donors_total": int(donor_feature_matrix["donor_id"].nunique()),
        "n_scalar_features_modeled": int(len(scalar_features)),
        "n_scalar_binary_ok": int((scalar_bin["model_status"] == "ok").sum()) if len(scalar_bin) else 0,
        "n_scalar_continuous_ok": int((scalar_cont["model_status"] == "ok").sum()) if len(scalar_cont) else 0,
        "n_comp_binary_ok": int((comp_bin["model_status"] == "ok").sum()) if len(comp_bin) else 0,
        "n_comp_continuous_ok": int((comp_cont["model_status"] == "ok").sum()) if len(comp_cont) else 0,
        "n_global_tests": int(len(global_tests)),
        "global_families_tested": sorted(global_tests["feature_family"].astype(str).unique().tolist()) if len(global_tests) else [],
        "outputs": {
            "scalar_descriptive_agegroup2": "bcr_age_descriptive_scalar_agegroup2",
            "scalar_descriptive_agegroup4": "bcr_age_descriptive_scalar_agegroup4",
            "composition_descriptive_agegroup2": "bcr_age_descriptive_composition_agegroup2",
            "composition_descriptive_agegroup4": "bcr_age_descriptive_composition_agegroup4",
            "scalar_binary": "bcr_age_models_scalar_binary",
            "scalar_continuous": "bcr_age_models_scalar_continuous",
            "scalar_agegroup4": "bcr_age_models_scalar_agegroup4",
            "scalar_extreme": "bcr_age_models_scalar_extreme",
            "composition_binary": "bcr_age_models_composition_binary",
            "composition_continuous": "bcr_age_models_composition_continuous",
            "composition_agegroup4": "bcr_age_models_composition_agegroup4",
            "composition_extreme": "bcr_age_models_composition_extreme",
            "global_tests": "bcr_age_global_composition_tests",
            "evidence_summary": "bcr_age_primary_evidence_summary",
            "summary_json": "bcr_age_primary_summary.json",
        },
    }

    save_table(scalar_desc_age2, out_dir / "bcr_age_descriptive_scalar_agegroup2")
    save_table(scalar_desc_age4, out_dir / "bcr_age_descriptive_scalar_agegroup4")
    save_table(comp_desc_age2, out_dir / "bcr_age_descriptive_composition_agegroup2")
    save_table(comp_desc_age4, out_dir / "bcr_age_descriptive_composition_agegroup4")

    save_table(scalar_bin, out_dir / "bcr_age_models_scalar_binary")
    save_table(scalar_cont, out_dir / "bcr_age_models_scalar_continuous")
    save_table(scalar_age4, out_dir / "bcr_age_models_scalar_agegroup4")
    save_table(scalar_ext, out_dir / "bcr_age_models_scalar_extreme")

    save_table(comp_bin, out_dir / "bcr_age_models_composition_binary")
    save_table(comp_cont, out_dir / "bcr_age_models_composition_continuous")
    save_table(comp_age4, out_dir / "bcr_age_models_composition_agegroup4")
    save_table(comp_ext, out_dir / "bcr_age_models_composition_extreme")

    save_table(global_tests, out_dir / "bcr_age_global_composition_tests")
    save_table(evidence, out_dir / "bcr_age_primary_evidence_summary")
    write_json(summary, out_dir / "bcr_age_primary_summary.json")

    if args.make_figures:
        if "isotype_switched_fraction" in donor_feature_matrix.columns:
            plot_box_agegroup2(
                donor_feature_matrix[donor_feature_matrix.get("aim3_v1_age_include_isotype_default", pd.Series(False, index=donor_feature_matrix.index)).fillna(False)].copy(),
                value_col="isotype_switched_fraction",
                out_path=fig_dir / "mod_isotype_switched_fraction_agegroup2.png",
                title="Switched fraction by age group",
            )
            plot_scatter_continuous(
                donor_feature_matrix[donor_feature_matrix.get("aim3_v1_age_include_isotype_default", pd.Series(False, index=donor_feature_matrix.index)).fillna(False)].copy(),
                value_col="isotype_switched_fraction",
                out_path=fig_dir / "mod_isotype_switched_fraction_continuous_age.png",
                title="Switched fraction across age",
            )
        if "clone_bridge_normalized_shannon" in donor_feature_matrix.columns:
            plot_box_agegroup2(
                donor_feature_matrix[donor_feature_matrix.get("aim3_v1_age_include_clone_bridge_default", pd.Series(False, index=donor_feature_matrix.index)).fillna(False)].copy(),
                value_col="clone_bridge_normalized_shannon",
                out_path=fig_dir / "mod_clonebridge_normalized_shannon_agegroup2.png",
                title="Clone-bridge normalized Shannon by age group",
            )
        plot_effect_heatmap(
            model_df=comp_cont,
            out_path=fig_dir / "mod_composition_continuous_effect_heatmap.png",
            title="Continuous-age composition effects",
        )

    logging.info("Saved descriptive tables, scalar models, composition models, global tests, evidence summary, and JSON summary.")
    logging.info(
        "Model-ready rows: scalar_binary=%s, scalar_cont=%s, comp_binary=%s, comp_cont=%s",
        len(scalar_bin), len(scalar_cont), len(comp_bin), len(comp_cont),
    )


if __name__ == "__main__":
    main()