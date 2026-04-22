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
    from scipy.spatial.distance import pdist, squareform, cdist
    SCIPY_AVAILABLE = True
except Exception:
    SCIPY_AVAILABLE = False

try:
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    from statsmodels.stats.multitest import multipletests
    STATSMODELS_AVAILABLE = True
except Exception:
    STATSMODELS_AVAILABLE = False

# =========================
# CONFIG
# =========================
DEFAULT_IN_DIR = Path("/mnt/18T/chibao/atlas/data/06_phase2_bcell_aim2_subtype_composition_hardened")
DEFAULT_OUT_DIR = Path("/mnt/18T/chibao/atlas/data/06_phase2_bcell_aim2_subtype_composition_highconf")

AGE2_ORDER = ["young_under50", "old_50plus"]
AGE4_ORDER = ["19_32", "33_40", "41_49", "50_77"]
EXTREME_BINS = ["19_32", "50_77"]

ALL_LOCKED_B_SUBTYPES = [
    "naive_B",
    "memory_B_IGHMhi",
    "memory_B_IGHMlo",
    "memory_B_unknown",
    "atypical_B",
    "B_unknown",
]
HIGHCONF_SUBTYPES = [
    "naive_B",
    "memory_B_IGHMhi",
    "memory_B_IGHMlo",
    "atypical_B",
]
EXCLUDED_SUBTYPES = ["memory_B_unknown", "B_unknown"]

SMOOTHING_COUNT = 0.5
CLR_PSEUDOCOUNT = 0.5
PERMUTATIONS = 999
MIN_DONORS_FOR_MODEL = 20
MIN_HIGHCONF_B_PER_DONOR = 20

SCREEN_MODEL_COLS = [
    "subtype", "analysis_family", "age_lens", "coef", "se", "pvalue",
    "fdr_bh", "direction", "model_status", "formula", "n_donors",
    "pearson_dispersion", "overdispersed_flag"
]
EMPLOGIT_MODEL_COLS = [
    "subtype", "analysis_family", "age_lens", "coef", "se", "pvalue",
    "fdr_bh", "direction", "model_status", "formula", "n_donors", "r2"
]
PBMC_MODEL_COLS = [
    "subtype", "analysis_family", "endpoint", "coef", "se", "pvalue",
    "fdr_bh", "direction", "model_status", "formula", "n_donors", "r2"
]
INTERACTION_COLS = [
    "subtype", "analysis_family", "coef", "se", "pvalue", "fdr_bh",
    "direction", "model_status", "formula", "n_donors", "r2"
]
RETENTION_MODEL_COLS = [
    "analysis_family", "age_lens", "coef", "se", "pvalue", "fdr_bh",
    "direction", "model_status", "formula", "n_donors", "r2"
]
GLOBAL_COLS = [
    "analysis_family", "test_label", "distance_metric", "n_donors",
    "permanova_status", "permanova_pvalue", "permanova_stat", "permanova_r2",
    "permdisp_status", "permdisp_pvalue", "permdisp_stat"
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


def load_any_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix in {".csv", ".gz"}:
        return pd.read_csv(path)
    if path.with_suffix(".parquet").exists():
        return pd.read_parquet(path.with_suffix(".parquet"))
    if path.with_suffix(".csv.gz").exists():
        return pd.read_csv(path.with_suffix(".csv.gz"))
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


def ensure_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    numeric_like = {
        "coef", "se", "pvalue", "fdr_bh", "r2", "pearson_dispersion",
        "permanova_pvalue", "permanova_stat", "permanova_r2",
        "permdisp_pvalue", "permdisp_stat", "n_donors"
    }
    for col in columns:
        if col not in out.columns:
            out[col] = pd.Series(dtype="float64" if col in numeric_like else "object")
    return out[columns]

# =========================
# HELPERS
# =========================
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


def set_categorical_orders(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "age_group2" in out.columns:
        out["age_group2"] = pd.Categorical(out["age_group2"], categories=AGE2_ORDER, ordered=True)
    if "age_group4" in out.columns:
        out["age_group4"] = pd.Categorical(out["age_group4"], categories=AGE4_ORDER, ordered=True)
    return out


def empirical_logit(count: pd.Series, denom: pd.Series, pseudo: float = SMOOTHING_COUNT) -> pd.Series:
    c = pd.to_numeric(count, errors="coerce")
    d = pd.to_numeric(denom, errors="coerce")
    p = (c + pseudo) / (d - c + pseudo)
    return np.log(p)


def clr_transform(comp: pd.DataFrame, pseudocount: float = CLR_PSEUDOCOUNT) -> pd.DataFrame:
    x = comp.astype(float).copy() + pseudocount
    x = x.div(x.sum(axis=1), axis=0)
    gmean = np.exp(np.log(x).mean(axis=1))
    return np.log(x.div(gmean, axis=0))


def safe_log10_prop(count: pd.Series, denom: pd.Series, pseudo: float = SMOOTHING_COUNT) -> pd.Series:
    c = pd.to_numeric(count, errors="coerce")
    d = pd.to_numeric(denom, errors="coerce")
    return np.log10((c + pseudo) / (d + 1.0))


def _extract_term(result: dict[str, Any], pattern: str) -> tuple[float, float, float]:
    params = result.get("params", {})
    bse = result.get("bse", {})
    pvalues = result.get("pvalues", {})
    term = next((k for k in params.keys() if pattern in str(k)), None)
    if term is None:
        return np.nan, np.nan, np.nan
    return float(params.get(term, np.nan)), float(bse.get(term, np.nan)), float(pvalues.get(term, np.nan))

# =========================
# MODELS
# =========================
def fit_weighted_binomial_screen(df: pd.DataFrame, count_col: str, denom_col: str, formula_rhs: str) -> dict[str, Any]:
    if not STATSMODELS_AVAILABLE:
        return {"model_status": "missing_statsmodels"}
    tmp = df[df[denom_col] > 0].copy()
    if len(tmp) < MIN_DONORS_FOR_MODEL:
        return {"model_status": "insufficient_donors"}
    tmp["y_prop"] = tmp[count_col] / tmp[denom_col]
    try:
        fit = smf.glm(
            formula=f"y_prop ~ {formula_rhs}",
            data=tmp,
            family=sm.families.Binomial(),
            freq_weights=tmp[denom_col],
        ).fit()
        pearson_dispersion = float(fit.pearson_chi2 / fit.df_resid) if fit.df_resid > 0 else np.nan
        return {
            "model_status": "ok",
            "formula": f"y_prop ~ {formula_rhs}",
            "n_donors": int(tmp["donor_id"].nunique()),
            "params": fit.params.to_dict(),
            "bse": fit.bse.to_dict(),
            "pvalues": fit.pvalues.to_dict(),
            "pearson_dispersion": pearson_dispersion,
            "overdispersed_flag": bool(pd.notna(pearson_dispersion) and pearson_dispersion > 1.5),
        }
    except Exception as e:
        return {"model_status": f"model_failed:{type(e).__name__}"}


def fit_empirical_logit_ols(df: pd.DataFrame, value_col: str, formula_rhs: str) -> dict[str, Any]:
    if not STATSMODELS_AVAILABLE:
        return {"model_status": "missing_statsmodels"}
    tmp = df[df[value_col].notna()].copy()
    if len(tmp) < MIN_DONORS_FOR_MODEL:
        return {"model_status": "insufficient_donors"}
    try:
        fit = smf.ols(formula=f"{value_col} ~ {formula_rhs}", data=tmp).fit(cov_type="HC3")
        return {
            "model_status": "ok",
            "formula": f"{value_col} ~ {formula_rhs}",
            "n_donors": int(tmp["donor_id"].nunique()),
            "params": fit.params.to_dict(),
            "bse": fit.bse.to_dict(),
            "pvalues": fit.pvalues.to_dict(),
            "r2": float(getattr(fit, "rsquared", np.nan)),
        }
    except Exception as e:
        return {"model_status": f"model_failed:{type(e).__name__}"}


def fit_logit_interaction(df: pd.DataFrame, value_col: str, formula_rhs: str) -> dict[str, Any]:
    return fit_empirical_logit_ols(df=df, value_col=value_col, formula_rhs=formula_rhs)

# =========================
# GLOBAL COMPOSITION TESTS
# =========================
def _distance_matrix_euclidean(x: np.ndarray) -> np.ndarray:
    if not SCIPY_AVAILABLE:
        raise RuntimeError("scipy is required for the custom PERMANOVA/PERMDISP implementation")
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
        ss_w = np.trace((I - H_perm) @ G)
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

# =========================
# BACKBONE BUILDING
# =========================
def build_highconf_backbone(backbone: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Accepts either the original Aim 2 backbone or the hardened backbone.
    Re-closures composition on the 4 high-confidence subtypes only.
    """
    required_cols = {
        "donor_id", "subtype", "subtype_count", "total_b_cells_fine_locked",
        "total_b_cells_major", "total_cells_all", "total_cells_no_platelet",
        "eligible_within_b_main", "age_years", "age_group2", "age_group4",
        "sex", "self_reported_ethnicity", "Country"
    }
    missing = sorted(required_cols - set(backbone.columns))
    if missing:
        raise ValueError(f"Backbone is missing required columns: {missing}")

    base = backbone.copy()
    base = set_categorical_orders(base)

    donor_meta_cols = [
        "donor_id", "age_years", "age_group2", "age_group4", "sex",
        "self_reported_ethnicity", "Country", "total_b_cells_fine_locked",
        "total_b_cells_major", "total_cells_all", "total_cells_no_platelet",
        "eligible_within_b_main"
    ]
    donor_meta = base[donor_meta_cols].drop_duplicates("donor_id").copy()

    high = base[base["subtype"].isin(HIGHCONF_SUBTYPES)].copy()
    high_counts = (
        high.groupby("donor_id", observed=False)["subtype_count"]
        .sum()
        .reset_index(name="total_b_cells_highconf")
    )
    donor_meta = donor_meta.merge(high_counts, on="donor_id", how="left")
    donor_meta["total_b_cells_highconf"] = donor_meta["total_b_cells_highconf"].fillna(0).astype(int)
    donor_meta["retained_fraction_of_original_fine_locked"] = np.where(
        donor_meta["total_b_cells_fine_locked"] > 0,
        donor_meta["total_b_cells_highconf"] / donor_meta["total_b_cells_fine_locked"],
        np.nan,
    )
    donor_meta["excluded_unknown_count"] = donor_meta["total_b_cells_fine_locked"] - donor_meta["total_b_cells_highconf"]
    donor_meta["eligible_within_b_highconf"] = donor_meta["total_b_cells_highconf"] >= MIN_HIGHCONF_B_PER_DONOR

    grid = pd.MultiIndex.from_product(
        [donor_meta["donor_id"].tolist(), HIGHCONF_SUBTYPES],
        names=["donor_id", "subtype"],
    ).to_frame(index=False)
    counts = high[["donor_id", "subtype", "subtype_count"]].copy()
    out = grid.merge(counts, on=["donor_id", "subtype"], how="left")
    out["subtype_count"] = out["subtype_count"].fillna(0).astype(int)
    out = out.merge(donor_meta, on="donor_id", how="left", validate="many_to_one")

    out["subtype_present"] = out["subtype_count"] > 0
    out["frac_within_b_highconf"] = np.where(
        out["total_b_cells_highconf"] > 0,
        out["subtype_count"] / out["total_b_cells_highconf"],
        np.nan,
    )
    out["emp_logit_within_b_highconf"] = empirical_logit(out["subtype_count"], out["total_b_cells_highconf"])
    out["log10_frac_among_pbmc_all"] = safe_log10_prop(out["subtype_count"], out["total_cells_all"])
    out["log10_frac_among_pbmc_no_platelet"] = safe_log10_prop(out["subtype_count"], out["total_cells_no_platelet"])

    donor_closure = (
        out[out["eligible_within_b_highconf"]]
        .groupby("donor_id", observed=False)["frac_within_b_highconf"]
        .sum()
        .reset_index(name="sum_within_b_highconf")
        .merge(
            donor_meta[[
                "donor_id", "age_years", "age_group2", "age_group4", "sex",
                "self_reported_ethnicity", "Country", "total_b_cells_fine_locked",
                "total_b_cells_highconf", "excluded_unknown_count",
                "retained_fraction_of_original_fine_locked", "eligible_within_b_highconf"
            ]],
            on="donor_id", how="left", validate="one_to_one"
        )
    )
    return set_categorical_orders(out), set_categorical_orders(donor_closure)


def build_highconf_subtype_qc(backbone_hc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    eligible = backbone_hc[backbone_hc["eligible_within_b_highconf"]].copy()
    for subtype, sub in eligible.groupby("subtype", observed=False):
        n_donors = int(sub["donor_id"].nunique())
        donors_nonzero = int(sub["subtype_present"].sum())
        prevalence = donors_nonzero / n_donors if n_donors else np.nan
        rows.append({
            "subtype": subtype,
            "n_donors": n_donors,
            "donors_nonzero": donors_nonzero,
            "prevalence": prevalence,
            "mean_count_per_donor": float(sub["subtype_count"].mean()),
            "median_count_per_donor": float(sub["subtype_count"].median()),
            "sparse_rule": "main_model",
            "eligible_main_model": True,
        })
    return pd.DataFrame(rows).sort_values("subtype").reset_index(drop=True)


def build_descriptive_summaries(backbone_hc: pd.DataFrame) -> pd.DataFrame:
    eligible = backbone_hc[backbone_hc["eligible_within_b_highconf"]].copy()
    age4 = (
        eligible.groupby(["subtype", "age_group4"], observed=False)
        .agg(
            n_donors=("donor_id", "nunique"),
            mean_frac_within_b=("frac_within_b_highconf", "mean"),
            median_frac_within_b=("frac_within_b_highconf", "median"),
            q25_frac_within_b=("frac_within_b_highconf", lambda x: x.quantile(0.25)),
            q75_frac_within_b=("frac_within_b_highconf", lambda x: x.quantile(0.75)),
            mean_count=("subtype_count", "mean"),
            mean_retained_fraction=("retained_fraction_of_original_fine_locked", "mean"),
        )
        .reset_index()
    )
    return age4

# =========================
# MAIN ANALYSIS BLOCKS
# =========================
def run_screen_and_confirmation_models(backbone_hc: pd.DataFrame, subtype_qc: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    eligible = backbone_hc[backbone_hc["eligible_within_b_highconf"]].copy()
    screen_rows = []
    confirm_rows = []

    for subtype in HIGHCONF_SUBTYPES:
        sub = eligible[eligible["subtype"] == subtype].copy()
        if subtype not in subtype_qc["subtype"].tolist():
            continue

        res_screen_cont = fit_weighted_binomial_screen(
            sub,
            count_col="subtype_count",
            denom_col="total_b_cells_highconf",
            formula_rhs="age_years + C(sex) + C(self_reported_ethnicity)",
        )
        coef, se, pval = _extract_term(res_screen_cont, "age_years")
        screen_rows.append({
            "subtype": subtype,
            "analysis_family": "screen_weighted_count_highconf",
            "age_lens": "continuous",
            "coef": coef,
            "se": se,
            "pvalue": pval,
            "direction": direction_label(coef),
            "model_status": res_screen_cont.get("model_status"),
            "formula": res_screen_cont.get("formula"),
            "n_donors": res_screen_cont.get("n_donors", np.nan),
            "pearson_dispersion": res_screen_cont.get("pearson_dispersion", np.nan),
            "overdispersed_flag": res_screen_cont.get("overdispersed_flag", False),
        })

        sub_ext = sub[sub["age_group4"].astype("string").isin(EXTREME_BINS)].copy()
        res_screen_ext = fit_weighted_binomial_screen(
            sub_ext,
            count_col="subtype_count",
            denom_col="total_b_cells_highconf",
            formula_rhs="C(age_group4, Treatment(reference='19_32')) + C(sex) + C(self_reported_ethnicity)",
        )
        coef, se, pval = _extract_term(res_screen_ext, "50_77")
        screen_rows.append({
            "subtype": subtype,
            "analysis_family": "screen_weighted_count_highconf",
            "age_lens": "extreme_19_32_vs_50_77",
            "coef": coef,
            "se": se,
            "pvalue": pval,
            "direction": direction_label(coef),
            "model_status": res_screen_ext.get("model_status"),
            "formula": res_screen_ext.get("formula"),
            "n_donors": res_screen_ext.get("n_donors", np.nan),
            "pearson_dispersion": res_screen_ext.get("pearson_dispersion", np.nan),
            "overdispersed_flag": res_screen_ext.get("overdispersed_flag", False),
        })

        res_conf_cont = fit_empirical_logit_ols(
            sub,
            value_col="emp_logit_within_b_highconf",
            formula_rhs="age_years + C(sex) + C(self_reported_ethnicity)",
        )
        coef, se, pval = _extract_term(res_conf_cont, "age_years")
        confirm_rows.append({
            "subtype": subtype,
            "analysis_family": "confirm_empirical_logit_highconf",
            "age_lens": "continuous",
            "coef": coef,
            "se": se,
            "pvalue": pval,
            "direction": direction_label(coef),
            "model_status": res_conf_cont.get("model_status"),
            "formula": res_conf_cont.get("formula"),
            "n_donors": res_conf_cont.get("n_donors", np.nan),
            "r2": res_conf_cont.get("r2", np.nan),
        })

        res_conf_ext = fit_empirical_logit_ols(
            sub_ext,
            value_col="emp_logit_within_b_highconf",
            formula_rhs="C(age_group4, Treatment(reference='19_32')) + C(sex) + C(self_reported_ethnicity)",
        )
        coef, se, pval = _extract_term(res_conf_ext, "50_77")
        confirm_rows.append({
            "subtype": subtype,
            "analysis_family": "confirm_empirical_logit_highconf",
            "age_lens": "extreme_19_32_vs_50_77",
            "coef": coef,
            "se": se,
            "pvalue": pval,
            "direction": direction_label(coef),
            "model_status": res_conf_ext.get("model_status"),
            "formula": res_conf_ext.get("formula"),
            "n_donors": res_conf_ext.get("n_donors", np.nan),
            "r2": res_conf_ext.get("r2", np.nan),
        })

    screen_df = ensure_columns(pd.DataFrame(screen_rows), SCREEN_MODEL_COLS)
    confirm_df = ensure_columns(pd.DataFrame(confirm_rows), EMPLOGIT_MODEL_COLS)
    if len(screen_df):
        screen_df["fdr_bh"] = benjamini_hochberg(screen_df["pvalue"])
    if len(confirm_df):
        confirm_df["fdr_bh"] = benjamini_hochberg(confirm_df["pvalue"])
    return screen_df, confirm_df


def run_secondary_pbmc_models(backbone_hc: pd.DataFrame) -> pd.DataFrame:
    eligible = backbone_hc[backbone_hc["eligible_within_b_highconf"]].copy()
    rows = []
    for subtype in HIGHCONF_SUBTYPES:
        sub = eligible[eligible["subtype"] == subtype].copy()
        for value_col, endpoint in [
            ("log10_frac_among_pbmc_all", "among_pbmc_all"),
            ("log10_frac_among_pbmc_no_platelet", "among_pbmc_no_platelet"),
        ]:
            res = fit_empirical_logit_ols(
                sub,
                value_col=value_col,
                formula_rhs="age_years + C(sex) + C(self_reported_ethnicity)",
            )
            coef, se, pval = _extract_term(res, "age_years")
            rows.append({
                "subtype": subtype,
                "analysis_family": "secondary_pbmc_log10_hc3_highconf",
                "endpoint": endpoint,
                "coef": coef,
                "se": se,
                "pvalue": pval,
                "direction": direction_label(coef),
                "model_status": res.get("model_status"),
                "formula": res.get("formula"),
                "n_donors": res.get("n_donors", np.nan),
                "r2": res.get("r2", np.nan),
            })
    out = ensure_columns(pd.DataFrame(rows), PBMC_MODEL_COLS)
    if len(out):
        out["fdr_bh"] = benjamini_hochberg(out["pvalue"])
    return out


def run_interaction_models(backbone_hc: pd.DataFrame) -> pd.DataFrame:
    eligible = backbone_hc[backbone_hc["eligible_within_b_highconf"]].copy()
    rows = []
    for subtype in HIGHCONF_SUBTYPES:
        sub = eligible[eligible["subtype"] == subtype].copy()
        res = fit_logit_interaction(
            sub,
            value_col="emp_logit_within_b_highconf",
            formula_rhs="age_years * C(sex) + C(self_reported_ethnicity)",
        )
        coef, se, pval = _extract_term(res, "age_years:C(sex)")
        rows.append({
            "subtype": subtype,
            "analysis_family": "interaction_empirical_logit_highconf",
            "coef": coef,
            "se": se,
            "pvalue": pval,
            "direction": direction_label(coef),
            "model_status": res.get("model_status"),
            "formula": res.get("formula"),
            "n_donors": res.get("n_donors", np.nan),
            "r2": res.get("r2", np.nan),
        })
    out = ensure_columns(pd.DataFrame(rows), INTERACTION_COLS)
    if len(out):
        out["fdr_bh"] = benjamini_hochberg(out["pvalue"])
    return out


def run_retention_models(donor_closure: pd.DataFrame) -> pd.DataFrame:
    eligible = donor_closure[donor_closure["eligible_within_b_highconf"]].copy()
    eligible["emp_logit_retained_fraction"] = empirical_logit(
        eligible["total_b_cells_highconf"], eligible["total_b_cells_fine_locked"]
    )
    rows = []
    for age_lens, formula_rhs, term_pattern, df in [
        ("continuous", "age_years + C(sex) + C(self_reported_ethnicity)", "age_years", eligible),
        ("extreme_19_32_vs_50_77", "C(age_group4, Treatment(reference='19_32')) + C(sex) + C(self_reported_ethnicity)", "50_77", eligible[eligible["age_group4"].astype("string").isin(EXTREME_BINS)].copy()),
    ]:
        res = fit_empirical_logit_ols(df, value_col="emp_logit_retained_fraction", formula_rhs=formula_rhs)
        coef, se, pval = _extract_term(res, term_pattern)
        rows.append({
            "analysis_family": "retention_of_highconf_fraction",
            "age_lens": age_lens,
            "coef": coef,
            "se": se,
            "pvalue": pval,
            "direction": direction_label(coef),
            "model_status": res.get("model_status"),
            "formula": res.get("formula"),
            "n_donors": res.get("n_donors", np.nan),
            "r2": res.get("r2", np.nan),
        })
    out = ensure_columns(pd.DataFrame(rows), RETENTION_MODEL_COLS)
    if len(out):
        out["fdr_bh"] = benjamini_hochberg(out["pvalue"])
    return out


def run_global_composition(backbone_hc: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    eligible = backbone_hc[backbone_hc["eligible_within_b_highconf"]].copy()
    donor_level = eligible.pivot_table(
        index=["donor_id", "age_group4", "age_years", "sex", "self_reported_ethnicity"],
        columns="subtype",
        values="frac_within_b_highconf",
        fill_value=0.0,
        observed=False,
    ).reset_index()
    donor_level = donor_level[["donor_id", "age_group4", "age_years", "sex", "self_reported_ethnicity"] + HIGHCONF_SUBTYPES].copy()
    clr = clr_transform(donor_level[HIGHCONF_SUBTYPES])
    clr_df = pd.concat([
        donor_level[["donor_id", "age_group4", "age_years", "sex", "self_reported_ethnicity"]].reset_index(drop=True),
        clr.reset_index(drop=True),
    ], axis=1)

    rows = []
    for label, keep_groups in [
        ("primary_extreme", EXTREME_BINS),
        ("secondary_agegroup4_all", AGE4_ORDER),
    ]:
        tmp = clr_df[clr_df["age_group4"].astype("string").isin(keep_groups)].copy()
        if len(tmp) < MIN_DONORS_FOR_MODEL:
            rows.append({
                "analysis_family": "global_composition_highconf",
                "test_label": label,
                "distance_metric": "euclidean_on_clr",
                "n_donors": int(len(tmp)),
                "permanova_status": "insufficient_donors",
                "permanova_pvalue": np.nan,
                "permanova_stat": np.nan,
                "permanova_r2": np.nan,
                "permdisp_status": "insufficient_donors",
                "permdisp_pvalue": np.nan,
                "permdisp_stat": np.nan,
            })
            continue
        x = tmp[HIGHCONF_SUBTYPES].to_numpy(dtype=float)
        groups = tmp["age_group4"].astype("string").tolist()
        try:
            perm = permanova_one_factor(x=x, groups=groups)
            disp = permdisp_one_factor(x=x, groups=groups)
            rows.append({
                "analysis_family": "global_composition_highconf",
                "test_label": label,
                "distance_metric": "euclidean_on_clr",
                "n_donors": int(len(tmp)),
                "permanova_status": perm["status"],
                "permanova_pvalue": perm["pvalue"],
                "permanova_stat": perm["stat"],
                "permanova_r2": perm["r2"],
                "permdisp_status": disp["status"],
                "permdisp_pvalue": disp["pvalue"],
                "permdisp_stat": disp["stat"],
            })
        except Exception as e:
            rows.append({
                "analysis_family": "global_composition_highconf",
                "test_label": label,
                "distance_metric": "euclidean_on_clr",
                "n_donors": int(len(tmp)),
                "permanova_status": f"failed:{type(e).__name__}",
                "permanova_pvalue": np.nan,
                "permanova_stat": np.nan,
                "permanova_r2": np.nan,
                "permdisp_status": "not_run",
                "permdisp_pvalue": np.nan,
                "permdisp_stat": np.nan,
            })
    return ensure_columns(pd.DataFrame(rows), GLOBAL_COLS), clr_df


def build_evidence_summary(screen_df: pd.DataFrame, confirm_df: pd.DataFrame, pbmc_df: pd.DataFrame, interaction_df: pd.DataFrame, retention_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for subtype in HIGHCONF_SUBTYPES:
        s = screen_df[screen_df["subtype"] == subtype]
        c = confirm_df[confirm_df["subtype"] == subtype]
        p = pbmc_df[pbmc_df["subtype"] == subtype]
        i = interaction_df[interaction_df["subtype"] == subtype]

        s_fdr = float(s["fdr_bh"].min()) if len(s) else np.nan
        c_fdr = float(c["fdr_bh"].min()) if len(c) else np.nan
        p_fdr = float(p["fdr_bh"].min()) if len(p) else np.nan
        i_fdr = float(i["fdr_bh"].min()) if len(i) else np.nan

        s_dir = s["direction"].iloc[0] if len(s) else "NA"
        c_dir = c["direction"].iloc[0] if len(c) else "NA"
        direction_agree = bool(s_dir in {"higher", "lower"} and s_dir == c_dir)

        if pd.notna(s_fdr) and s_fdr < 0.05 and pd.notna(c_fdr) and c_fdr < 0.10 and direction_agree:
            call = "robust_confirmed_highconf"
        elif pd.notna(c_fdr) and c_fdr < 0.05:
            call = "donor_level_supported_highconf"
        elif pd.notna(s_fdr) and s_fdr < 0.05:
            call = "screen_only_highconf"
        elif (pd.notna(c_fdr) and c_fdr < 0.10) or (pd.notna(s_fdr) and s_fdr < 0.10):
            call = "suggestive_highconf"
        else:
            call = "stable_highconf"

        rows.append({
            "subtype": subtype,
            "screen_min_fdr": s_fdr,
            "confirm_min_fdr": c_fdr,
            "pbmc_context_min_fdr": p_fdr,
            "interaction_min_fdr": i_fdr,
            "retention_continuous_fdr": float(retention_df.loc[retention_df["age_lens"] == "continuous", "fdr_bh"].min()) if len(retention_df) else np.nan,
            "screen_direction": s_dir,
            "confirm_direction": c_dir,
            "direction_agree": direction_agree,
            "summary_call": call,
        })
    return pd.DataFrame(rows)

# =========================
# FIGURES
# =========================
def _save_fig(fig: plt.Figure, out_png: Path) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_retention_scatter(donor_closure: pd.DataFrame, out_png: Path) -> None:
    sub = donor_closure[donor_closure["eligible_within_b_highconf"]].copy()
    x = pd.to_numeric(sub["age_years"], errors="coerce")
    y = pd.to_numeric(sub["retained_fraction_of_original_fine_locked"], errors="coerce")
    good = x.notna() & y.notna()
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    ax.scatter(x[good], y[good], s=14, alpha=0.55)
    if good.sum() >= 2:
        coeffs = np.polyfit(x[good], y[good], deg=1)
        xs = np.linspace(float(x[good].min()), float(x[good].max()), 100)
        ys = coeffs[0] * xs + coeffs[1]
        ax.plot(xs, ys)
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Retained high-confidence fraction")
    ax.set_title("Retention of high-confidence B cells across age")
    _save_fig(fig, out_png)


def plot_stacked_agegroup4(backbone_hc: pd.DataFrame, out_png: Path) -> None:
    eligible = backbone_hc[backbone_hc["eligible_within_b_highconf"]].copy()
    desc = (
        eligible.groupby(["age_group4", "subtype"], observed=False)["frac_within_b_highconf"]
        .mean()
        .reset_index()
    )
    mat = desc.pivot(index="age_group4", columns="subtype", values="frac_within_b_highconf").reindex(AGE4_ORDER)
    mat = mat[HIGHCONF_SUBTYPES].fillna(0.0)
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    bottom = np.zeros(len(mat), dtype=float)
    x = np.arange(len(mat.index))
    for subtype in HIGHCONF_SUBTYPES:
        vals = mat[subtype].to_numpy(dtype=float)
        ax.bar(x, vals, bottom=bottom, label=subtype)
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels(mat.index.tolist(), rotation=20)
    ax.set_ylabel("Mean fraction within high-confidence B cells")
    ax.set_title("High-confidence B-cell subtype composition by age group")
    ax.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
    _save_fig(fig, out_png)


def plot_boxplots_agegroup4(backbone_hc: pd.DataFrame, out_png: Path) -> None:
    eligible = backbone_hc[backbone_hc["eligible_within_b_highconf"]].copy()
    n = len(HIGHCONF_SUBTYPES)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.4), squeeze=False)
    for ax, subtype in zip(axes.ravel(), HIGHCONF_SUBTYPES):
        sub = eligible[eligible["subtype"] == subtype].copy()
        vals = [sub.loc[sub["age_group4"].astype("string") == grp, "frac_within_b_highconf"].dropna().to_numpy() for grp in AGE4_ORDER]
        ax.boxplot(vals, tick_labels=AGE4_ORDER)
        ax.set_title(subtype)
        ax.set_ylabel("Fraction within high-confidence B")
        ax.tick_params(axis="x", rotation=20)
    _save_fig(fig, out_png)


def plot_scatter_age(backbone_hc: pd.DataFrame, out_png: Path) -> None:
    eligible = backbone_hc[backbone_hc["eligible_within_b_highconf"]].copy()
    n = len(HIGHCONF_SUBTYPES)
    fig, axes = plt.subplots(1, n, figsize=(4.4 * n, 4.2), squeeze=False)
    for ax, subtype in zip(axes.ravel(), HIGHCONF_SUBTYPES):
        sub = eligible[eligible["subtype"] == subtype].copy()
        x = pd.to_numeric(sub["age_years"], errors="coerce")
        y = pd.to_numeric(sub["frac_within_b_highconf"], errors="coerce")
        good = x.notna() & y.notna()
        ax.scatter(x[good], y[good], s=12, alpha=0.55)
        if good.sum() >= 2:
            coeffs = np.polyfit(x[good], y[good], deg=1)
            xs = np.linspace(float(x[good].min()), float(x[good].max()), 100)
            ys = coeffs[0] * xs + coeffs[1]
            ax.plot(xs, ys)
        ax.set_title(subtype)
        ax.set_xlabel("Age (years)")
        ax.set_ylabel("Fraction within high-confidence B")
    _save_fig(fig, out_png)


def plot_clr_pca(clr_df: pd.DataFrame, out_png: Path) -> None:
    x = clr_df[HIGHCONF_SUBTYPES].to_numpy(dtype=float)
    x = x - x.mean(axis=0, keepdims=True)
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    pcs = u[:, :2] * s[:2]
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    for grp in AGE4_ORDER:
        idx = clr_df["age_group4"].astype("string") == grp
        ax.scatter(pcs[idx, 0], pcs[idx, 1], s=18, alpha=0.65, label=grp)
    ax.set_xlabel("PC1 of CLR composition")
    ax.set_ylabel("PC2 of CLR composition")
    ax.set_title("CLR-based donor composition ordination (high-confidence set)")
    ax.legend(frameon=False)
    _save_fig(fig, out_png)


def plot_model_heatmap(screen_df: pd.DataFrame, confirm_df: pd.DataFrame, out_png: Path) -> None:
    screen_cont = screen_df[screen_df["age_lens"] == "continuous"].copy()
    confirm_cont = confirm_df[confirm_df["age_lens"] == "continuous"].copy()
    mat = pd.DataFrame(index=HIGHCONF_SUBTYPES, columns=["screen_count", "confirm_emp_logit"], dtype=float)
    for subtype in HIGHCONF_SUBTYPES:
        for label, df in [("screen_count", screen_cont), ("confirm_emp_logit", confirm_cont)]:
            sub = df[df["subtype"] == subtype]
            if len(sub):
                coef = float(sub["coef"].iloc[0])
                fdr = float(sub["fdr_bh"].iloc[0]) if pd.notna(sub["fdr_bh"].iloc[0]) else np.nan
                mat.loc[subtype, label] = np.sign(coef) * (-np.log10(fdr)) if pd.notna(fdr) and fdr > 0 else np.nan
    arr = mat.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(5.0, 4.2))
    im = ax.imshow(arr, aspect="auto")
    ax.set_xticks(np.arange(mat.shape[1]))
    ax.set_xticklabels(mat.columns.tolist(), rotation=20)
    ax.set_yticks(np.arange(mat.shape[0]))
    ax.set_yticklabels(mat.index.tolist())
    ax.set_title("Signed -log10(FDR) across high-confidence model layers")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Signed -log10(FDR)")
    _save_fig(fig, out_png)


def make_figures(backbone_hc: pd.DataFrame, donor_closure: pd.DataFrame, clr_df: pd.DataFrame, screen_df: pd.DataFrame, confirm_df: pd.DataFrame, out_dir: Path) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_retention_scatter(donor_closure, fig_dir / "aim2s_fig0_retention_scatter_ageyears.png")
    plot_stacked_agegroup4(backbone_hc, fig_dir / "aim2s_fig1_stacked_composition_agegroup4.png")
    plot_boxplots_agegroup4(backbone_hc, fig_dir / "aim2s_fig2_boxplots_key_subtypes_agegroup4.png")
    plot_scatter_age(backbone_hc, fig_dir / "aim2s_fig3_scatter_key_subtypes_ageyears.png")
    plot_clr_pca(clr_df, fig_dir / "aim2s_fig4_clr_pca.png")
    plot_model_heatmap(screen_df, confirm_df, fig_dir / "aim2s_fig5_model_heatmap.png")

# =========================
# MAIN
# =========================
def main() -> None:
    parser = argparse.ArgumentParser(description="Aim 2 high-confidence sensitivity workflow")
    parser.add_argument("--in-dir", type=Path, default=DEFAULT_IN_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--backbone", type=Path, default=None, help="Optional explicit backbone file")
    args = parser.parse_args()

    setup_logging()
    in_dir = args.in_dir
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    backbone_path = args.backbone or (in_dir / "aim2h_backbone_hardened.parquet")

    logging.info("=== Aim 2 high-confidence sensitivity workflow ===")
    logging.info("Config: %s", json.dumps({
        "in_dir": str(in_dir),
        "out_dir": str(out_dir),
        "backbone": str(backbone_path),
        "highconf_subtypes": HIGHCONF_SUBTYPES,
        "excluded_subtypes": EXCLUDED_SUBTYPES,
    }, indent=2))

    backbone = load_any_table(backbone_path)
    logging.info("Loaded source backbone rows: %s", f"{len(backbone):,}")

    backbone_hc, donor_closure = build_highconf_backbone(backbone)
    subtype_qc = build_highconf_subtype_qc(backbone_hc)
    desc_age4 = build_descriptive_summaries(backbone_hc)

    closure_ok = bool(np.allclose(
        donor_closure.loc[donor_closure["eligible_within_b_highconf"], "sum_within_b_highconf"].to_numpy(dtype=float),
        1.0,
        atol=1e-8,
    ))
    logging.info("Within-highconf subtype fractions sum to 1 across eligible donors: %s", closure_ok)
    logging.info("Eligible donors with >= %s high-confidence B cells: %s", MIN_HIGHCONF_B_PER_DONOR, int(donor_closure["eligible_within_b_highconf"].sum()))

    screen_df, confirm_df = run_screen_and_confirmation_models(backbone_hc, subtype_qc)
    pbmc_df = run_secondary_pbmc_models(backbone_hc)
    interaction_df = run_interaction_models(backbone_hc)
    retention_df = run_retention_models(donor_closure)
    global_df, clr_df = run_global_composition(backbone_hc)
    evidence_df = build_evidence_summary(screen_df, confirm_df, pbmc_df, interaction_df, retention_df)

    save_table(backbone_hc, out_dir / "aim2s_backbone_highconf")
    save_table(subtype_qc, out_dir / "aim2s_subtype_qc_highconf")
    save_table(desc_age4, out_dir / "aim2s_descriptive_agegroup4_highconf")
    save_table(donor_closure, out_dir / "aim2s_donor_closure_check_highconf")
    save_table(retention_df, out_dir / "aim2s_retention_models")
    save_table(screen_df, out_dir / "aim2s_screen_weighted_count_models")
    save_table(confirm_df, out_dir / "aim2s_confirm_empirical_logit_models")
    save_table(pbmc_df, out_dir / "aim2s_secondary_pbmc_models")
    save_table(interaction_df, out_dir / "aim2s_interaction_models")
    save_table(global_df, out_dir / "aim2s_global_composition_tests")
    save_table(clr_df, out_dir / "aim2s_clr_composition_matrix")
    save_table(evidence_df, out_dir / "aim2s_evidence_summary")

    make_figures(backbone_hc, donor_closure, clr_df, screen_df, confirm_df, out_dir)

    logging.info("Aim 2 high-confidence sensitivity workflow completed.")
    logging.info("Saved high-confidence backbone rows: %s", f"{len(backbone_hc):,}")
    logging.info("Saved screen model rows: %s", f"{len(screen_df):,}")
    logging.info("Saved confirmation model rows: %s", f"{len(confirm_df):,}")
    logging.info("Saved global composition rows: %s", f"{len(global_df):,}")


if __name__ == "__main__":
    main()