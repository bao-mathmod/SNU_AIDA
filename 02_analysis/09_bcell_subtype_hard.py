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
    import statsmodels.formula.api as smf
    import statsmodels.api as sm
    from statsmodels.stats.multitest import multipletests
    STATSMODELS_AVAILABLE = True
except Exception:
    STATSMODELS_AVAILABLE = False

# =========================
# CONFIG
# =========================
DEFAULT_IN_DIR = Path("/mnt/18T/chibao/atlas/data/06_phase2_bcell_aim2_subtype_composition")
DEFAULT_OUT_DIR = Path("/mnt/18T/chibao/atlas/data/06_phase2_bcell_aim2_subtype_composition_hardened")

AGE2_ORDER = ["young_under50", "old_50plus"]
AGE4_ORDER = ["19_32", "33_40", "41_49", "50_77"]
EXTREME_BINS = ["19_32", "50_77"]
LOCKED_B_SUBTYPES = [
    "naive_B",
    "memory_B_IGHMhi",
    "memory_B_IGHMlo",
    "memory_B_unknown",
    "atypical_B",
    "B_unknown",
]
PRIMARY_SUBTYPES = ["naive_B", "memory_B_IGHMhi", "memory_B_IGHMlo", "atypical_B"]

SMOOTHING_COUNT = 0.5
CLR_PSEUDOCOUNT = 0.5
PERMUTATIONS = 999
MIN_DONORS_FOR_MODEL = 20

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

GLOBAL_COLS = [
    "analysis_family", "test_label", "distance_metric", "n_donors",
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


def empirical_logit(count: pd.Series, denom: pd.Series, pseudo: float = SMOOTHING_COUNT) -> pd.Series:
    c = pd.to_numeric(count, errors="coerce")
    d = pd.to_numeric(denom, errors="coerce")
    num = c + pseudo
    den = (d - c) + pseudo
    out = np.log(num / den)
    out = out.where((d > 0) & (c >= 0) & (c <= d), np.nan)
    return out


def set_categorical_orders(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "age_group2" in out.columns:
        out["age_group2"] = pd.Categorical(out["age_group2"], categories=AGE2_ORDER, ordered=True)
    if "age_group4" in out.columns:
        out["age_group4"] = pd.Categorical(out["age_group4"], categories=AGE4_ORDER, ordered=True)
    return out


def clr_transform(comp: pd.DataFrame, pseudocount: float = CLR_PSEUDOCOUNT) -> pd.DataFrame:
    x = comp.astype(float).copy() + pseudocount
    x = x.div(x.sum(axis=1), axis=0)
    gm = np.exp(np.log(x).mean(axis=1))
    clr = np.log(x.div(gm, axis=0))
    return clr


def safe_log10_prop(count: pd.Series, denom: pd.Series, pseudo: float = SMOOTHING_COUNT) -> pd.Series:
    c = pd.to_numeric(count, errors="coerce")
    d = pd.to_numeric(denom, errors="coerce")
    out = np.log10((c + pseudo) / (d + 1.0))
    out = out.where(d > 0, np.nan)
    return out


def _extract_term(result: dict[str, Any], pattern: str) -> tuple[float, float, float]:
    params = result.get("params", {})
    bse = result.get("bse", {})
    pvalues = result.get("pvalues", {})
    term = next((k for k in params.keys() if pattern in str(k)), None)
    if term is None:
        return np.nan, np.nan, np.nan
    return float(params.get(term, np.nan)), float(bse.get(term, np.nan)), float(pvalues.get(term, np.nan))


# =========================
# MODEL FITTING
# =========================
def fit_weighted_binomial_screen(df: pd.DataFrame, count_col: str, denom_col: str, formula_rhs: str) -> dict[str, Any]:
    if not STATSMODELS_AVAILABLE:
        return {"model_status": "missing_statsmodels"}
    tmp = df.copy()
    tmp = tmp[tmp[denom_col] > 0].copy()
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
        pearson_dispersion = np.nan
        try:
            pearson_dispersion = float(fit.pearson_chi2 / fit.df_resid) if fit.df_resid > 0 else np.nan
        except Exception:
            pass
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
            "r2": float(fit.rsquared),
        }
    except Exception as e:
        return {"model_status": f"model_failed:{type(e).__name__}"}


def fit_logit_interaction(df: pd.DataFrame, value_col: str, formula_rhs: str) -> dict[str, Any]:
    return fit_empirical_logit_ols(df, value_col=value_col, formula_rhs=formula_rhs)


# =========================
# CUSTOM PERMANOVA / PERMDISP
# =========================
def _distance_matrix_euclidean(x: np.ndarray) -> np.ndarray:
    if not SCIPY_AVAILABLE:
        raise RuntimeError("scipy is required for distance calculations")
    return squareform(pdist(x, metric="euclidean"))


def _gower_centered_from_dist(d: np.ndarray) -> np.ndarray:
    a = -0.5 * (d ** 2)
    n = a.shape[0]
    h = np.eye(n) - np.ones((n, n)) / n
    return h @ a @ h


def permanova_one_factor(x: np.ndarray, groups: Iterable[str], permutations: int = PERMUTATIONS, seed: int = 42) -> dict[str, Any]:
    groups = np.asarray(list(groups), dtype=object)
    n = len(groups)
    if n < 3:
        return {"status": "insufficient_donors", "F": np.nan, "p": np.nan, "R2": np.nan}
    uniq = pd.unique(groups)
    if len(uniq) < 2:
        return {"status": "single_group", "F": np.nan, "p": np.nan, "R2": np.nan}

    d = _distance_matrix_euclidean(x)
    g = _gower_centered_from_dist(d)

    # design matrix for groups
    z = pd.get_dummies(groups, drop_first=False).to_numpy(dtype=float)
    h = z @ np.linalg.pinv(z.T @ z) @ z.T

    ss_total = np.trace(g)
    ss_between = np.trace(h @ g)
    ss_within = ss_total - ss_between
    df_between = len(uniq) - 1
    df_within = n - len(uniq)
    if df_within <= 0 or ss_within < 0:
        return {"status": "invalid_degrees_of_freedom", "F": np.nan, "p": np.nan, "R2": np.nan}

    ms_between = ss_between / df_between
    ms_within = ss_within / df_within
    f_obs = ms_between / ms_within if ms_within > 0 else np.nan
    r2 = ss_between / ss_total if ss_total > 0 else np.nan

    rng = np.random.default_rng(seed)
    perm_f = []
    for _ in range(permutations):
        perm_groups = rng.permutation(groups)
        zp = pd.get_dummies(perm_groups, drop_first=False).to_numpy(dtype=float)
        hp = zp @ np.linalg.pinv(zp.T @ zp) @ zp.T
        ss_between_p = np.trace(hp @ g)
        ss_within_p = ss_total - ss_between_p
        ms_between_p = ss_between_p / df_between
        ms_within_p = ss_within_p / df_within if df_within > 0 else np.nan
        f_p = ms_between_p / ms_within_p if ms_within_p > 0 else np.nan
        perm_f.append(f_p)
    perm_f = np.asarray(perm_f, dtype=float)
    pval = (1.0 + np.sum(perm_f >= f_obs)) / (1.0 + np.sum(~np.isnan(perm_f)))

    return {"status": "ok", "F": float(f_obs), "p": float(pval), "R2": float(r2)}


def permdisp_one_factor(x: np.ndarray, groups: Iterable[str], permutations: int = PERMUTATIONS, seed: int = 42) -> dict[str, Any]:
    groups = np.asarray(list(groups), dtype=object)
    uniq = pd.unique(groups)
    if len(uniq) < 2:
        return {"status": "single_group", "F": np.nan, "p": np.nan}

    # Euclidean space after CLR, so distance to centroid is straightforward.
    dists = []
    group_labels = []
    for grp in uniq:
        idx = np.where(groups == grp)[0]
        if len(idx) < 2:
            continue
        sub = x[idx, :]
        centroid = sub.mean(axis=0)
        dist = np.sqrt(((sub - centroid) ** 2).sum(axis=1))
        dists.extend(dist.tolist())
        group_labels.extend([grp] * len(dist))
    dists = np.asarray(dists, dtype=float)
    group_labels = np.asarray(group_labels, dtype=object)
    uniq2 = pd.unique(group_labels)
    if len(uniq2) < 2:
        return {"status": "insufficient_group_dispersion", "F": np.nan, "p": np.nan}

    # observed one-way ANOVA F on distances
    overall_mean = dists.mean()
    ss_between = 0.0
    ss_within = 0.0
    n_total = len(dists)
    for grp in uniq2:
        vals = dists[group_labels == grp]
        gm = vals.mean()
        ss_between += len(vals) * (gm - overall_mean) ** 2
        ss_within += ((vals - gm) ** 2).sum()
    df_between = len(uniq2) - 1
    df_within = n_total - len(uniq2)
    if df_within <= 0:
        return {"status": "invalid_degrees_of_freedom", "F": np.nan, "p": np.nan}
    f_obs = (ss_between / df_between) / (ss_within / df_within) if ss_within > 0 else np.nan

    rng = np.random.default_rng(seed)
    perm_f = []
    for _ in range(permutations):
        perm_labels = rng.permutation(group_labels)
        ss_between_p = 0.0
        ss_within_p = 0.0
        overall_mean_p = dists.mean()
        for grp in pd.unique(perm_labels):
            vals = dists[perm_labels == grp]
            gm = vals.mean()
            ss_between_p += len(vals) * (gm - overall_mean_p) ** 2
            ss_within_p += ((vals - gm) ** 2).sum()
        f_p = (ss_between_p / df_between) / (ss_within_p / df_within) if ss_within_p > 0 else np.nan
        perm_f.append(f_p)
    perm_f = np.asarray(perm_f, dtype=float)
    pval = (1.0 + np.sum(perm_f >= f_obs)) / (1.0 + np.sum(~np.isnan(perm_f)))
    return {"status": "ok", "F": float(f_obs), "p": float(pval)}


# =========================
# TABLE BUILDING
# =========================
def build_hardening_backbone(backbone: pd.DataFrame) -> pd.DataFrame:
    out = backbone.copy()
    out = set_categorical_orders(out)
    out["emp_logit_within_b_fine_locked"] = empirical_logit(out["subtype_count"], out["total_b_cells_fine_locked"])
    out["emp_logit_within_b_major"] = empirical_logit(out["subtype_count"], out["total_b_cells_major"])
    out["log10_frac_among_pbmc_all"] = safe_log10_prop(out["subtype_count"], out["total_cells_all"])
    out["log10_frac_among_pbmc_no_platelet"] = safe_log10_prop(out["subtype_count"], out["total_cells_no_platelet"])
    return out


def build_descriptive_summaries(backbone: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    eligible = backbone[backbone["eligible_within_b_main"]].copy()

    age4 = (
        eligible.groupby(["subtype", "age_group4"], observed=False)
        .agg(
            n_donors=("donor_id", "nunique"),
            mean_frac_within_b=("frac_within_b_fine_locked", "mean"),
            median_frac_within_b=("frac_within_b_fine_locked", "median"),
            q25_frac_within_b=("frac_within_b_fine_locked", lambda x: x.quantile(0.25)),
            q75_frac_within_b=("frac_within_b_fine_locked", lambda x: x.quantile(0.75)),
            mean_count=("subtype_count", "mean"),
        )
        .reset_index()
    )

    donor_sums = (
        eligible.groupby("donor_id", observed=False)["frac_within_b_fine_locked"]
        .sum()
        .reset_index(name="sum_within_b_fine_locked")
    )
    return age4, donor_sums


# =========================
# MAIN HARDENED MODEL BLOCKS
# =========================
def run_screen_and_confirmation_models(backbone: pd.DataFrame, subtype_qc: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    eligible = backbone[backbone["eligible_within_b_main"]].copy()

    screen_rows = []
    confirm_rows = []

    for subtype in LOCKED_B_SUBTYPES:
        sub = eligible[eligible["subtype"] == subtype].copy()
        rule = subtype_qc.loc[subtype_qc["subtype"] == subtype, "sparse_rule"].iloc[0]
        if rule != "main_model":
            continue

        # Screening weighted count model: continuous age
        res_screen_cont = fit_weighted_binomial_screen(
            sub,
            count_col="subtype_count",
            denom_col="total_b_cells_fine_locked",
            formula_rhs="age_years + C(sex) + C(self_reported_ethnicity)",
        )
        coef, se, pval = _extract_term(res_screen_cont, "age_years")
        screen_rows.append({
            "subtype": subtype,
            "analysis_family": "screen_weighted_count",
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

        # Screening weighted count model: extreme age bins
        sub_ext = sub[sub["age_group4"].astype("string").isin(EXTREME_BINS)].copy()
        res_screen_ext = fit_weighted_binomial_screen(
            sub_ext,
            count_col="subtype_count",
            denom_col="total_b_cells_fine_locked",
            formula_rhs="C(age_group4, Treatment(reference='19_32')) + C(sex) + C(self_reported_ethnicity)",
        )
        coef, se, pval = _extract_term(res_screen_ext, "50_77")
        screen_rows.append({
            "subtype": subtype,
            "analysis_family": "screen_weighted_count",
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

        # Donor-level confirmation model: empirical logit, HC3 robust SE, continuous age
        res_conf_cont = fit_empirical_logit_ols(
            sub,
            value_col="emp_logit_within_b_fine_locked",
            formula_rhs="age_years + C(sex) + C(self_reported_ethnicity)",
        )
        coef, se, pval = _extract_term(res_conf_cont, "age_years")
        confirm_rows.append({
            "subtype": subtype,
            "analysis_family": "confirm_empirical_logit",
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

        # Donor-level confirmation model: empirical logit, extreme age bins
        res_conf_ext = fit_empirical_logit_ols(
            sub_ext,
            value_col="emp_logit_within_b_fine_locked",
            formula_rhs="C(age_group4, Treatment(reference='19_32')) + C(sex) + C(self_reported_ethnicity)",
        )
        coef, se, pval = _extract_term(res_conf_ext, "50_77")
        confirm_rows.append({
            "subtype": subtype,
            "analysis_family": "confirm_empirical_logit",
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


def run_secondary_pbmc_models(backbone: pd.DataFrame, subtype_qc: pd.DataFrame) -> pd.DataFrame:
    eligible = backbone[backbone["eligible_within_b_main"]].copy()
    rows = []
    for subtype in LOCKED_B_SUBTYPES:
        rule = subtype_qc.loc[subtype_qc["subtype"] == subtype, "sparse_rule"].iloc[0]
        if rule != "main_model":
            continue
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
                "analysis_family": "secondary_pbmc_log10_hc3",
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


def run_interaction_models(backbone: pd.DataFrame, subtype_qc: pd.DataFrame) -> pd.DataFrame:
    eligible = backbone[backbone["eligible_within_b_main"]].copy()
    rows = []
    for subtype in LOCKED_B_SUBTYPES:
        rule = subtype_qc.loc[subtype_qc["subtype"] == subtype, "sparse_rule"].iloc[0]
        if rule != "main_model":
            continue
        sub = eligible[eligible["subtype"] == subtype].copy()
        res = fit_logit_interaction(
            sub,
            value_col="emp_logit_within_b_fine_locked",
            formula_rhs="age_years * C(sex) + C(self_reported_ethnicity)",
        )
        coef, se, pval = _extract_term(res, "age_years:C(sex)")
        rows.append({
            "subtype": subtype,
            "analysis_family": "interaction_empirical_logit",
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


def run_global_composition(backbone: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    eligible = backbone[backbone["eligible_within_b_main"]].copy()
    donor_level = eligible.pivot_table(
        index=["donor_id", "age_group4", "age_years", "sex", "self_reported_ethnicity"],
        columns="subtype",
        values="frac_within_b_fine_locked",
        fill_value=0.0,
        observed=False,
    ).reset_index()

    donor_level = donor_level[["donor_id", "age_group4", "age_years", "sex", "self_reported_ethnicity"] + LOCKED_B_SUBTYPES].copy()
    clr = clr_transform(donor_level[LOCKED_B_SUBTYPES])
    clr_df = pd.concat([donor_level[["donor_id", "age_group4", "age_years", "sex", "self_reported_ethnicity"]].reset_index(drop=True), clr.reset_index(drop=True)], axis=1)

    rows = []
    for label, keep_groups in [
        ("primary_extreme", EXTREME_BINS),
        ("secondary_agegroup4_all", AGE4_ORDER),
    ]:
        tmp = clr_df[clr_df["age_group4"].astype("string").isin(keep_groups)].copy()
        x = tmp[LOCKED_B_SUBTYPES].to_numpy(dtype=float)
        groups = tmp["age_group4"].astype(str).tolist()
        if len(tmp) < MIN_DONORS_FOR_MODEL:
            rows.append({
                "analysis_family": "global_composition",
                "test_label": label,
                "distance_metric": "euclidean_on_CLR",
                "n_donors": len(tmp),
                "permanova_status": "insufficient_donors",
                "permanova_pvalue": np.nan,
                "permanova_stat": np.nan,
                "permanova_r2": np.nan,
                "permdisp_status": "insufficient_donors",
                "permdisp_pvalue": np.nan,
                "permdisp_stat": np.nan,
            })
            continue
        try:
            perm = permanova_one_factor(x, groups, permutations=PERMUTATIONS, seed=42)
            disp = permdisp_one_factor(x, groups, permutations=PERMUTATIONS, seed=42)
            rows.append({
                "analysis_family": "global_composition",
                "test_label": label,
                "distance_metric": "euclidean_on_CLR",
                "n_donors": len(tmp),
                "permanova_status": perm["status"],
                "permanova_pvalue": perm["p"],
                "permanova_stat": perm["F"],
                "permanova_r2": perm["R2"],
                "permdisp_status": disp["status"],
                "permdisp_pvalue": disp["p"],
                "permdisp_stat": disp["F"],
            })
        except Exception as e:
            rows.append({
                "analysis_family": "global_composition",
                "test_label": label,
                "distance_metric": "euclidean_on_CLR",
                "n_donors": len(tmp),
                "permanova_status": f"failed:{type(e).__name__}",
                "permanova_pvalue": np.nan,
                "permanova_stat": np.nan,
                "permanova_r2": np.nan,
                "permdisp_status": f"failed:{type(e).__name__}",
                "permdisp_pvalue": np.nan,
                "permdisp_stat": np.nan,
            })

    out = ensure_columns(pd.DataFrame(rows), GLOBAL_COLS)
    return out, clr_df


# =========================
# EVIDENCE SYNTHESIS
# =========================
def build_hardened_evidence(screen_df: pd.DataFrame, confirm_df: pd.DataFrame, pbmc_df: pd.DataFrame, interaction_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for subtype in LOCKED_B_SUBTYPES:
        s = screen_df[(screen_df["subtype"] == subtype) & (screen_df["age_lens"] == "continuous")].copy()
        c = confirm_df[(confirm_df["subtype"] == subtype) & (confirm_df["age_lens"] == "continuous")].copy()
        p = pbmc_df[pbmc_df["subtype"] == subtype].copy()
        i = interaction_df[interaction_df["subtype"] == subtype].copy()

        s_fdr = float(s["fdr_bh"].min()) if len(s) else np.nan
        c_fdr = float(c["fdr_bh"].min()) if len(c) else np.nan
        p_fdr = float(p["fdr_bh"].min()) if len(p) else np.nan
        i_fdr = float(i["fdr_bh"].min()) if len(i) else np.nan

        s_dir = s["direction"].iloc[0] if len(s) else "NA"
        c_dir = c["direction"].iloc[0] if len(c) else "NA"
        direction_agree = bool(s_dir in {"higher", "lower"} and s_dir == c_dir)

        if pd.notna(s_fdr) and s_fdr < 0.05 and pd.notna(c_fdr) and c_fdr < 0.10 and direction_agree:
            call = "robust_confirmed"
        elif pd.notna(c_fdr) and c_fdr < 0.05:
            call = "donor_level_supported"
        elif pd.notna(s_fdr) and s_fdr < 0.05:
            call = "screen_only"
        elif (pd.notna(c_fdr) and c_fdr < 0.10) or (pd.notna(s_fdr) and s_fdr < 0.10):
            call = "suggestive"
        else:
            call = "stable"

        rows.append({
            "subtype": subtype,
            "screen_min_fdr": s_fdr,
            "confirm_min_fdr": c_fdr,
            "pbmc_context_min_fdr": p_fdr,
            "interaction_min_fdr": i_fdr,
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


def plot_stacked_agegroup4(backbone: pd.DataFrame, out_png: Path) -> None:
    eligible = backbone[backbone["eligible_within_b_main"]].copy()
    desc = (
        eligible.groupby(["age_group4", "subtype"], observed=False)["frac_within_b_fine_locked"]
        .mean()
        .reset_index()
    )
    mat = desc.pivot(index="age_group4", columns="subtype", values="frac_within_b_fine_locked").reindex(AGE4_ORDER)
    mat = mat[LOCKED_B_SUBTYPES].fillna(0.0)

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bottom = np.zeros(len(mat), dtype=float)
    x = np.arange(len(mat.index))
    for subtype in LOCKED_B_SUBTYPES:
        vals = mat[subtype].to_numpy(dtype=float)
        ax.bar(x, vals, bottom=bottom, label=subtype)
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels(mat.index.tolist(), rotation=20)
    ax.set_ylabel("Mean fraction within fine-locked B cells")
    ax.set_title("B-cell subtype composition by age group")
    ax.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
    _save_fig(fig, out_png)


def plot_boxplots_agegroup4(backbone: pd.DataFrame, subtypes: list[str], out_png: Path) -> None:
    eligible = backbone[backbone["eligible_within_b_main"]].copy()
    n = len(subtypes)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.4), squeeze=False)
    for ax, subtype in zip(axes.ravel(), subtypes):
        sub = eligible[eligible["subtype"] == subtype].copy()
        vals = [sub.loc[sub["age_group4"].astype("string") == grp, "frac_within_b_fine_locked"].dropna().to_numpy() for grp in AGE4_ORDER]
        ax.boxplot(vals, tick_labels=AGE4_ORDER)
        ax.set_title(subtype)
        ax.set_ylabel("Fraction within fine-locked B")
        ax.tick_params(axis="x", rotation=20)
    _save_fig(fig, out_png)


def plot_scatter_age(backbone: pd.DataFrame, subtypes: list[str], out_png: Path) -> None:
    eligible = backbone[backbone["eligible_within_b_main"]].copy()
    n = len(subtypes)
    fig, axes = plt.subplots(1, n, figsize=(4.4 * n, 4.2), squeeze=False)
    for ax, subtype in zip(axes.ravel(), subtypes):
        sub = eligible[eligible["subtype"] == subtype].copy()
        x = pd.to_numeric(sub["age_years"], errors="coerce")
        y = pd.to_numeric(sub["frac_within_b_fine_locked"], errors="coerce")
        good = x.notna() & y.notna()
        ax.scatter(x[good], y[good], s=12, alpha=0.55)
        if good.sum() >= 2:
            coeffs = np.polyfit(x[good], y[good], deg=1)
            xs = np.linspace(float(x[good].min()), float(x[good].max()), 100)
            ys = coeffs[0] * xs + coeffs[1]
            ax.plot(xs, ys)
        ax.set_title(subtype)
        ax.set_xlabel("Age (years)")
        ax.set_ylabel("Fraction within fine-locked B")
    _save_fig(fig, out_png)


def plot_clr_pca(clr_df: pd.DataFrame, out_png: Path) -> None:
    x = clr_df[LOCKED_B_SUBTYPES].to_numpy(dtype=float)
    x = x - x.mean(axis=0, keepdims=True)
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    pcs = u[:, :2] * s[:2]
    fig, ax = plt.subplots(figsize=(6, 5))
    for grp in AGE4_ORDER:
        idx = clr_df["age_group4"].astype("string") == grp
        ax.scatter(pcs[idx, 0], pcs[idx, 1], s=18, alpha=0.65, label=grp)
    ax.set_xlabel("PC1 of CLR composition")
    ax.set_ylabel("PC2 of CLR composition")
    ax.set_title("CLR-based donor composition ordination")
    ax.legend(frameon=False)
    _save_fig(fig, out_png)


def plot_model_heatmap(screen_df: pd.DataFrame, confirm_df: pd.DataFrame, out_png: Path) -> None:
    screen_cont = screen_df[screen_df["age_lens"] == "continuous"].copy()
    confirm_cont = confirm_df[confirm_df["age_lens"] == "continuous"].copy()

    mat = pd.DataFrame(index=LOCKED_B_SUBTYPES, columns=["screen_count", "confirm_emp_logit"], dtype=float)
    for subtype in LOCKED_B_SUBTYPES:
        for label, df in [("screen_count", screen_cont), ("confirm_emp_logit", confirm_cont)]:
            sub = df[df["subtype"] == subtype]
            if len(sub):
                coef = float(sub["coef"].iloc[0])
                fdr = float(sub["fdr_bh"].iloc[0]) if pd.notna(sub["fdr_bh"].iloc[0]) else np.nan
                if pd.notna(fdr) and fdr > 0:
                    mat.loc[subtype, label] = np.sign(coef) * (-np.log10(fdr))
                else:
                    mat.loc[subtype, label] = np.nan
    arr = mat.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(arr, aspect="auto")
    ax.set_xticks(np.arange(mat.shape[1]))
    ax.set_xticklabels(mat.columns.tolist(), rotation=20)
    ax.set_yticks(np.arange(mat.shape[0]))
    ax.set_yticklabels(mat.index.tolist())
    ax.set_title("Signed -log10(FDR) across model layers")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Signed -log10(FDR)")
    _save_fig(fig, out_png)


def make_figures(backbone: pd.DataFrame, clr_df: pd.DataFrame, screen_df: pd.DataFrame, confirm_df: pd.DataFrame, out_dir: Path) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_stacked_agegroup4(backbone, fig_dir / "aim2h_fig1_stacked_composition_agegroup4.png")
    plot_boxplots_agegroup4(backbone, ["naive_B", "memory_B_IGHMhi", "memory_B_IGHMlo", "atypical_B"], fig_dir / "aim2h_fig2_boxplots_key_subtypes_agegroup4.png")
    plot_scatter_age(backbone, ["naive_B", "memory_B_IGHMhi", "memory_B_unknown", "atypical_B"], fig_dir / "aim2h_fig3_scatter_key_subtypes_ageyears.png")
    plot_clr_pca(clr_df, fig_dir / "aim2h_fig4_clr_pca.png")
    plot_model_heatmap(screen_df, confirm_df, fig_dir / "aim2h_fig5_model_heatmap.png")


# =========================
# MAIN
# =========================
def main() -> None:
    parser = argparse.ArgumentParser(description="Aim 2 hardening workflow")
    parser.add_argument("--in-dir", type=Path, default=DEFAULT_IN_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--backbone", type=Path, default=None, help="Optional explicit backbone file")
    parser.add_argument("--subtype-qc", type=Path, default=None, help="Optional explicit subtype QC file")
    args = parser.parse_args()

    setup_logging()
    in_dir = args.in_dir
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    backbone_path = args.backbone or (in_dir / "aim2_donor_subtype_backbone.parquet")
    subtype_qc_path = args.subtype_qc or (in_dir / "aim2_subtype_qc.parquet")

    logging.info("=== Aim 2 hardening workflow ===")
    logging.info("Config: %s", json.dumps({
        "in_dir": str(in_dir),
        "out_dir": str(out_dir),
        "backbone": str(backbone_path),
        "subtype_qc": str(subtype_qc_path),
    }, indent=2))

    backbone = load_any_table(backbone_path)
    subtype_qc = load_any_table(subtype_qc_path)
    logging.info("Loaded backbone rows: %s", f"{len(backbone):,}")
    logging.info("Loaded subtype QC rows: %s", f"{len(subtype_qc):,}")

    backbone_h = build_hardening_backbone(backbone)
    desc_age4, donor_closure = build_descriptive_summaries(backbone_h)

    # closure sanity
    closure_ok = bool(np.allclose(donor_closure["sum_within_b_fine_locked"].to_numpy(dtype=float), 1.0, atol=1e-8))
    logging.info("Within-B subtype fractions sum to 1 across donors: %s", closure_ok)

    screen_df, confirm_df = run_screen_and_confirmation_models(backbone_h, subtype_qc)
    pbmc_df = run_secondary_pbmc_models(backbone_h, subtype_qc)
    interaction_df = run_interaction_models(backbone_h, subtype_qc)
    global_df, clr_df = run_global_composition(backbone_h)
    evidence_df = build_hardened_evidence(screen_df, confirm_df, pbmc_df, interaction_df)

    # save tables
    save_table(backbone_h, out_dir / "aim2h_backbone_hardened")
    save_table(desc_age4, out_dir / "aim2h_descriptive_agegroup4")
    save_table(donor_closure, out_dir / "aim2h_donor_closure_check")
    save_table(screen_df, out_dir / "aim2h_screen_weighted_count_models")
    save_table(confirm_df, out_dir / "aim2h_confirm_empirical_logit_models")
    save_table(pbmc_df, out_dir / "aim2h_secondary_pbmc_models")
    save_table(interaction_df, out_dir / "aim2h_interaction_models")
    save_table(global_df, out_dir / "aim2h_global_composition_tests")
    save_table(clr_df, out_dir / "aim2h_clr_composition_matrix")
    save_table(evidence_df, out_dir / "aim2h_evidence_summary")

    make_figures(backbone_h, clr_df, screen_df, confirm_df, out_dir)

    logging.info("Aim 2 hardening workflow completed.")
    logging.info("Saved screen model rows: %s", f"{len(screen_df):,}")
    logging.info("Saved confirmation model rows: %s", f"{len(confirm_df):,}")
    logging.info("Saved global composition rows: %s", f"{len(global_df):,}")


if __name__ == "__main__":
    main()