#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

try:
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    from statsmodels.stats.multitest import multipletests
    STATSMODELS_AVAILABLE = True
except Exception:
    STATSMODELS_AVAILABLE = False

try:
    from scipy.spatial.distance import pdist, squareform
    SCIPY_AVAILABLE = True
except Exception:
    SCIPY_AVAILABLE = False

try:
    from skbio.stats.distance import DistanceMatrix, permanova, permdisp
    SKBIO_AVAILABLE = True
except Exception:
    SKBIO_AVAILABLE = False


DEFAULT_INPUT_H5AD = Path("/mnt/18T/chibao/atlas/data/00_raw_data/AIDAv2DataFreezeCT.h5ad")
DEFAULT_PHASE0_5_DIR = Path("/mnt/18T/chibao/atlas/data/02_phase0_5")
DEFAULT_OUT_DIR = Path("/mnt/18T/chibao/atlas/data/06_phase2_bcell_aim2_subtype_composition")

AGE2_ORDER = ["young_under50", "old_50plus"]
AGE4_ORDER = ["19_32", "33_40", "41_49", "50_77"]
EXTREME_BINS = ["19_32", "50_77"]

PRIMARY_BCELL_MAJOR = "B_cell"
LOCKED_B_SUBTYPES = [
    "naive_B",
    "memory_B_IGHMhi",
    "memory_B_IGHMlo",
    "memory_B_unknown",
    "atypical_B",
    "B_unknown",
]

MIN_FINE_LOCKED_B_PER_DONOR = 20
MIN_SUBTYPE_PREVALENCE = 0.15
MIN_SUBTYPE_MEAN_COUNT = 5.0
MIN_NONZERO_DONORS = 20

SMOOTHING_COUNT = 0.5
CLR_PSEUDOCOUNT = 0.5

MIN_DONORS_FOR_MODEL = 20
PERMUTATIONS = 999


@dataclass
class Aim2Config:
    input_h5ad: Path
    phase0_5_dir: Path
    out_dir: Path
    phenotype_col: str = "author_cell_type"


PRIMARY_MODEL_COLS = [
    "subtype", "analysis_family", "age_lens", "coef", "se", "pvalue",
    "model_status", "pearson_dispersion", "overdispersed_flag", "formula", "fdr_bh"
]

SENSITIVITY_MODEL_COLS = [
    "subtype", "analysis_family", "age_lens", "coef", "se", "pvalue",
    "model_status", "r2", "formula", "fdr_bh"
]

PREVALENCE_MODEL_COLS = [
    "subtype", "analysis_family", "age_lens", "coef", "se", "pvalue",
    "model_status", "formula", "fdr_bh"
]

INTERACTION_MODEL_COLS = [
    "subtype", "analysis_family", "coef", "se", "pvalue",
    "model_status", "r2", "formula", "fdr_bh"
]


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
    raise FileNotFoundError(f"Missing table: {pq} or {csv}")


def ensure_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in columns:
        if col not in out.columns:
            out[col] = pd.Series(dtype="float64" if col in {"coef", "se", "pvalue", "fdr_bh", "r2", "pearson_dispersion"} else "object")
    return out[columns]

def safe_subset_by_subtype(df: pd.DataFrame, subtype: str) -> pd.DataFrame:
    if df is None or df.empty or "subtype" not in df.columns:
        return pd.DataFrame()
    return df[df["subtype"] == subtype].copy()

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
        "old_50plus": "old_50plus",
        "old-50plus": "old_50plus",
        "old50plus": "old_50plus",
        "50plus": "old_50plus",
        "50+": "old_50plus",
        ">=50": "old_50plus",
    }
    out = out.replace(mapping)
    out = out.where(out.isin(AGE2_ORDER), pd.NA)
    return out.astype("string")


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


def set_categorical_orders(df: pd.DataFrame) -> pd.DataFrame:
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


def safe_log10_prop(count: float, denom: float) -> float:
    if pd.isna(count) or pd.isna(denom) or denom <= 0:
        return np.nan
    return math.log10((count + SMOOTHING_COUNT) / (denom + 1.0))


def choose_covariates(df: pd.DataFrame, include_age: bool = True) -> list[str]:
    covs: list[str] = []
    if include_age:
        covs.append("age_years")
    if "sex" in df.columns and df["sex"].astype("string").nunique(dropna=True) > 1:
        covs.append("C(sex)")
    if "self_reported_ethnicity" in df.columns and df["self_reported_ethnicity"].astype("string").nunique(dropna=True) > 1:
        covs.append("C(self_reported_ethnicity)")
    return covs


def clr_transform(df: pd.DataFrame, pseudocount: float = CLR_PSEUDOCOUNT) -> pd.DataFrame:
    x = df.astype(float).copy()
    x = x + pseudocount
    x = x.div(x.sum(axis=1), axis=0)
    gm = np.exp(np.log(x).mean(axis=1))
    clr = np.log(x.div(gm, axis=0))
    return clr


def load_full_obs(input_h5ad: Path) -> pd.DataFrame:
    if not input_h5ad.exists():
        raise FileNotFoundError(f"Input H5AD not found: {input_h5ad}")
    logging.info("Loading full H5AD in backed mode: %s", input_h5ad)
    adata = ad.read_h5ad(input_h5ad, backed="r")
    obs = adata.obs.copy()
    obs.insert(0, "cell_id", obs.index.astype("string"))
    logging.info("Loaded full object: %s cells x %s genes", f"{adata.n_obs:,}", f"{adata.n_vars:,}")
    return obs


def build_analysis_cell_table(full_obs: pd.DataFrame, phase0_5_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    logging.info("Loading Phase 0.5 refined outputs from %s", phase0_5_dir)
    cell_meta = load_table(phase0_5_dir / "phase0_5_cell_metadata_refined")
    donor_master = load_table(phase0_5_dir / "phase0_5_donor_master_refined")

    for df in [full_obs, cell_meta, donor_master]:
        for col in [c for c in [
            "cell_id", "donor_id", "major_cell_type_refined", "author_cell_type",
            "age_group2", "age_group4", "sex", "self_reported_ethnicity", "Country"
        ] if c in df.columns]:
            df[col] = normalize_string_series(df[col])

    donor_master["age_group2"] = canonicalize_age_group2(donor_master["age_group2"])
    donor_master["age_group4"] = canonicalize_age_group4(donor_master["age_group4"])
    donor_master["phase1_include_default"] = donor_master["phase1_include_default"].fillna(False).astype(bool)
    donor_master["likely_control"] = donor_master["likely_control"].fillna(False).astype(bool)
    donor_master = set_categorical_orders(donor_master)

    merged = full_obs[["cell_id"]].merge(
        cell_meta,
        on="cell_id",
        how="left",
        validate="one_to_one",
    )

    n_unmapped = int(merged["major_cell_type_refined"].isna().sum())
    if n_unmapped > 0:
        logging.warning("%s cells from the full object have no refined metadata; they will be excluded.", f"{n_unmapped:,}")

    merged = merged[merged["donor_id"].notna() & merged["major_cell_type_refined"].notna()].copy()

    analysis_donors = donor_master[
        donor_master["phase1_include_default"] & ~donor_master["likely_control"]
    ].copy()

    merged = merged[merged["donor_id"].isin(analysis_donors["donor_id"])].copy()

    donor_cols = [
        "donor_id", "age_years", "age_group2", "age_group4", "sex",
        "self_reported_ethnicity", "Country", "phase1_include_default", "likely_control"
    ]
    donor_attach = analysis_donors[donor_cols].drop_duplicates("donor_id")
    merged = merged.drop(columns=[c for c in donor_cols if c in merged.columns and c != "donor_id"], errors="ignore")
    merged = merged.merge(donor_attach, on="donor_id", how="left", validate="many_to_one")

    merged["is_b_major"] = merged["major_cell_type_refined"].eq(PRIMARY_BCELL_MAJOR)
    merged["is_b_fine_locked"] = merged["author_cell_type"].isin(LOCKED_B_SUBTYPES)
    merged["is_platelet"] = merged["major_cell_type_refined"].eq("Platelet")

    return merged, analysis_donors


def build_donor_denominators(cells: pd.DataFrame, analysis_donors: pd.DataFrame) -> pd.DataFrame:
    denom = (
        cells.groupby("donor_id", observed=False)
        .agg(
            total_cells_all=("cell_id", "size"),
            total_cells_no_platelet=("is_platelet", lambda x: int((~x).sum())),
            total_b_cells_major=("is_b_major", "sum"),
            total_b_cells_fine_locked=("is_b_fine_locked", "sum"),
        )
        .reset_index()
    )

    donor_cols = [
        "donor_id", "age_years", "age_group2", "age_group4", "sex",
        "self_reported_ethnicity", "Country"
    ]
    out = analysis_donors[donor_cols].drop_duplicates("donor_id").merge(
        denom, on="donor_id", how="left", validate="one_to_one"
    )

    for c in ["total_cells_all", "total_cells_no_platelet", "total_b_cells_major", "total_b_cells_fine_locked"]:
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0).astype(int)

    out["eligible_within_b_main"] = out["total_b_cells_fine_locked"] >= MIN_FINE_LOCKED_B_PER_DONOR
    return set_categorical_orders(out)


def build_donor_subtype_backbone(cells: pd.DataFrame, donor_denom: pd.DataFrame) -> pd.DataFrame:
    subtype_cells = cells[cells["author_cell_type"].isin(LOCKED_B_SUBTYPES)].copy()

    counts = (
        subtype_cells.groupby(["donor_id", "author_cell_type"], observed=False)
        .size()
        .reset_index(name="subtype_count")
        .rename(columns={"author_cell_type": "subtype"})
    )

    grid = pd.MultiIndex.from_product(
        [donor_denom["donor_id"].tolist(), LOCKED_B_SUBTYPES],
        names=["donor_id", "subtype"]
    ).to_frame(index=False)

    backbone = grid.merge(counts, on=["donor_id", "subtype"], how="left")
    backbone["subtype_count"] = backbone["subtype_count"].fillna(0).astype(int)

    backbone = backbone.merge(donor_denom, on="donor_id", how="left", validate="many_to_one")

    backbone["subtype_present"] = backbone["subtype_count"] > 0

    backbone["frac_within_b_fine_locked"] = np.where(
        backbone["total_b_cells_fine_locked"] > 0,
        backbone["subtype_count"] / backbone["total_b_cells_fine_locked"],
        np.nan,
    )

    backbone["frac_within_b_major"] = np.where(
        backbone["total_b_cells_major"] > 0,
        backbone["subtype_count"] / backbone["total_b_cells_major"],
        np.nan,
    )

    backbone["frac_among_pbmc_all"] = np.where(
        backbone["total_cells_all"] > 0,
        backbone["subtype_count"] / backbone["total_cells_all"],
        np.nan,
    )
    backbone["frac_among_pbmc_no_platelet"] = np.where(
        backbone["total_cells_no_platelet"] > 0,
        backbone["subtype_count"] / backbone["total_cells_no_platelet"],
        np.nan,
    )

    backbone["log10_frac_within_b_fine_locked"] = [
        safe_log10_prop(c, d) for c, d in zip(backbone["subtype_count"], backbone["total_b_cells_fine_locked"])
    ]
    backbone["log10_frac_within_b_major"] = [
        safe_log10_prop(c, d) for c, d in zip(backbone["subtype_count"], backbone["total_b_cells_major"])
    ]
    backbone["log10_frac_among_pbmc_all"] = [
        safe_log10_prop(c, d) for c, d in zip(backbone["subtype_count"], backbone["total_cells_all"])
    ]
    backbone["log10_frac_among_pbmc_no_platelet"] = [
        safe_log10_prop(c, d) for c, d in zip(backbone["subtype_count"], backbone["total_cells_no_platelet"])
    ]

    return set_categorical_orders(backbone)


def summarize_subtype_qc(backbone: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for subtype, sub in backbone.groupby("subtype", observed=False):
        n_donors = int(sub["donor_id"].nunique())
        donors_nonzero = int(sub["subtype_present"].sum())
        prevalence = donors_nonzero / n_donors if n_donors > 0 else np.nan
        mean_count = float(sub["subtype_count"].mean()) if len(sub) else np.nan

        eligible_main = (
            prevalence >= MIN_SUBTYPE_PREVALENCE
            and mean_count >= MIN_SUBTYPE_MEAN_COUNT
            and donors_nonzero >= MIN_NONZERO_DONORS
        )

        sparse_reason = []
        if prevalence < MIN_SUBTYPE_PREVALENCE:
            sparse_reason.append("low_prevalence")
        if mean_count < MIN_SUBTYPE_MEAN_COUNT:
            sparse_reason.append("low_mean_count")
        if donors_nonzero < MIN_NONZERO_DONORS:
            sparse_reason.append("few_nonzero_donors")

        rows.append({
            "subtype": subtype,
            "n_donors": n_donors,
            "donors_nonzero": donors_nonzero,
            "prevalence": prevalence,
            "mean_count_per_donor": mean_count,
            "median_count_per_donor": float(sub["subtype_count"].median()),
            "eligible_main_model": bool(eligible_main),
            "sparse_rule": "main_model" if eligible_main else "prevalence_model",
            "sparse_reason": ";".join(sparse_reason) if sparse_reason else "none",
        })

    return pd.DataFrame(rows).sort_values(["eligible_main_model", "subtype"], ascending=[False, True]).reset_index(drop=True)


def fit_binomial_glm(
    df: pd.DataFrame,
    count_col: str,
    denom_col: str,
    formula_rhs: str,
) -> dict[str, Any]:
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


def fit_log10_ols(df: pd.DataFrame, value_col: str, formula_rhs: str) -> dict[str, Any]:
    if not STATSMODELS_AVAILABLE:
        return {"model_status": "missing_statsmodels"}

    tmp = df[df[value_col].notna()].copy()
    if len(tmp) < MIN_DONORS_FOR_MODEL:
        return {"model_status": "insufficient_donors"}

    try:
        fit = smf.ols(formula=f"{value_col} ~ {formula_rhs}", data=tmp).fit()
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


def fit_prevalence_logistic(df: pd.DataFrame, formula_rhs: str) -> dict[str, Any]:
    if not STATSMODELS_AVAILABLE:
        return {"model_status": "missing_statsmodels"}

    tmp = df.copy()
    if len(tmp) < MIN_DONORS_FOR_MODEL:
        return {"model_status": "insufficient_donors"}

    try:
        fit = smf.glm(
            formula=f"subtype_present ~ {formula_rhs}",
            data=tmp,
            family=sm.families.Binomial(),
        ).fit()
        return {
            "model_status": "ok",
            "formula": f"subtype_present ~ {formula_rhs}",
            "n_donors": int(tmp["donor_id"].nunique()),
            "params": fit.params.to_dict(),
            "bse": fit.bse.to_dict(),
            "pvalues": fit.pvalues.to_dict(),
        }
    except Exception as e:
        return {"model_status": f"model_failed:{type(e).__name__}"}


def extract_named_term(result: dict[str, Any], pattern: str) -> tuple[float, float, float]:
    params = result.get("params", {})
    bse = result.get("bse", {})
    pvalues = result.get("pvalues", {})
    term = next((k for k in params.keys() if pattern in str(k)), None)
    if term is None:
        return np.nan, np.nan, np.nan
    return (
        float(params.get(term, np.nan)),
        float(bse.get(term, np.nan)),
        float(pvalues.get(term, np.nan)),
    )


def run_primary_and_sensitivity_models(backbone: pd.DataFrame, qc: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    primary_rows = []
    sensitivity_rows = []
    prevalence_rows = []

    eligible_donors = backbone[backbone["eligible_within_b_main"]].copy()

    for subtype in LOCKED_B_SUBTYPES:
        sub = eligible_donors[eligible_donors["subtype"] == subtype].copy()
        subtype_rule = qc.loc[qc["subtype"] == subtype, "sparse_rule"].iloc[0]

        if subtype_rule == "main_model":
            count_res_cont = fit_binomial_glm(
                sub,
                count_col="subtype_count",
                denom_col="total_b_cells_fine_locked",
                formula_rhs="age_years + C(sex) + C(self_reported_ethnicity)",
            )
            coef, se, pval = extract_named_term(count_res_cont, "age_years")
            primary_rows.append({
                "subtype": subtype,
                "analysis_family": "primary_withinB_count",
                "age_lens": "continuous",
                "coef": coef,
                "se": se,
                "pvalue": pval,
                "model_status": count_res_cont.get("model_status"),
                "pearson_dispersion": count_res_cont.get("pearson_dispersion", np.nan),
                "overdispersed_flag": count_res_cont.get("overdispersed_flag", False),
                "formula": count_res_cont.get("formula"),
            })

            sub_ext = sub[sub["age_group4"].astype("string").isin(EXTREME_BINS)].copy()
            if len(sub_ext):
                count_res_ext = fit_binomial_glm(
                    sub_ext,
                    count_col="subtype_count",
                    denom_col="total_b_cells_fine_locked",
                    formula_rhs="C(age_group4, Treatment(reference='19_32')) + C(sex) + C(self_reported_ethnicity)",
                )
                coef, se, pval = extract_named_term(count_res_ext, "50_77")
                primary_rows.append({
                    "subtype": subtype,
                    "analysis_family": "primary_withinB_count",
                    "age_lens": "extreme_19_32_vs_50_77",
                    "coef": coef,
                    "se": se,
                    "pvalue": pval,
                    "model_status": count_res_ext.get("model_status"),
                    "pearson_dispersion": count_res_ext.get("pearson_dispersion", np.nan),
                    "overdispersed_flag": count_res_ext.get("overdispersed_flag", False),
                    "formula": count_res_ext.get("formula"),
                })

            sens_cont = fit_log10_ols(
                sub,
                value_col="log10_frac_within_b_fine_locked",
                formula_rhs="age_years + C(sex) + C(self_reported_ethnicity)",
            )
            coef, se, pval = extract_named_term(sens_cont, "age_years")
            sensitivity_rows.append({
                "subtype": subtype,
                "analysis_family": "sensitivity_withinB_log10",
                "age_lens": "continuous",
                "coef": coef,
                "se": se,
                "pvalue": pval,
                "model_status": sens_cont.get("model_status"),
                "r2": sens_cont.get("r2", np.nan),
                "formula": sens_cont.get("formula"),
            })

        else:
            prev_cont = fit_prevalence_logistic(
                sub,
                formula_rhs="age_years + C(sex) + C(self_reported_ethnicity)",
            )
            coef, se, pval = extract_named_term(prev_cont, "age_years")
            prevalence_rows.append({
                "subtype": subtype,
                "analysis_family": "sparse_prevalence",
                "age_lens": "continuous",
                "coef": coef,
                "se": se,
                "pvalue": pval,
                "model_status": prev_cont.get("model_status"),
                "formula": prev_cont.get("formula"),
            })

    primary_df = ensure_columns(pd.DataFrame(primary_rows), PRIMARY_MODEL_COLS)
    sensitivity_df = ensure_columns(pd.DataFrame(sensitivity_rows), SENSITIVITY_MODEL_COLS)
    prevalence_df = ensure_columns(pd.DataFrame(prevalence_rows), PREVALENCE_MODEL_COLS)

    if len(primary_df):
        primary_df["fdr_bh"] = benjamini_hochberg(primary_df["pvalue"])
    if len(sensitivity_df):
        sensitivity_df["fdr_bh"] = benjamini_hochberg(sensitivity_df["pvalue"])
    if len(prevalence_df):
        prevalence_df["fdr_bh"] = benjamini_hochberg(prevalence_df["pvalue"])

    return primary_df, sensitivity_df, prevalence_df


def run_secondary_pbmc_models(backbone: pd.DataFrame, qc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    eligible_donors = backbone[backbone["eligible_within_b_main"]].copy()

    for subtype in LOCKED_B_SUBTYPES:
        if not bool(qc.loc[qc["subtype"] == subtype, "eligible_main_model"].iloc[0]):
            continue

        sub = eligible_donors[eligible_donors["subtype"] == subtype].copy()

        for value_col, label in [
            ("log10_frac_among_pbmc_all", "among_pbmc_all"),
            ("log10_frac_among_pbmc_no_platelet", "among_pbmc_no_platelet"),
        ]:
            res = fit_log10_ols(
                sub,
                value_col=value_col,
                formula_rhs="age_years + C(sex) + C(self_reported_ethnicity)",
            )
            coef, se, pval = extract_named_term(res, "age_years")
            rows.append({
                "subtype": subtype,
                "analysis_family": "secondary_pbmc_log10",
                "endpoint": label,
                "coef": coef,
                "se": se,
                "pvalue": pval,
                "model_status": res.get("model_status"),
                "r2": res.get("r2", np.nan),
                "formula": res.get("formula"),
            })

    out = pd.DataFrame(rows)
    if len(out):
        out["fdr_bh"] = benjamini_hochberg(out["pvalue"])
    return out


def run_age_sex_interaction_models(backbone: pd.DataFrame, qc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    eligible_donors = backbone[backbone["eligible_within_b_main"]].copy()

    for subtype in LOCKED_B_SUBTYPES:
        if not bool(qc.loc[qc["subtype"] == subtype, "eligible_main_model"].iloc[0]):
            continue

        sub = eligible_donors[eligible_donors["subtype"] == subtype].copy()
        res = fit_log10_ols(
            sub,
            value_col="log10_frac_within_b_fine_locked",
            formula_rhs="age_years * C(sex) + C(self_reported_ethnicity)",
        )
        coef, se, pval = extract_named_term(res, "age_years:C(sex)")
        rows.append({
            "subtype": subtype,
            "analysis_family": "age_sex_interaction",
            "coef": coef,
            "se": se,
            "pvalue": pval,
            "model_status": res.get("model_status"),
            "r2": res.get("r2", np.nan),
            "formula": res.get("formula"),
        })

    out = ensure_columns(pd.DataFrame(rows), INTERACTION_MODEL_COLS)
    if len(out):
        out["fdr_bh"] = benjamini_hochberg(out["pvalue"])
    return out


def run_global_composition_tests(backbone: pd.DataFrame) -> pd.DataFrame:
    rows = []

    donor_level = backbone[backbone["eligible_within_b_main"]].copy()
    donor_level = donor_level.pivot_table(
        index=["donor_id", "age_group4", "age_years", "sex", "self_reported_ethnicity"],
        columns="subtype",
        values="frac_within_b_fine_locked",
        fill_value=0.0,
        observed=False,
    ).reset_index()

    subtype_matrix = donor_level[LOCKED_B_SUBTYPES].copy()
    clr = clr_transform(subtype_matrix)

    for label, keep_groups in [
        ("primary_extreme", EXTREME_BINS),
        ("secondary_agegroup4_all", AGE4_ORDER),
    ]:
        tmp = donor_level[donor_level["age_group4"].astype("string").isin(keep_groups)].copy()
        if len(tmp) < MIN_DONORS_FOR_MODEL:
            rows.append({
                "analysis_family": "global_composition",
                "test_label": label,
                "n_donors": int(len(tmp)),
                "permanova_status": "insufficient_donors",
                "permanova_pvalue": np.nan,
                "permanova_stat": np.nan,
                "permdisp_status": "insufficient_donors",
                "permdisp_pvalue": np.nan,
                "permdisp_stat": np.nan,
            })
            continue

        clr_tmp = clr.loc[tmp.index, :].copy()

        if SKBIO_AVAILABLE and SCIPY_AVAILABLE:
            try:
                dist = squareform(pdist(clr_tmp.values, metric="euclidean"))
                dm = DistanceMatrix(dist, ids=tmp["donor_id"].astype(str).tolist())

                perm = permanova(dm, grouping=tmp["age_group4"].astype(str).tolist(), permutations=PERMUTATIONS)
                try:
                    disp = permdisp(dm, grouping=tmp["age_group4"].astype(str).tolist(), permutations=PERMUTATIONS)
                    permdisp_status = "ok"
                    permdisp_pvalue = float(disp["p-value"])
                    permdisp_stat = float(disp["test statistic"])
                except Exception:
                    permdisp_status = "failed"
                    permdisp_pvalue = np.nan
                    permdisp_stat = np.nan

                rows.append({
                    "analysis_family": "global_composition",
                    "test_label": label,
                    "n_donors": int(len(tmp)),
                    "permanova_status": "ok",
                    "permanova_pvalue": float(perm["p-value"]),
                    "permanova_stat": float(perm["test statistic"]),
                    "permdisp_status": permdisp_status,
                    "permdisp_pvalue": permdisp_pvalue,
                    "permdisp_stat": permdisp_stat,
                })
            except Exception as e:
                rows.append({
                    "analysis_family": "global_composition",
                    "test_label": label,
                    "n_donors": int(len(tmp)),
                    "permanova_status": f"failed:{type(e).__name__}",
                    "permanova_pvalue": np.nan,
                    "permanova_stat": np.nan,
                    "permdisp_status": "not_run",
                    "permdisp_pvalue": np.nan,
                    "permdisp_stat": np.nan,
                })
        else:
            rows.append({
                "analysis_family": "global_composition",
                "test_label": label,
                "n_donors": int(len(tmp)),
                "permanova_status": "missing_skbio_or_scipy",
                "permanova_pvalue": np.nan,
                "permanova_stat": np.nan,
                "permdisp_status": "missing_skbio_or_scipy",
                "permdisp_pvalue": np.nan,
                "permdisp_stat": np.nan,
            })

    return pd.DataFrame(rows)


def build_evidence_summary(
    primary_df: pd.DataFrame,
    sensitivity_df: pd.DataFrame,
    prevalence_df: pd.DataFrame,
    interaction_df: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for subtype in LOCKED_B_SUBTYPES:
        pri = safe_subset_by_subtype(primary_df, subtype)
        sen = safe_subset_by_subtype(sensitivity_df, subtype)
        prev = safe_subset_by_subtype(prevalence_df, subtype)
        inter = safe_subset_by_subtype(interaction_df, subtype)

        robust = False
        suggestive = False

        if len(pri):
            robust = bool((pri["fdr_bh"] < 0.05).any())
        if not robust and (len(sen) or len(prev)):
            suggestive = bool(
                (len(sen) and (sen["fdr_bh"] < 0.10).any()) or
                (len(prev) and (prev["fdr_bh"] < 0.10).any())
            )

        if robust:
            call = "robust"
        elif suggestive:
            call = "suggestive"
        else:
            call = "stable"

        rows.append({
            "subtype": subtype,
            "primary_min_fdr": float(pri["fdr_bh"].min()) if len(pri) else np.nan,
            "sensitivity_min_fdr": float(sen["fdr_bh"].min()) if len(sen) else np.nan,
            "prevalence_min_fdr": float(prev["fdr_bh"].min()) if len(prev) else np.nan,
            "interaction_min_fdr": float(inter["fdr_bh"].min()) if len(inter) else np.nan,
            "summary_call": call,
        })

    return pd.DataFrame(rows)


def make_placeholder_outputs(out_dir: Path) -> None:
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aim 2 B-cell subtype composition workflow skeleton")
    parser.add_argument("--input-h5ad", type=Path, default=DEFAULT_INPUT_H5AD)
    parser.add_argument("--phase0-5-dir", type=Path, default=DEFAULT_PHASE0_5_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    setup_logging()

    cfg = Aim2Config(
        input_h5ad=args.input_h5ad,
        phase0_5_dir=args.phase0_5_dir,
        out_dir=args.out_dir,
    )
    cfg.out_dir.mkdir(parents=True, exist_ok=True)

    logging.info("=== Aim 2: B-cell subtype composition analysis ===")
    logging.info("Config: %s", json.dumps({
        "input_h5ad": str(cfg.input_h5ad),
        "phase0_5_dir": str(cfg.phase0_5_dir),
        "out_dir": str(cfg.out_dir),
    }, indent=2))

    full_obs = load_full_obs(cfg.input_h5ad)
    cells, analysis_donors = build_analysis_cell_table(full_obs, cfg.phase0_5_dir)

    donor_denom = build_donor_denominators(cells, analysis_donors)

    backbone = build_donor_subtype_backbone(cells, donor_denom)

    subtype_qc = summarize_subtype_qc(backbone)

    primary_df, sensitivity_df, prevalence_df = run_primary_and_sensitivity_models(backbone, subtype_qc)
    secondary_pbmc_df = run_secondary_pbmc_models(backbone, subtype_qc)
    interaction_df = run_age_sex_interaction_models(backbone, subtype_qc)

    global_comp_df = run_global_composition_tests(backbone)

    evidence_df = build_evidence_summary(primary_df, sensitivity_df, prevalence_df, interaction_df)

    save_table(donor_denom, cfg.out_dir / "aim2_donor_denominators")
    save_table(backbone, cfg.out_dir / "aim2_donor_subtype_backbone")
    save_table(subtype_qc, cfg.out_dir / "aim2_subtype_qc")
    save_table(primary_df, cfg.out_dir / "aim2_primary_withinB_count_models")
    save_table(sensitivity_df, cfg.out_dir / "aim2_sensitivity_withinB_log10_models")
    save_table(prevalence_df, cfg.out_dir / "aim2_sparse_prevalence_models")
    save_table(secondary_pbmc_df, cfg.out_dir / "aim2_secondary_pbmc_models")
    save_table(interaction_df, cfg.out_dir / "aim2_age_sex_interaction_models")
    save_table(global_comp_df, cfg.out_dir / "aim2_global_composition_tests")
    save_table(evidence_df, cfg.out_dir / "aim2_evidence_summary")

    make_placeholder_outputs(cfg.out_dir)

    logging.info("Aim 2 skeleton workflow completed.")
    logging.info("Saved backbone rows: %s", f"{len(backbone):,}")
    logging.info("Saved subtype QC rows: %s", f"{len(subtype_qc):,}")
    logging.info("Saved primary model rows: %s", f"{len(primary_df):,}")


if __name__ == "__main__":
    main()