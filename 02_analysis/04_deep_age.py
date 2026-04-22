import argparse
import json
import logging
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from scipy.stats import kruskal, mannwhitneyu, spearmanr
    SCIPY_AVAILABLE = True
except Exception:
    SCIPY_AVAILABLE = False

try:
    import statsmodels.formula.api as smf
    from statsmodels.stats.multitest import multipletests
    STATSMODELS_AVAILABLE = True
except Exception:
    STATSMODELS_AVAILABLE = False

DEFAULT_PHASE0_5_DIR = Path("/mnt/18T/chibao/atlas/data/02_phase0_5")
DEFAULT_OUT_DIR = Path("/mnt/18T/chibao/atlas/data/04_phase1_age_deep")

import argparse
import json
import logging
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from scipy.stats import kruskal, mannwhitneyu, spearmanr
    SCIPY_AVAILABLE = True
except Exception:
    SCIPY_AVAILABLE = False

try:
    import statsmodels.formula.api as smf
    from statsmodels.stats.multitest import multipletests
    STATSMODELS_AVAILABLE = True
except Exception:
    STATSMODELS_AVAILABLE = False

# -------------------- DEFAULT CONFIG --------------------
DEFAULT_PHASE0_5_DIR = Path("/mnt/18T/chibao/atlas/data/02_phase0_5")
DEFAULT_OUT_DIR = Path("/mnt/18T/chibao/atlas/data/04_phase1_age_deep")

USE_PHASE1_INCLUDE_DEFAULT = True
EXCLUDE_LIKELY_CONTROLS = True
INCLUDE_COUNTRY_IN_MODEL = False

MAJOR_CELL_ORDER = [
    "B_cell",
    "HSPC",
    "Myeloid",
    "NK_cell",
    "Plasma",
    "pDC",
    "Platelet",
    "T_cell",
    "Other_or_review",
]

AGE2_ORDER = ["young_under50", "old_50plus"]
AGE4_ORDER = ["19_32", "33_40", "41_49", "50_77"]
EXTREME_AGE4_ORDER = ["19_32", "50_77"]

SMOOTHING_COUNT = 0.5
MIN_DONORS_PER_AGE_GROUP_FOR_MODEL = 8
MIN_DONORS_FOR_CONTINUOUS_MODEL = 20
MIN_DONORS_PER_STRATUM_FOR_SLOPE = 10
TOP_N_CELLTYPES_FOR_STRATIFIED_FIG = 4


# -------------------- HELPERS --------------------
def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deep age-focused donor-level immune composition analysis for AIDA."
    )
    parser.add_argument("--phase0-5-dir", type=Path, default=DEFAULT_PHASE0_5_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--include-country-in-model", action="store_true")
    parser.add_argument("--keep-likely-controls", action="store_true")
    parser.add_argument("--no-phase1-default-filter", action="store_true")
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
    return out.where(out.isin(AGE2_ORDER), pd.NA)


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


def set_orders(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "age_group2" in df.columns:
        df["age_group2"] = pd.Categorical(df["age_group2"], categories=AGE2_ORDER, ordered=True)
    if "age_group4" in df.columns:
        df["age_group4"] = pd.Categorical(df["age_group4"], categories=AGE4_ORDER, ordered=True)
    if "age_extreme" in df.columns:
        df["age_extreme"] = pd.Categorical(df["age_extreme"], categories=EXTREME_AGE4_ORDER, ordered=True)
    return df


def ensure_columns(df: pd.DataFrame, cols: list[str], fill_value: int = 0) -> pd.DataFrame:
    for col in cols:
        if col not in df.columns:
            df[col] = fill_value
    return df


def bh_adjust(pvals: pd.Series) -> pd.Series:
    p = pd.to_numeric(pvals, errors="coerce")
    mask = p.notna()
    out = pd.Series(np.nan, index=p.index, dtype=float)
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
    original = np.empty(n, dtype=float)
    original[order] = adj
    out.loc[mask] = original
    return out


def effect_direction_label(x: float | None) -> str:
    if x is None or pd.isna(x):
        return "NA"
    if x > 0:
        return "positive"
    if x < 0:
        return "negative"
    return "zero"


def choose_covariates(
    df: pd.DataFrame,
    include_country: bool,
    exclude: set[str] | None = None,
) -> list[str]:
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


def signed_neglog10(fdr: float | None, effect: float | None, floor: float = 1e-300) -> float:
    if fdr is None or pd.isna(fdr):
        return np.nan
    val = -math.log10(max(float(fdr), floor))
    if effect is None or pd.isna(effect):
        return val
    return val if effect >= 0 else -val


# -------------------- DATA BUILD --------------------
def build_cohort_tables(
    phase0_5_dir: Path,
    use_phase1_include_default: bool,
    exclude_likely_controls: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    donor_master = load_table(phase0_5_dir / "phase0_5_donor_master_refined")
    donor_major = load_table(phase0_5_dir / "phase0_5_donor_major_cell_counts_refined")

    donor_master = donor_master.copy()
    donor_major = donor_major.copy()

    for col in ["donor_id", "sex", "self_reported_ethnicity", "Country"]:
        if col in donor_master.columns:
            donor_master[col] = normalize_string_series(donor_master[col])

    if "age_group2" in donor_master.columns:
        donor_master["age_group2_original"] = normalize_string_series(donor_master["age_group2"])
        donor_master["age_group2"] = canonicalize_age_group2(donor_master["age_group2"])
    if "age_group4" in donor_master.columns:
        donor_master["age_group4_original"] = normalize_string_series(donor_master["age_group4"])
        donor_master["age_group4"] = canonicalize_age_group4(donor_master["age_group4"])

    donor_major = ensure_columns(donor_major, MAJOR_CELL_ORDER, fill_value=0)
    donor_major[MAJOR_CELL_ORDER] = donor_major[MAJOR_CELL_ORDER].fillna(0).astype(int)

    donor_df = donor_master.merge(donor_major, on="donor_id", how="left", suffixes=("", "_count"))

    if use_phase1_include_default and "phase1_include_default" in donor_df.columns:
        cohort = donor_df[donor_df["phase1_include_default"].fillna(False)].copy()
    else:
        cohort = donor_df.copy()

    if exclude_likely_controls and "likely_control" in cohort.columns:
        cohort = cohort[~cohort["likely_control"].fillna(False)].copy()

    if "paper_like_step1_ready_no_platelet" in cohort.columns:
        cohort = cohort[cohort["paper_like_step1_ready_no_platelet"].fillna(False)].copy()

    count_sum = cohort[MAJOR_CELL_ORDER].sum(axis=1)
    cohort["sum_major_counts"] = count_sum
    cohort["count_sum_matches_total_cells_all"] = count_sum.eq(cohort["total_cells_all"])

    cohort["age_extreme"] = np.where(
        cohort["age_group4"].astype("string") == "19_32",
        "19_32",
        np.where(cohort["age_group4"].astype("string") == "50_77", "50_77", pd.NA),
    )
    cohort["age_extreme"] = pd.Series(cohort["age_extreme"], index=cohort.index, dtype="string")

    donor_df = set_orders(donor_df)
    cohort = set_orders(cohort)
    return donor_df, cohort


def build_long_proportion_table(cohort: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, row in cohort.iterrows():
        denom_primary = float(row["total_cells_all"])
        denom_no_platelet = float(row["total_cells_no_platelet"])
        for cell_type in MAJOR_CELL_ORDER:
            count = int(row[cell_type])
            prop_primary = count / denom_primary if denom_primary > 0 else np.nan
            prop_no_platelet = np.nan
            if cell_type != "Platelet" and denom_no_platelet > 0:
                prop_no_platelet = count / denom_no_platelet
            rows.append(
                {
                    "donor_id": row["donor_id"],
                    "age_years": row.get("age_years", np.nan),
                    "age_group2": row.get("age_group2", pd.NA),
                    "age_group4": row.get("age_group4", pd.NA),
                    "age_extreme": row.get("age_extreme", pd.NA),
                    "sex": row.get("sex", pd.NA),
                    "self_reported_ethnicity": row.get("self_reported_ethnicity", pd.NA),
                    "Country": row.get("Country", pd.NA),
                    "major_cell_type_refined": cell_type,
                    "count": count,
                    "denom_primary_all_cells": denom_primary,
                    "denom_sensitivity_no_platelet": denom_no_platelet,
                    "prop_primary_all_cells": prop_primary,
                    "prop_sensitivity_no_platelet": prop_no_platelet,
                    "log10_prop_primary_all_cells": math.log10((count + SMOOTHING_COUNT) / (denom_primary + 1.0)) if denom_primary > 0 else np.nan,
                    "log10_prop_sensitivity_no_platelet": math.log10((count + SMOOTHING_COUNT) / (denom_no_platelet + 1.0)) if (cell_type != "Platelet" and denom_no_platelet > 0) else np.nan,
                }
            )
    long_df = pd.DataFrame(rows)
    return set_orders(long_df)


# -------------------- AUDIT TABLES --------------------
def build_balance_tables(cohort: pd.DataFrame) -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}

    tables["sex_by_agegroup2"] = (
        pd.crosstab(cohort["sex"], cohort["age_group2"], dropna=False)
        .reset_index()
        .rename_axis(None, axis=1)
    )
    tables["sex_by_agegroup4"] = (
        pd.crosstab(cohort["sex"], cohort["age_group4"], dropna=False)
        .reset_index()
        .rename_axis(None, axis=1)
    )
    tables["ethnicity_by_agegroup2"] = (
        pd.crosstab(cohort["self_reported_ethnicity"], cohort["age_group2"], dropna=False)
        .reset_index()
        .rename_axis(None, axis=1)
    )
    tables["ethnicity_by_agegroup4"] = (
        pd.crosstab(cohort["self_reported_ethnicity"], cohort["age_group4"], dropna=False)
        .reset_index()
        .rename_axis(None, axis=1)
    )

    tables["age_summary_by_sex"] = (
        cohort.groupby("sex", observed=False)
        .agg(
            n_donors=("donor_id", "nunique"),
            min_age=("age_years", "min"),
            median_age=("age_years", "median"),
            max_age=("age_years", "max"),
        )
        .reset_index()
    )
    tables["age_summary_by_ethnicity"] = (
        cohort.groupby("self_reported_ethnicity", observed=False)
        .agg(
            n_donors=("donor_id", "nunique"),
            min_age=("age_years", "min"),
            median_age=("age_years", "median"),
            max_age=("age_years", "max"),
        )
        .reset_index()
    )
    return tables


def summarize_cohort(cohort: pd.DataFrame) -> dict[str, Any]:
    return {
        "n_donors": int(cohort["donor_id"].nunique()),
        "age_group2_counts": cohort["age_group2"].value_counts(dropna=False).to_dict(),
        "age_group4_counts": cohort["age_group4"].value_counts(dropna=False).to_dict(),
        "age_extreme_counts": cohort["age_extreme"].value_counts(dropna=False).to_dict(),
        "sex_counts": cohort["sex"].value_counts(dropna=False).to_dict(),
        "ethnicity_counts": cohort["self_reported_ethnicity"].value_counts(dropna=False).to_dict(),
        "country_counts": cohort["Country"].value_counts(dropna=False).to_dict() if "Country" in cohort.columns else {},
        "median_total_cells_all": float(pd.to_numeric(cohort["total_cells_all"], errors="coerce").median()),
        "median_total_cells_no_platelet": float(pd.to_numeric(cohort["total_cells_no_platelet"], errors="coerce").median()),
        "count_sum_matches_total_cells_all_all_donors": bool(cohort["count_sum_matches_total_cells_all"].all()),
        "major_cell_totals_included_cohort": {
            ct: int(pd.to_numeric(cohort[ct], errors="coerce").sum()) for ct in MAJOR_CELL_ORDER
        },
    }


# -------------------- MODELING --------------------
def fit_agegroup2_models(long_df: pd.DataFrame, value_col: str, analysis_label: str, include_country: bool) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for cell_type in MAJOR_CELL_ORDER:
        if analysis_label == "no_platelet" and cell_type == "Platelet":
            continue
        sub = long_df[long_df["major_cell_type_refined"] == cell_type].copy()
        sub = sub[sub[value_col].notna()].copy()
        sub = set_orders(sub)

        n_young = int(sub.loc[sub["age_group2"].astype("string") == "young_under50", "donor_id"].nunique())
        n_old = int(sub.loc[sub["age_group2"].astype("string") == "old_50plus", "donor_id"].nunique())
        med_young = sub.loc[sub["age_group2"].astype("string") == "young_under50", value_col].median()
        med_old = sub.loc[sub["age_group2"].astype("string") == "old_50plus", value_col].median()

        rec: dict[str, Any] = {
            "major_cell_type_refined": cell_type,
            "analysis": analysis_label,
            "n_donors": int(sub["donor_id"].nunique()),
            "n_young": n_young,
            "n_old": n_old,
            "median_young": med_young,
            "median_old": med_old,
            "delta_median_old_minus_young": med_old - med_young if pd.notna(med_old) and pd.notna(med_young) else np.nan,
            "mw_pvalue": np.nan,
            "model_formula": pd.NA,
            "age_coef_old_vs_young": np.nan,
            "age_pvalue_old_vs_young": np.nan,
            "model_r2": np.nan,
            "model_status": "not_run",
        }

        if SCIPY_AVAILABLE and n_young > 0 and n_old > 0:
            try:
                rec["mw_pvalue"] = float(
                    mannwhitneyu(
                        sub.loc[sub["age_group2"].astype("string") == "young_under50", value_col],
                        sub.loc[sub["age_group2"].astype("string") == "old_50plus", value_col],
                        alternative="two-sided",
                    ).pvalue
                )
            except Exception:
                pass

        can_model = STATSMODELS_AVAILABLE and n_young >= MIN_DONORS_PER_AGE_GROUP_FOR_MODEL and n_old >= MIN_DONORS_PER_AGE_GROUP_FOR_MODEL
        if can_model:
            covs = choose_covariates(sub, include_country=include_country)
            formula = f"{value_col} ~ C(age_group2, Treatment(reference='young_under50'))"
            if covs:
                formula += " + " + " + ".join(covs)
            rec["model_formula"] = formula
            try:
                fit = smf.ols(formula=formula, data=sub).fit()
                term = [x for x in fit.params.index if "age_group2" in str(x) and "old_50plus" in str(x)]
                if term:
                    rec["age_coef_old_vs_young"] = float(fit.params[term[0]])
                    rec["age_pvalue_old_vs_young"] = float(fit.pvalues[term[0]])
                    rec["model_r2"] = float(fit.rsquared)
                    rec["model_status"] = "ok"
                else:
                    rec["model_status"] = "age_term_not_found"
            except Exception as e:
                rec["model_status"] = f"model_failed:{type(e).__name__}"
        else:
            rec["model_status"] = "insufficient_donors"
        rows.append(rec)

    out = pd.DataFrame(rows)
    out["mw_fdr_bh"] = bh_adjust(out["mw_pvalue"])
    out["model_age_fdr_bh"] = bh_adjust(out["age_pvalue_old_vs_young"])
    out["direction_old_vs_young"] = out["age_coef_old_vs_young"].map(effect_direction_label)
    return out.sort_values("major_cell_type_refined").reset_index(drop=True)


def fit_continuous_age_models(long_df: pd.DataFrame, value_col: str, analysis_label: str, include_country: bool) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for cell_type in MAJOR_CELL_ORDER:
        if analysis_label == "no_platelet" and cell_type == "Platelet":
            continue
        sub = long_df[long_df["major_cell_type_refined"] == cell_type].copy()
        sub = sub[sub[value_col].notna() & sub["age_years"].notna()].copy()

        rec: dict[str, Any] = {
            "major_cell_type_refined": cell_type,
            "analysis": analysis_label,
            "n_donors": int(sub["donor_id"].nunique()),
            "spearman_r": np.nan,
            "spearman_pvalue": np.nan,
            "model_formula": pd.NA,
            "age_years_coef": np.nan,
            "age_years_pvalue": np.nan,
            "model_r2": np.nan,
            "model_status": "not_run",
        }

        if SCIPY_AVAILABLE and len(sub) >= 3:
            try:
                spr = spearmanr(sub["age_years"], sub[value_col], nan_policy="omit")
                rec["spearman_r"] = float(spr.statistic)
                rec["spearman_pvalue"] = float(spr.pvalue)
            except Exception:
                pass

        if STATSMODELS_AVAILABLE and sub["age_years"].notna().sum() >= MIN_DONORS_FOR_CONTINUOUS_MODEL:
            covs = choose_covariates(sub, include_country=include_country)
            formula = f"{value_col} ~ age_years"
            if covs:
                formula += " + " + " + ".join(covs)
            rec["model_formula"] = formula
            try:
                fit = smf.ols(formula=formula, data=sub).fit()
                if "age_years" in fit.params.index:
                    rec["age_years_coef"] = float(fit.params["age_years"])
                    rec["age_years_pvalue"] = float(fit.pvalues["age_years"])
                    rec["model_r2"] = float(fit.rsquared)
                    rec["model_status"] = "ok"
                else:
                    rec["model_status"] = "age_term_not_found"
            except Exception as e:
                rec["model_status"] = f"model_failed:{type(e).__name__}"
        else:
            rec["model_status"] = "insufficient_donors"
        rows.append(rec)

    out = pd.DataFrame(rows)
    out["spearman_fdr_bh"] = bh_adjust(out["spearman_pvalue"])
    out["model_age_years_fdr_bh"] = bh_adjust(out["age_years_pvalue"])
    out["direction_continuous_age"] = out["age_years_coef"].map(effect_direction_label)
    return out.sort_values("major_cell_type_refined").reset_index(drop=True)


def fit_agegroup4_models(long_df: pd.DataFrame, value_col: str, analysis_label: str, include_country: bool) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    age_terms = ["33_40", "41_49", "50_77"]

    for cell_type in MAJOR_CELL_ORDER:
        if analysis_label == "no_platelet" and cell_type == "Platelet":
            continue
        sub = long_df[long_df["major_cell_type_refined"] == cell_type].copy()
        sub = sub[sub[value_col].notna() & sub["age_group4"].notna()].copy()
        sub = set_orders(sub)

        rec: dict[str, Any] = {
            "major_cell_type_refined": cell_type,
            "analysis": analysis_label,
            "n_donors": int(sub["donor_id"].nunique()),
            "n_age_bins_present": int(sub["age_group4"].astype("string").nunique(dropna=True)),
            "kruskal_pvalue": np.nan,
            "overall_agegroup4_model_pvalue": np.nan,
            "model_formula": pd.NA,
            "model_r2": np.nan,
            "oldest_vs_youngest_coef": np.nan,
            "oldest_vs_youngest_pvalue": np.nan,
            "model_status": "not_run",
        }
        for term in age_terms:
            rec[f"coef_{term}_vs_19_32"] = np.nan
            rec[f"pvalue_{term}_vs_19_32"] = np.nan

        if SCIPY_AVAILABLE:
            groups = [
                g[value_col].dropna().to_numpy()
                for _, g in sub.groupby("age_group4", observed=False)
                if len(g[value_col].dropna()) > 0
            ]
            if len(groups) >= 2:
                try:
                    rec["kruskal_pvalue"] = float(kruskal(*groups).pvalue)
                except Exception:
                    pass

        if STATSMODELS_AVAILABLE and rec["n_age_bins_present"] >= 2 and rec["n_donors"] >= MIN_DONORS_FOR_CONTINUOUS_MODEL:
            covs = choose_covariates(sub, include_country=include_country)
            full_formula = f"{value_col} ~ C(age_group4, Treatment(reference='19_32'))"
            reduced_formula = f"{value_col} ~ 1"
            if covs:
                full_formula += " + " + " + ".join(covs)
                reduced_formula += " + " + " + ".join(covs)
            rec["model_formula"] = full_formula
            rec["overall_agegroup4_model_pvalue"] = compare_models_pvalue(full_formula, reduced_formula, sub)
            try:
                fit = smf.ols(formula=full_formula, data=sub).fit()
                rec["model_r2"] = float(fit.rsquared)
                for param in fit.params.index:
                    if "age_group4" not in str(param):
                        continue
                    for term in age_terms:
                        if term in str(param):
                            rec[f"coef_{term}_vs_19_32"] = float(fit.params[param])
                            rec[f"pvalue_{term}_vs_19_32"] = float(fit.pvalues[param])
                rec["oldest_vs_youngest_coef"] = rec["coef_50_77_vs_19_32"]
                rec["oldest_vs_youngest_pvalue"] = rec["pvalue_50_77_vs_19_32"]
                rec["model_status"] = "ok"
            except Exception as e:
                rec["model_status"] = f"model_failed:{type(e).__name__}"
        else:
            rec["model_status"] = "insufficient_donors"
        rows.append(rec)

    out = pd.DataFrame(rows)
    out["kruskal_fdr_bh"] = bh_adjust(out["kruskal_pvalue"])
    out["overall_agegroup4_fdr_bh"] = bh_adjust(out["overall_agegroup4_model_pvalue"])
    out["oldest_vs_youngest_fdr_bh"] = bh_adjust(out["oldest_vs_youngest_pvalue"])
    out["direction_oldest_vs_youngest"] = out["oldest_vs_youngest_coef"].map(effect_direction_label)
    return out.sort_values("major_cell_type_refined").reset_index(drop=True)


def fit_extreme_age_models(long_df: pd.DataFrame, value_col: str, analysis_label: str, include_country: bool) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for cell_type in MAJOR_CELL_ORDER:
        if analysis_label == "no_platelet" and cell_type == "Platelet":
            continue
        sub = long_df[long_df["major_cell_type_refined"] == cell_type].copy()
        sub = sub[sub[value_col].notna() & sub["age_extreme"].notna()].copy()
        sub = set_orders(sub)

        n_low = int(sub.loc[sub["age_extreme"].astype("string") == "19_32", "donor_id"].nunique())
        n_high = int(sub.loc[sub["age_extreme"].astype("string") == "50_77", "donor_id"].nunique())
        rec: dict[str, Any] = {
            "major_cell_type_refined": cell_type,
            "analysis": analysis_label,
            "n_donors": int(sub["donor_id"].nunique()),
            "n_19_32": n_low,
            "n_50_77": n_high,
            "mw_pvalue": np.nan,
            "model_formula": pd.NA,
            "extreme_age_coef_50_77_vs_19_32": np.nan,
            "extreme_age_pvalue_50_77_vs_19_32": np.nan,
            "model_r2": np.nan,
            "model_status": "not_run",
        }

        if SCIPY_AVAILABLE and n_low > 0 and n_high > 0:
            try:
                rec["mw_pvalue"] = float(
                    mannwhitneyu(
                        sub.loc[sub["age_extreme"].astype("string") == "19_32", value_col],
                        sub.loc[sub["age_extreme"].astype("string") == "50_77", value_col],
                        alternative="two-sided",
                    ).pvalue
                )
            except Exception:
                pass

        if STATSMODELS_AVAILABLE and n_low >= MIN_DONORS_PER_AGE_GROUP_FOR_MODEL and n_high >= MIN_DONORS_PER_AGE_GROUP_FOR_MODEL:
            covs = choose_covariates(sub, include_country=include_country)
            formula = f"{value_col} ~ C(age_extreme, Treatment(reference='19_32'))"
            if covs:
                formula += " + " + " + ".join(covs)
            rec["model_formula"] = formula
            try:
                fit = smf.ols(formula=formula, data=sub).fit()
                term = [x for x in fit.params.index if "age_extreme" in str(x) and "50_77" in str(x)]
                if term:
                    rec["extreme_age_coef_50_77_vs_19_32"] = float(fit.params[term[0]])
                    rec["extreme_age_pvalue_50_77_vs_19_32"] = float(fit.pvalues[term[0]])
                    rec["model_r2"] = float(fit.rsquared)
                    rec["model_status"] = "ok"
                else:
                    rec["model_status"] = "age_term_not_found"
            except Exception as e:
                rec["model_status"] = f"model_failed:{type(e).__name__}"
        else:
            rec["model_status"] = "insufficient_donors"
        rows.append(rec)

    out = pd.DataFrame(rows)
    out["mw_fdr_bh"] = bh_adjust(out["mw_pvalue"])
    out["model_extreme_age_fdr_bh"] = bh_adjust(out["extreme_age_pvalue_50_77_vs_19_32"])
    out["direction_extreme_age"] = out["extreme_age_coef_50_77_vs_19_32"].map(effect_direction_label)
    return out.sort_values("major_cell_type_refined").reset_index(drop=True)


def fit_age_sex_interaction_models(long_df: pd.DataFrame, value_col: str, analysis_label: str, include_country: bool) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for cell_type in MAJOR_CELL_ORDER:
        if analysis_label == "no_platelet" and cell_type == "Platelet":
            continue
        sub = long_df[long_df["major_cell_type_refined"] == cell_type].copy()
        sub = sub[sub[value_col].notna() & sub["age_years"].notna() & sub["sex"].notna()].copy()

        sexes = sorted(sub["sex"].astype("string").dropna().unique().tolist())
        rec: dict[str, Any] = {
            "major_cell_type_refined": cell_type,
            "analysis": analysis_label,
            "n_donors": int(sub["donor_id"].nunique()),
            "n_sexes": len(sexes),
            "sex_levels": " | ".join(sexes),
            "model_formula": pd.NA,
            "interaction_coef": np.nan,
            "interaction_pvalue": np.nan,
            "model_r2": np.nan,
            "model_status": "not_run",
        }

        if not (STATSMODELS_AVAILABLE and len(sexes) == 2 and sub["donor_id"].nunique() >= MIN_DONORS_FOR_CONTINUOUS_MODEL):
            rec["model_status"] = "insufficient_donors_or_nonbinary_sex_levels"
            rows.append(rec)
            continue

        covs = choose_covariates(sub, include_country=include_country, exclude={"sex"})
        ref_sex = sexes[0]
        formula = f"{value_col} ~ age_years * C(sex, Treatment(reference='{ref_sex}'))"
        if covs:
            formula += " + " + " + ".join(covs)
        rec["model_formula"] = formula

        try:
            fit = smf.ols(formula=formula, data=sub).fit()
            rec["model_r2"] = float(fit.rsquared)
            interaction_terms = [
                x for x in fit.params.index
                if "age_years" in str(x) and "C(sex" in str(x)
            ]
            if interaction_terms:
                term = interaction_terms[0]
                rec["interaction_coef"] = float(fit.params[term])
                rec["interaction_pvalue"] = float(fit.pvalues[term])
                rec["model_status"] = "ok"
            else:
                rec["model_status"] = "interaction_term_not_found"
        except Exception as e:
            rec["model_status"] = f"model_failed:{type(e).__name__}"
        rows.append(rec)

    out = pd.DataFrame(rows)
    out["interaction_fdr_bh"] = bh_adjust(out["interaction_pvalue"])
    out["interaction_direction"] = out["interaction_coef"].map(effect_direction_label)
    return out.sort_values("major_cell_type_refined").reset_index(drop=True)


def fit_stratified_slopes(
    long_df: pd.DataFrame,
    value_col: str,
    analysis_label: str,
    strata_col: str,
    include_country: bool,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for cell_type in MAJOR_CELL_ORDER:
        if analysis_label == "no_platelet" and cell_type == "Platelet":
            continue
        for strata_value, sub0 in long_df[long_df["major_cell_type_refined"] == cell_type].groupby(strata_col, observed=False):
            sub = sub0.copy()
            sub = sub[sub[value_col].notna() & sub["age_years"].notna()].copy()
            n_donors = int(sub["donor_id"].nunique())
            rec: dict[str, Any] = {
                "major_cell_type_refined": cell_type,
                "analysis": analysis_label,
                "strata_col": strata_col,
                "strata_value": strata_value,
                "n_donors": n_donors,
                "spearman_r": np.nan,
                "spearman_pvalue": np.nan,
                "model_formula": pd.NA,
                "age_years_coef": np.nan,
                "age_years_pvalue": np.nan,
                "model_r2": np.nan,
                "model_status": "not_run",
            }

            if SCIPY_AVAILABLE and len(sub) >= 3:
                try:
                    spr = spearmanr(sub["age_years"], sub[value_col], nan_policy="omit")
                    rec["spearman_r"] = float(spr.statistic)
                    rec["spearman_pvalue"] = float(spr.pvalue)
                except Exception:
                    pass

            if STATSMODELS_AVAILABLE and n_donors >= MIN_DONORS_PER_STRATUM_FOR_SLOPE:
                covs = choose_covariates(sub, include_country=include_country, exclude={strata_col})
                formula = f"{value_col} ~ age_years"
                if covs:
                    formula += " + " + " + ".join(covs)
                rec["model_formula"] = formula
                try:
                    fit = smf.ols(formula=formula, data=sub).fit()
                    if "age_years" in fit.params.index:
                        rec["age_years_coef"] = float(fit.params["age_years"])
                        rec["age_years_pvalue"] = float(fit.pvalues["age_years"])
                        rec["model_r2"] = float(fit.rsquared)
                        rec["model_status"] = "ok"
                    else:
                        rec["model_status"] = "age_term_not_found"
                except Exception as e:
                    rec["model_status"] = f"model_failed:{type(e).__name__}"
            else:
                rec["model_status"] = "insufficient_donors"
            rows.append(rec)

    out = pd.DataFrame(rows)
    out["spearman_fdr_bh"] = bh_adjust(out["spearman_pvalue"])
    out["model_age_years_fdr_bh"] = bh_adjust(out["age_years_pvalue"])
    out["direction_continuous_age"] = out["age_years_coef"].map(effect_direction_label)
    return out.sort_values(["strata_col", "strata_value", "major_cell_type_refined"]).reset_index(drop=True)


# -------------------- SYNTHESIS --------------------
def build_evidence_summary(
    age2_df: pd.DataFrame,
    cont_df: pd.DataFrame,
    age4_df: pd.DataFrame,
    extreme_df: pd.DataFrame,
    interaction_df: pd.DataFrame,
) -> pd.DataFrame:
    out = pd.DataFrame({"major_cell_type_refined": MAJOR_CELL_ORDER})
    out = out.merge(
        age2_df[["major_cell_type_refined", "age_coef_old_vs_young", "model_age_fdr_bh", "direction_old_vs_young"]],
        on="major_cell_type_refined",
        how="left",
    )
    out = out.merge(
        cont_df[["major_cell_type_refined", "age_years_coef", "model_age_years_fdr_bh", "direction_continuous_age"]],
        on="major_cell_type_refined",
        how="left",
        suffixes=("_age2", "_continuous"),
    )
    out = out.merge(
        age4_df[["major_cell_type_refined", "oldest_vs_youngest_coef", "oldest_vs_youngest_fdr_bh", "overall_agegroup4_fdr_bh"]],
        on="major_cell_type_refined",
        how="left",
    )
    out = out.merge(
        extreme_df[["major_cell_type_refined", "extreme_age_coef_50_77_vs_19_32", "model_extreme_age_fdr_bh"]],
        on="major_cell_type_refined",
        how="left",
    )
    out = out.merge(
        interaction_df[["major_cell_type_refined", "interaction_coef", "interaction_fdr_bh"]],
        on="major_cell_type_refined",
        how="left",
    )

    out["signed_score_age2"] = [signed_neglog10(f, e) for f, e in zip(out["model_age_fdr_bh"], out["age_coef_old_vs_young"])]
    out["signed_score_continuous"] = [signed_neglog10(f, e) for f, e in zip(out["model_age_years_fdr_bh"], out["age_years_coef"])]
    out["signed_score_age4_oldest_vs_youngest"] = [signed_neglog10(f, e) for f, e in zip(out["oldest_vs_youngest_fdr_bh"], out["oldest_vs_youngest_coef"])]
    out["signed_score_extreme"] = [signed_neglog10(f, e) for f, e in zip(out["model_extreme_age_fdr_bh"], out["extreme_age_coef_50_77_vs_19_32"])]
    out["signed_score_age_sex_interaction"] = [signed_neglog10(f, e) for f, e in zip(out["interaction_fdr_bh"], out["interaction_coef"])]

    # A simple concordance flag.
    def _concordance(row: pd.Series) -> str:
        dirs = []
        for col in ["age_coef_old_vs_young", "age_years_coef", "oldest_vs_youngest_coef", "extreme_age_coef_50_77_vs_19_32"]:
            val = row.get(col)
            if pd.notna(val) and val != 0:
                dirs.append(np.sign(val))
        if len(dirs) < 2:
            return "insufficient"
        return "concordant" if len(set(dirs)) == 1 else "mixed"

    out["direction_concordance_across_age_lenses"] = out.apply(_concordance, axis=1)
    return out


# -------------------- PLOTTING --------------------
def plot_donor_counts_by_age(cohort: pd.DataFrame, out_png: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    age2_counts = cohort["age_group2"].value_counts().reindex(AGE2_ORDER).fillna(0)
    age4_counts = cohort["age_group4"].value_counts().reindex(AGE4_ORDER).fillna(0)
    sex_counts = cohort["sex"].value_counts(dropna=False)

    x2 = np.arange(len(AGE2_ORDER))
    axes[0].bar(x2, age2_counts.values)
    axes[0].set_xticks(x2)
    axes[0].set_xticklabels(AGE2_ORDER, rotation=20)
    axes[0].set_title("Donors by age_group2")
    axes[0].set_ylabel("Number of donors")

    x4 = np.arange(len(AGE4_ORDER))
    axes[1].bar(x4, age4_counts.values)
    axes[1].set_xticks(x4)
    axes[1].set_xticklabels(AGE4_ORDER, rotation=20)
    axes[1].set_title("Donors by age_group4")
    axes[1].set_ylabel("Number of donors")

    xs = np.arange(len(sex_counts))
    axes[2].bar(xs, sex_counts.values)
    axes[2].set_xticks(xs)
    axes[2].set_xticklabels(sex_counts.index.astype(str), rotation=20)
    axes[2].set_title("Donors by sex")
    axes[2].set_ylabel("Number of donors")

    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_mean_composition_by_age(long_df: pd.DataFrame, age_col: str, ordered_levels: list[str], title: str, out_png: Path) -> None:
    plot_df = (
        long_df.groupby([age_col, "major_cell_type_refined"], observed=False)["prop_primary_all_cells"]
        .mean()
        .reset_index()
    )
    pivot = (
        plot_df.pivot(index=age_col, columns="major_cell_type_refined", values="prop_primary_all_cells")
        .reindex(index=ordered_levels, columns=MAJOR_CELL_ORDER)
        .fillna(0)
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    bottom = np.zeros(len(pivot.index))
    x = np.arange(len(pivot.index))
    for cell_type in MAJOR_CELL_ORDER:
        vals = pivot[cell_type].to_numpy()
        ax.bar(x, vals, bottom=bottom, label=cell_type)
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index.astype(str), rotation=20)
    ax.set_ylabel("Mean donor-level proportion")
    ax.set_title(title)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_boxplots(long_df: pd.DataFrame, age_col: str, ordered_levels: list[str], title: str, out_png: Path) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(14, 11), sharey=False)
    axes = axes.flatten()

    for i, cell_type in enumerate(MAJOR_CELL_ORDER):
        ax = axes[i]
        sub = long_df[long_df["major_cell_type_refined"] == cell_type].copy()
        data = [
            sub.loc[sub[age_col].astype("string") == grp, "prop_primary_all_cells"].dropna().to_numpy()
            for grp in ordered_levels
        ]
        ax.boxplot(data, tick_labels=ordered_levels)
        ax.set_title(cell_type)
        ax.tick_params(axis="x", rotation=20)
        ax.set_ylabel("Proportion")

    for j in range(len(MAJOR_CELL_ORDER), len(axes)):
        axes[j].axis("off")

    fig.suptitle(title, y=1.02)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_scatter_ageyears(long_df: pd.DataFrame, out_png: Path) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(14, 11), sharex=False, sharey=False)
    axes = axes.flatten()

    for i, cell_type in enumerate(MAJOR_CELL_ORDER):
        ax = axes[i]
        sub = long_df[long_df["major_cell_type_refined"] == cell_type].copy()
        ax.scatter(sub["age_years"], sub["prop_primary_all_cells"], s=12, alpha=0.6)
        x = pd.to_numeric(sub["age_years"], errors="coerce")
        y = pd.to_numeric(sub["prop_primary_all_cells"], errors="coerce")
        good = x.notna() & y.notna()
        if good.sum() >= 2:
            coeffs = np.polyfit(x[good], y[good], deg=1)
            xs = np.linspace(x[good].min(), x[good].max(), 100)
            ys = coeffs[0] * xs + coeffs[1]
            ax.plot(xs, ys)
        ax.set_title(cell_type)
        ax.set_xlabel("Age (years)")
        ax.set_ylabel("Proportion")

    for j in range(len(MAJOR_CELL_ORDER), len(axes)):
        axes[j].axis("off")

    fig.suptitle("Continuous-age donor-level major cell-type proportions\n(primary denominator = all cells)", y=1.02)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_evidence_heatmap(evidence_df: pd.DataFrame, out_png: Path) -> None:
    cols = [
        "signed_score_age2",
        "signed_score_continuous",
        "signed_score_age4_oldest_vs_youngest",
        "signed_score_extreme",
        "signed_score_age_sex_interaction",
    ]
    labels = [
        "age2 old-vs-young",
        "continuous age",
        "age4 oldest-vs-youngest",
        "extreme 50_77-vs-19_32",
        "age x sex interaction",
    ]
    mat = evidence_df.set_index("major_cell_type_refined").reindex(MAJOR_CELL_ORDER)[cols].to_numpy(dtype=float)
    mat = np.nan_to_num(mat, nan=0.0)

    vmax = max(1.0, float(np.nanmax(np.abs(mat))))
    fig, ax = plt.subplots(figsize=(8, 5.5))
    im = ax.imshow(mat, aspect="auto", vmin=-vmax, vmax=vmax)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_yticks(np.arange(len(MAJOR_CELL_ORDER)))
    ax.set_yticklabels(MAJOR_CELL_ORDER)
    ax.set_title("Age evidence heatmap\nSigned -log10(FDR), positive = higher with older age")

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Signed -log10(FDR)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_top_hits_by_sex(long_df: pd.DataFrame, continuous_df: pd.DataFrame, out_png: Path, top_n: int = TOP_N_CELLTYPES_FOR_STRATIFIED_FIG) -> None:
    ranked = continuous_df.sort_values("model_age_years_fdr_bh", na_position="last")
    celltypes = ranked["major_cell_type_refined"].dropna().astype(str).tolist()[:top_n]
    celltypes = [ct for ct in celltypes if ct in MAJOR_CELL_ORDER]
    if not celltypes:
        return

    nrows = 2
    ncols = 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(11, 8), sharex=False, sharey=False)
    axes = axes.flatten()

    sex_levels = sorted(long_df["sex"].astype("string").dropna().unique().tolist())
    markers = ["o", "s", "^", "D", "v", "P"]

    for i, ct in enumerate(celltypes):
        ax = axes[i]
        sub = long_df[long_df["major_cell_type_refined"] == ct].copy()
        for j, sex in enumerate(sex_levels):
            ssub = sub[sub["sex"].astype("string") == sex].copy()
            ax.scatter(ssub["age_years"], ssub["prop_primary_all_cells"], s=15, alpha=0.7, marker=markers[j % len(markers)], label=sex)
            x = pd.to_numeric(ssub["age_years"], errors="coerce")
            y = pd.to_numeric(ssub["prop_primary_all_cells"], errors="coerce")
            good = x.notna() & y.notna()
            if good.sum() >= 2:
                coeffs = np.polyfit(x[good], y[good], deg=1)
                xs = np.linspace(x[good].min(), x[good].max(), 100)
                ys = coeffs[0] * xs + coeffs[1]
                ax.plot(xs, ys)
        ax.set_title(ct)
        ax.set_xlabel("Age (years)")
        ax.set_ylabel("Proportion")
        ax.legend(frameon=False)

    for j in range(len(celltypes), len(axes)):
        axes[j].axis("off")

    fig.suptitle("Top continuous-age signals, stratified by sex\n(primary denominator = all cells)", y=1.02)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


# -------------------- MAIN --------------------
def main() -> None:
    setup_logging()
    args = parse_args()

    phase0_5_dir = args.phase0_5_dir
    out_dir = args.out_dir
    include_country = args.include_country_in_model or INCLUDE_COUNTRY_IN_MODEL
    use_phase1_default = not args.no_phase1_default_filter and USE_PHASE1_INCLUDE_DEFAULT
    exclude_controls = not args.keep_likely_controls and EXCLUDE_LIKELY_CONTROLS

    out_dir.mkdir(parents=True, exist_ok=True)

    logging.info("Loading refined donor tables from %s", phase0_5_dir)
    donor_all, cohort = build_cohort_tables(
        phase0_5_dir=phase0_5_dir,
        use_phase1_include_default=use_phase1_default,
        exclude_likely_controls=exclude_controls,
    )
    logging.info("Total donors in refined donor table: %d", donor_all["donor_id"].nunique())
    logging.info("Included deep-age Phase 1 donors: %d", cohort["donor_id"].nunique())

    if cohort.empty:
        raise RuntimeError("Cohort is empty after filtering. Check Phase 0.5 outputs and thresholds.")

    long_df = build_long_proportion_table(cohort)
    cohort_summary = summarize_cohort(cohort)
    balance_tables = build_balance_tables(cohort)

    logging.info("Fitting age_group2 models")
    age2_primary = fit_agegroup2_models(long_df, "log10_prop_primary_all_cells", "primary_all_cells", include_country)
    age2_sens = fit_agegroup2_models(long_df, "log10_prop_sensitivity_no_platelet", "no_platelet", include_country)

    logging.info("Fitting continuous age models")
    cont_primary = fit_continuous_age_models(long_df, "log10_prop_primary_all_cells", "primary_all_cells", include_country)
    cont_sens = fit_continuous_age_models(long_df, "log10_prop_sensitivity_no_platelet", "no_platelet", include_country)

    logging.info("Fitting age_group4 models")
    age4_primary = fit_agegroup4_models(long_df, "log10_prop_primary_all_cells", "primary_all_cells", include_country)
    age4_sens = fit_agegroup4_models(long_df, "log10_prop_sensitivity_no_platelet", "no_platelet", include_country)

    logging.info("Fitting extreme-bin models: 19_32 vs 50_77")
    extreme_primary = fit_extreme_age_models(long_df, "log10_prop_primary_all_cells", "primary_all_cells", include_country)
    extreme_sens = fit_extreme_age_models(long_df, "log10_prop_sensitivity_no_platelet", "no_platelet", include_country)

    logging.info("Fitting age-by-sex interaction models")
    interaction_primary = fit_age_sex_interaction_models(long_df, "log10_prop_primary_all_cells", "primary_all_cells", include_country)
    interaction_sens = fit_age_sex_interaction_models(long_df, "log10_prop_sensitivity_no_platelet", "no_platelet", include_country)

    logging.info("Fitting sex-stratified slopes")
    strat_sex_primary = fit_stratified_slopes(long_df, "log10_prop_primary_all_cells", "primary_all_cells", "sex", include_country)
    strat_sex_sens = fit_stratified_slopes(long_df, "log10_prop_sensitivity_no_platelet", "no_platelet", "sex", include_country)

    logging.info("Fitting ethnicity-stratified slopes")
    strat_eth_primary = fit_stratified_slopes(long_df, "log10_prop_primary_all_cells", "primary_all_cells", "self_reported_ethnicity", include_country)
    strat_eth_sens = fit_stratified_slopes(long_df, "log10_prop_sensitivity_no_platelet", "no_platelet", "self_reported_ethnicity", include_country)

    evidence_primary = build_evidence_summary(age2_primary, cont_primary, age4_primary, extreme_primary, interaction_primary)
    evidence_sens = build_evidence_summary(age2_sens, cont_sens, age4_sens, extreme_sens, interaction_sens)

    # Save tables.
    saved_paths: dict[str, str] = {}
    saved_paths["cohort_used"] = str(save_table(cohort, out_dir / "age_deep_cohort_used"))
    saved_paths["donor_major_proportions_long"] = str(save_table(long_df, out_dir / "age_deep_donor_major_proportions_long"))
    saved_paths["age2_primary"] = str(save_table(age2_primary, out_dir / "age_deep_stats_agegroup2_primary_all_cells"))
    saved_paths["age2_no_platelet"] = str(save_table(age2_sens, out_dir / "age_deep_stats_agegroup2_no_platelet"))
    saved_paths["continuous_primary"] = str(save_table(cont_primary, out_dir / "age_deep_stats_continuous_primary_all_cells"))
    saved_paths["continuous_no_platelet"] = str(save_table(cont_sens, out_dir / "age_deep_stats_continuous_no_platelet"))
    saved_paths["age4_primary"] = str(save_table(age4_primary, out_dir / "age_deep_stats_agegroup4_primary_all_cells"))
    saved_paths["age4_no_platelet"] = str(save_table(age4_sens, out_dir / "age_deep_stats_agegroup4_no_platelet"))
    saved_paths["extreme_primary"] = str(save_table(extreme_primary, out_dir / "age_deep_stats_extreme_19_32_vs_50_77_primary_all_cells"))
    saved_paths["extreme_no_platelet"] = str(save_table(extreme_sens, out_dir / "age_deep_stats_extreme_19_32_vs_50_77_no_platelet"))
    saved_paths["interaction_primary"] = str(save_table(interaction_primary, out_dir / "age_deep_stats_age_sex_interaction_primary_all_cells"))
    saved_paths["interaction_no_platelet"] = str(save_table(interaction_sens, out_dir / "age_deep_stats_age_sex_interaction_no_platelet"))
    saved_paths["stratified_sex_primary"] = str(save_table(strat_sex_primary, out_dir / "age_deep_stats_stratified_by_sex_primary_all_cells"))
    saved_paths["stratified_sex_no_platelet"] = str(save_table(strat_sex_sens, out_dir / "age_deep_stats_stratified_by_sex_no_platelet"))
    saved_paths["stratified_ethnicity_primary"] = str(save_table(strat_eth_primary, out_dir / "age_deep_stats_stratified_by_ethnicity_primary_all_cells"))
    saved_paths["stratified_ethnicity_no_platelet"] = str(save_table(strat_eth_sens, out_dir / "age_deep_stats_stratified_by_ethnicity_no_platelet"))
    saved_paths["evidence_primary"] = str(save_table(evidence_primary, out_dir / "age_deep_evidence_summary_primary_all_cells"))
    saved_paths["evidence_no_platelet"] = str(save_table(evidence_sens, out_dir / "age_deep_evidence_summary_no_platelet"))

    for name, df in balance_tables.items():
        saved_paths[f"balance_{name}"] = str(save_table(df, out_dir / f"age_deep_balance_{name}"))

    # Figures.
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_donor_counts_by_age(cohort, fig_dir / "age_deep_donor_counts.png")
    plot_mean_composition_by_age(long_df, "age_group2", AGE2_ORDER, "Mean major-cell composition by age_group2\n(primary denominator = all cells)", fig_dir / "age_deep_mean_composition_age2.png")
    plot_mean_composition_by_age(long_df, "age_group4", AGE4_ORDER, "Mean major-cell composition by age_group4\n(primary denominator = all cells)", fig_dir / "age_deep_mean_composition_age4.png")
    plot_boxplots(long_df, "age_group2", AGE2_ORDER, "Donor-level major cell-type proportions by age_group2\n(primary denominator = all cells)", fig_dir / "age_deep_boxplots_age2.png")
    plot_boxplots(long_df, "age_group4", AGE4_ORDER, "Donor-level major cell-type proportions by age_group4\n(primary denominator = all cells)", fig_dir / "age_deep_boxplots_age4.png")
    plot_scatter_ageyears(long_df, fig_dir / "age_deep_scatter_ageyears.png")
    plot_evidence_heatmap(evidence_primary, fig_dir / "age_deep_evidence_heatmap_primary.png")
    plot_top_hits_by_sex(long_df, cont_primary, fig_dir / "age_deep_top_continuous_hits_by_sex.png")
    saved_paths["figures_dir"] = str(fig_dir)

    # Compact JSON summary.
    top_hits = evidence_primary.sort_values(
        ["model_age_years_fdr_bh", "model_age_fdr_bh", "oldest_vs_youngest_fdr_bh"],
        na_position="last",
    ).head(10)

    summary = {
        "input_phase0_5_dir": str(phase0_5_dir),
        "output_dir": str(out_dir),
        "analysis_focus": "age",
        "analysis_layers": [
            "binary age_group2",
            "four-bin age_group4",
            "continuous age_years",
            "extreme-bin 19_32 vs 50_77",
            "age-by-sex interaction",
            "sex-stratified slopes",
            "ethnicity-stratified slopes",
            "no-platelet sensitivity",
        ],
        "analysis_lock": {
            "use_phase1_include_default": use_phase1_default,
            "exclude_likely_controls": exclude_controls,
            "primary_denominator": "total_cells_all",
            "sensitivity_denominator": "total_cells_no_platelet",
            "major_cell_type_column": "major_cell_type_refined",
            "keep_unresolved_as_other_or_review": True,
            "include_country_in_model": include_country,
        },
        "software": {
            "scipy_available": SCIPY_AVAILABLE,
            "statsmodels_available": STATSMODELS_AVAILABLE,
        },
        "cohort_summary": cohort_summary,
        "top_primary_hits": top_hits[[
            "major_cell_type_refined",
            "age_coef_old_vs_young",
            "model_age_fdr_bh",
            "age_years_coef",
            "model_age_years_fdr_bh",
            "oldest_vs_youngest_coef",
            "oldest_vs_youngest_fdr_bh",
            "direction_concordance_across_age_lenses",
        ]].to_dict(orient="records"),
        "saved_paths": saved_paths,
    }
    summary_path = out_dir / "age_deep_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str))
    saved_paths["summary_json"] = str(summary_path)

    logging.info("Deep age analysis complete.")
    logging.info("Included donors: %d", cohort["donor_id"].nunique())
    logging.info("Age-group2 counts: %s", cohort_summary["age_group2_counts"])
    logging.info("Age-group4 counts: %s", cohort_summary["age_group4_counts"])
    logging.info("Summary JSON: %s", summary_path)


if __name__ == "__main__":
    main()