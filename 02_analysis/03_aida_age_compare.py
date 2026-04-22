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

PHASE0_5_DIR = Path("/mnt/18T/chibao/atlas/data/00_phase0_5")
OUT_DIR = Path("/mnt/18T/chibao/atlas/data/01_phase1")
USE_PHASE1_INCLUDE_DEFAULT = True
EXCLUDE_LIKELY_CONTROLS = True
INCLUDE_COUNTRY_IN_PRIMARY_MODEL = False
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

SMOOTHING_COUNT = 0.5
MIN_DONORS_PER_AGE_GROUP_FOR_MODEL = 8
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

    # Fallback rules for unexpected labels.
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
        # Standard direct mappings.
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

        # Robust fallback: extract the first two integer runs and join with underscore.
        nums = re.findall(r"\d+", text)
        if len(nums) >= 2:
            pair = f"{int(nums[0])}_{int(nums[1])}"
            if pair in AGE4_ORDER:
                return pair

        return pd.NA

    return raw.map(_canon_one).astype("string")


def ensure_columns(df: pd.DataFrame, cols: list[str], fill_value: int = 0) -> pd.DataFrame:
    for col in cols:
        if col not in df.columns:
            df[col] = fill_value
    return df


def benjamini_hochberg(pvals: pd.Series) -> pd.Series:
    p = pd.to_numeric(pvals, errors="coerce")
    if STATSMODELS_AVAILABLE:
        mask = p.notna()
        out = pd.Series(np.nan, index=p.index, dtype=float)
        if mask.any():
            out.loc[mask] = multipletests(p.loc[mask], method="fdr_bh")[1]
        return out

    # Fallback implementation.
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
    df = df.copy()
    if "age_group2" in df.columns:
        df["age_group2"] = pd.Categorical(df["age_group2"], categories=AGE2_ORDER, ordered=True)
    if "age_group4" in df.columns:
        df["age_group4"] = pd.Categorical(df["age_group4"], categories=AGE4_ORDER, ordered=True)
    return df


def choose_covariates(df: pd.DataFrame) -> list[str]:
    covs: list[str] = []
    for col in ["sex", "self_reported_ethnicity"]:
        if col in df.columns and df[col].notna().sum() > 0 and df[col].astype("string").nunique(dropna=True) > 1:
            covs.append(f"C({col})")
    if INCLUDE_COUNTRY_IN_PRIMARY_MODEL and "Country" in df.columns:
        nunique = df["Country"].astype("string").nunique(dropna=True)
        if nunique > 1:
            covs.append("C(Country)")
    return covs


def find_old_vs_young_term(params_index: pd.Index) -> str | None:
    candidates = [
        x for x in params_index
        if "age_group2" in str(x) and ("old_50plus" in str(x) or "T.old_50plus" in str(x))
    ]
    return candidates[0] if candidates else None


def build_cohort_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    donor_master = load_table(PHASE0_5_DIR / "phase0_5_donor_master_refined")
    donor_major = load_table(PHASE0_5_DIR / "phase0_5_donor_major_cell_counts_refined")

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

    if USE_PHASE1_INCLUDE_DEFAULT and "phase1_include_default" in donor_df.columns:
        cohort = donor_df[donor_df["phase1_include_default"].fillna(False)].copy()
    else:
        cohort = donor_df.copy()

    if EXCLUDE_LIKELY_CONTROLS and "likely_control" in cohort.columns:
        cohort = cohort[~cohort["likely_control"].fillna(False)].copy()

    # Safety guard to keep only donors with the paper-like Phase 1 flag when available.
    if "paper_like_step1_ready_no_platelet" in cohort.columns:
        cohort = cohort[cohort["paper_like_step1_ready_no_platelet"].fillna(False)].copy()

    cohort = set_categorical_orders(cohort)

    # Count consistency check.
    count_sum = cohort[MAJOR_CELL_ORDER].sum(axis=1)
    cohort["sum_major_counts"] = count_sum
    cohort["count_sum_matches_total_cells_all"] = count_sum.eq(cohort["total_cells_all"])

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
    long_df = set_categorical_orders(long_df)
    return long_df


def build_wide_proportion_table(cohort: pd.DataFrame, denom_col: str, prefix: str, exclude_platelet_from_prop: bool = False) -> pd.DataFrame:
    meta_cols = [
        "donor_id", "age_years", "age_group2", "age_group4", "sex", "self_reported_ethnicity", "Country",
        "total_cells_all", "total_cells_no_platelet"
    ]
    for extra in ["age_group2_original", "age_group4_original"]:
        if extra in cohort.columns:
            meta_cols.append(extra)
    out = cohort[meta_cols].copy()
    denom = pd.to_numeric(cohort[denom_col], errors="coerce")
    for cell_type in MAJOR_CELL_ORDER:
        if exclude_platelet_from_prop and cell_type == "Platelet":
            out[f"{prefix}_{cell_type}"] = np.nan
        else:
            out[f"{prefix}_{cell_type}"] = pd.to_numeric(cohort[cell_type], errors="coerce") / denom
    return out


def summarize_cohort(cohort: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {
        "n_donors": int(cohort["donor_id"].nunique()),
        "age_group2_counts": cohort["age_group2"].value_counts(dropna=False).to_dict() if "age_group2" in cohort.columns else {},
        "age_group4_counts": cohort["age_group4"].value_counts(dropna=False).to_dict() if "age_group4" in cohort.columns else {},
        "sex_counts": cohort["sex"].value_counts(dropna=False).to_dict() if "sex" in cohort.columns else {},
        "ethnicity_counts": cohort["self_reported_ethnicity"].value_counts(dropna=False).to_dict() if "self_reported_ethnicity" in cohort.columns else {},
        "country_counts": cohort["Country"].value_counts(dropna=False).to_dict() if "Country" in cohort.columns else {},
        "median_total_cells_all": float(pd.to_numeric(cohort["total_cells_all"], errors="coerce").median()),
        "median_total_cells_no_platelet": float(pd.to_numeric(cohort["total_cells_no_platelet"], errors="coerce").median()),
        "major_cell_totals_included_cohort": {ct: int(pd.to_numeric(cohort[ct], errors="coerce").sum()) for ct in MAJOR_CELL_ORDER},
        "count_sum_matches_total_cells_all_all_donors": bool(cohort["count_sum_matches_total_cells_all"].all()),
        "n_missing_age_group2_after_canonicalization": int(cohort["age_group2"].isna().sum()) if "age_group2" in cohort.columns else 0,
        "n_missing_age_group4_after_canonicalization": int(cohort["age_group4"].isna().sum()) if "age_group4" in cohort.columns else 0,
    }
    return out


def cohort_summary_tables(cohort: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    by_age2 = (
        cohort.groupby("age_group2", observed=False)
        .agg(
            n_donors=("donor_id", "nunique"),
            median_age_years=("age_years", "median"),
            median_total_cells_all=("total_cells_all", "median"),
            median_total_cells_no_platelet=("total_cells_no_platelet", "median"),
        )
        .reset_index()
    )
    by_age4 = (
        cohort.groupby("age_group4", observed=False)
        .agg(
            n_donors=("donor_id", "nunique"),
            median_age_years=("age_years", "median"),
            median_total_cells_all=("total_cells_all", "median"),
            median_total_cells_no_platelet=("total_cells_no_platelet", "median"),
        )
        .reset_index()
    )
    donor_demo_cols = [
        "donor_id", "age_years", "age_group2", "age_group4", "sex", "self_reported_ethnicity", "Country",
        "total_cells_all", "total_cells_no_platelet"
    ]
    for extra in ["age_group2_original", "age_group4_original"]:
        if extra in cohort.columns:
            donor_demo_cols.insert(1, extra)
    donor_demo = cohort[donor_demo_cols].copy().sort_values(["age_group2", "age_years", "donor_id"])
    return by_age2, by_age4, donor_demo


def fit_agegroup2_models(long_df: pd.DataFrame, value_col: str, sensitivity_label: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for cell_type in MAJOR_CELL_ORDER:
        if sensitivity_label == "no_platelet" and cell_type == "Platelet":
            continue
        sub = long_df[long_df["major_cell_type_refined"] == cell_type].copy()
        sub = sub[sub[value_col].notna()].copy()
        sub = set_categorical_orders(sub)

        n_donors = int(sub["donor_id"].nunique())
        med_young = sub.loc[sub["age_group2"].astype("string") == "young_under50", value_col].median()
        med_old = sub.loc[sub["age_group2"].astype("string") == "old_50plus", value_col].median()
        n_young = int(sub.loc[sub["age_group2"].astype("string") == "young_under50", "donor_id"].nunique())
        n_old = int(sub.loc[sub["age_group2"].astype("string") == "old_50plus", "donor_id"].nunique())

        record: dict[str, Any] = {
            "major_cell_type_refined": cell_type,
            "analysis": sensitivity_label,
            "n_donors": n_donors,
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
                u = mannwhitneyu(
                    sub.loc[sub["age_group2"].astype("string") == "young_under50", value_col],
                    sub.loc[sub["age_group2"].astype("string") == "old_50plus", value_col],
                    alternative="two-sided",
                )
                record["mw_pvalue"] = float(u.pvalue)
            except Exception:
                pass

        can_model = (
            STATSMODELS_AVAILABLE
            and n_young >= MIN_DONORS_PER_AGE_GROUP_FOR_MODEL
            and n_old >= MIN_DONORS_PER_AGE_GROUP_FOR_MODEL
        )
        if can_model:
            covs = choose_covariates(sub)
            formula = f"{value_col} ~ C(age_group2, Treatment(reference='young_under50'))"
            if covs:
                formula += " + " + " + ".join(covs)
            record["model_formula"] = formula
            try:
                fit = smf.ols(formula=formula, data=sub).fit()
                term = find_old_vs_young_term(fit.params.index)
                if term is not None:
                    record["age_coef_old_vs_young"] = float(fit.params[term])
                    record["age_pvalue_old_vs_young"] = float(fit.pvalues[term])
                    record["model_r2"] = float(fit.rsquared)
                    record["model_status"] = "ok"
                else:
                    record["model_status"] = "age_term_not_found"
            except Exception as e:
                record["model_status"] = f"model_failed: {type(e).__name__}"
        else:
            record["model_status"] = "insufficient_donors_or_missing_statsmodels"

        rows.append(record)

    out = pd.DataFrame(rows)
    out["mw_fdr_bh"] = benjamini_hochberg(out["mw_pvalue"])
    out["model_age_fdr_bh"] = benjamini_hochberg(out["age_pvalue_old_vs_young"])
    return out.sort_values("major_cell_type_refined").reset_index(drop=True)


def fit_age_continuous_models(long_df: pd.DataFrame, value_col: str, sensitivity_label: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for cell_type in MAJOR_CELL_ORDER:
        if sensitivity_label == "no_platelet" and cell_type == "Platelet":
            continue
        sub = long_df[long_df["major_cell_type_refined"] == cell_type].copy()
        sub = sub[sub[value_col].notna() & sub["age_years"].notna()].copy()
        sub = set_categorical_orders(sub)

        record: dict[str, Any] = {
            "major_cell_type_refined": cell_type,
            "analysis": sensitivity_label,
            "n_donors": int(sub["donor_id"].nunique()),
            "spearman_r": np.nan,
            "spearman_pvalue": np.nan,
            "kruskal_agegroup4_pvalue": np.nan,
            "model_formula": pd.NA,
            "age_years_coef": np.nan,
            "age_years_pvalue": np.nan,
            "model_r2": np.nan,
            "model_status": "not_run",
            "n_nonmissing_agegroup4": int(sub["age_group4"].notna().sum()) if "age_group4" in sub.columns else 0,
        }

        if SCIPY_AVAILABLE and len(sub) >= 3:
            try:
                spr = spearmanr(sub["age_years"], sub[value_col], nan_policy="omit")
                record["spearman_r"] = float(spr.statistic)
                record["spearman_pvalue"] = float(spr.pvalue)
            except Exception:
                pass

            groups = [
                g[value_col].dropna().to_numpy()
                for _, g in sub.groupby("age_group4", observed=False)
                if len(g[value_col].dropna()) > 0
            ]
            if len(groups) >= 2:
                try:
                    kw = kruskal(*groups)
                    record["kruskal_agegroup4_pvalue"] = float(kw.pvalue)
                except Exception:
                    pass

        can_model = STATSMODELS_AVAILABLE and sub["age_years"].notna().sum() >= 20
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
                    record["age_years_pvalue"] = float(fit.pvalues["age_years"])
                    record["model_r2"] = float(fit.rsquared)
                    record["model_status"] = "ok"
                else:
                    record["model_status"] = "age_term_not_found"
            except Exception as e:
                record["model_status"] = f"model_failed: {type(e).__name__}"
        else:
            record["model_status"] = "insufficient_donors_or_missing_statsmodels"
        rows.append(record)

    out = pd.DataFrame(rows)
    out["spearman_fdr_bh"] = benjamini_hochberg(out["spearman_pvalue"])
    out["kruskal_agegroup4_fdr_bh"] = benjamini_hochberg(out["kruskal_agegroup4_pvalue"])
    out["model_age_years_fdr_bh"] = benjamini_hochberg(out["age_years_pvalue"])
    return out.sort_values("major_cell_type_refined").reset_index(drop=True)


def effect_direction_label(x: float | None) -> str:
    if x is None or pd.isna(x):
        return "NA"
    if x > 0:
        return "higher_in_old"
    if x < 0:
        return "lower_in_old"
    return "no_change"


def plot_donor_counts_by_age(cohort: pd.DataFrame, out_png: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    age2_counts = cohort["age_group2"].value_counts().reindex(AGE2_ORDER).fillna(0)
    age4_counts = cohort["age_group4"].value_counts().reindex(AGE4_ORDER).fillna(0)

    x2 = np.arange(len(AGE2_ORDER))
    axes[0].bar(x2, age2_counts.values)
    axes[0].set_xticks(x2)
    axes[0].set_xticklabels(AGE2_ORDER, rotation=20)
    axes[0].set_title("Included donors by age_group2")
    axes[0].set_ylabel("Number of donors")

    x4 = np.arange(len(AGE4_ORDER))
    axes[1].bar(x4, age4_counts.values)
    axes[1].set_xticks(x4)
    axes[1].set_xticklabels(AGE4_ORDER, rotation=20)
    axes[1].set_title("Included donors by age_group4")
    axes[1].set_ylabel("Number of donors")

    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_mean_composition_agegroup2(long_df: pd.DataFrame, out_png: Path) -> None:
    plot_df = (
        long_df.groupby(["age_group2", "major_cell_type_refined"], observed=False)["prop_primary_all_cells"]
        .mean()
        .reset_index()
    )
    pivot = (
        plot_df.pivot(index="age_group2", columns="major_cell_type_refined", values="prop_primary_all_cells")
        .reindex(index=AGE2_ORDER, columns=MAJOR_CELL_ORDER)
        .fillna(0)
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    bottom = np.zeros(len(pivot))
    x = np.arange(len(pivot.index))
    for cell_type in MAJOR_CELL_ORDER:
        vals = pivot[cell_type].to_numpy()
        ax.bar(x, vals, bottom=bottom, label=cell_type)
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index.astype(str), rotation=20)
    ax.set_ylabel("Mean donor-level proportion")
    ax.set_title("Mean major-cell composition by age_group2\n(primary denominator = all cells)")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_boxplots_by_agegroup2(long_df: pd.DataFrame, out_png: Path) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(14, 11), sharey=False)
    axes = axes.flatten()

    for i, cell_type in enumerate(MAJOR_CELL_ORDER):
        ax = axes[i]
        sub = long_df[long_df["major_cell_type_refined"] == cell_type].copy()
        y = [
            sub.loc[sub["age_group2"].astype("string") == grp, "prop_primary_all_cells"].dropna().to_numpy()
            for grp in AGE2_ORDER
        ]
        ax.boxplot(y, tick_labels=AGE2_ORDER)
        # Add donor-level jittered points.
        for j, grp in enumerate(AGE2_ORDER, start=1):
            vals = sub.loc[sub["age_group2"].astype("string") == grp, "prop_primary_all_cells"].dropna().to_numpy()
            if len(vals) > 0:
                x = np.random.default_rng(42 + i + j).normal(loc=j, scale=0.05, size=len(vals))
                ax.scatter(x, vals, s=8, alpha=0.5)
        ax.set_title(cell_type)
        ax.tick_params(axis="x", rotation=20)
        ax.set_ylabel("Proportion")

    for j in range(len(MAJOR_CELL_ORDER), len(axes)):
        axes[j].axis("off")

    fig.suptitle("Donor-level major cell-type proportions by age_group2\n(primary denominator = all cells)", y=1.02)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_boxplots_by_agegroup4(long_df: pd.DataFrame, out_png: Path) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(14, 11), sharey=False)
    axes = axes.flatten()

    for i, cell_type in enumerate(MAJOR_CELL_ORDER):
        ax = axes[i]
        sub = long_df[long_df["major_cell_type_refined"] == cell_type].copy()
        y = [
            sub.loc[sub["age_group4"].astype("string") == grp, "prop_primary_all_cells"].dropna().to_numpy()
            for grp in AGE4_ORDER
        ]
        ax.boxplot(y, tick_labels=AGE4_ORDER)
        ax.set_title(cell_type)
        ax.tick_params(axis="x", rotation=25)
        ax.set_ylabel("Proportion")

    for j in range(len(MAJOR_CELL_ORDER), len(axes)):
        axes[j].axis("off")

    fig.suptitle("Donor-level major cell-type proportions by age_group4\n(primary denominator = all cells)", y=1.02)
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
        if sub["age_years"].notna().sum() >= 2 and sub["prop_primary_all_cells"].notna().sum() >= 2:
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

    fig.suptitle("Continuous-age view of donor-level major cell-type proportions\n(primary denominator = all cells)", y=1.02)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_effect_size_comparison(primary_stats: pd.DataFrame, sensitivity_stats: pd.DataFrame, out_png: Path) -> None:
    merged = primary_stats[["major_cell_type_refined", "age_coef_old_vs_young"]].merge(
        sensitivity_stats[["major_cell_type_refined", "age_coef_old_vs_young"]],
        on="major_cell_type_refined",
        how="outer",
        suffixes=("_primary", "_no_platelet"),
    )
    merged = merged[merged["major_cell_type_refined"] != "Platelet"].copy()
    merged = merged.set_index("major_cell_type_refined").reindex([ct for ct in MAJOR_CELL_ORDER if ct != "Platelet"]).reset_index()

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(merged))
    width = 0.38
    ax.bar(x - width/2, merged["age_coef_old_vs_young_primary"], width=width, label="Primary: all cells")
    ax.bar(x + width/2, merged["age_coef_old_vs_young_no_platelet"], width=width, label="Sensitivity: no platelet denominator")
    ax.axhline(0, linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(merged["major_cell_type_refined"], rotation=25)
    ax.set_ylabel("Age coefficient (old vs young) on log10 proportion")
    ax.set_title("Effect-size comparison: primary vs no-platelet sensitivity")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    setup_logging()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    logging.info("Loading Phase 0.5 outputs from %s", PHASE0_5_DIR)
    donor_all, cohort = build_cohort_tables()
    logging.info("Total donors in refined donor table: %d", donor_all["donor_id"].nunique())
    logging.info("Included Phase 1 donors: %d", cohort["donor_id"].nunique())

    if cohort.empty:
        raise RuntimeError("Phase 1 cohort is empty after filtering. Check Phase 0.5 outputs and thresholds.")

    n_controls_remaining = int(cohort["likely_control"].fillna(False).sum()) if "likely_control" in cohort.columns else 0
    n_count_mismatch = int((~cohort["count_sum_matches_total_cells_all"]).sum())
    logging.info("Likely controls remaining in Phase 1 cohort: %d", n_controls_remaining)
    logging.info("Donors with count-sum mismatch vs total_cells_all: %d", n_count_mismatch)
    if "age_group4" in cohort.columns:
        logging.info("Canonical age_group4 counts: %s", cohort["age_group4"].value_counts(dropna=False).to_dict())

    long_df = build_long_proportion_table(cohort)
    wide_primary = build_wide_proportion_table(cohort, "total_cells_all", "prop_primary_all_cells", exclude_platelet_from_prop=False)
    wide_no_platelet = build_wide_proportion_table(cohort, "total_cells_no_platelet", "prop_sensitivity_no_platelet", exclude_platelet_from_prop=True)

    cohort_by_age2, cohort_by_age4, donor_demo = cohort_summary_tables(cohort)

    logging.info("Fitting primary young-vs-old models (denominator = all cells)")
    stats_primary_age2 = fit_agegroup2_models(long_df, "log10_prop_primary_all_cells", sensitivity_label="primary_all_cells")
    stats_primary_age2["direction_old_vs_young"] = stats_primary_age2["age_coef_old_vs_young"].map(effect_direction_label)

    logging.info("Fitting sensitivity young-vs-old models (denominator = no platelet)")
    stats_no_platelet_age2 = fit_agegroup2_models(long_df, "log10_prop_sensitivity_no_platelet", sensitivity_label="no_platelet")
    stats_no_platelet_age2["direction_old_vs_young"] = stats_no_platelet_age2["age_coef_old_vs_young"].map(effect_direction_label)

    logging.info("Fitting continuous-age models")
    stats_primary_continuous = fit_age_continuous_models(long_df, "log10_prop_primary_all_cells", sensitivity_label="primary_all_cells")
    stats_no_platelet_continuous = fit_age_continuous_models(long_df, "log10_prop_sensitivity_no_platelet", sensitivity_label="no_platelet")

    # Save tables.
    saved_paths: dict[str, str] = {}
    saved_paths["phase1_cohort_used"] = str(save_table(cohort, OUT_DIR / "phase1_cohort_used"))
    saved_paths["phase1_donor_major_proportions_primary_wide"] = str(save_table(wide_primary, OUT_DIR / "phase1_donor_major_proportions_primary_wide"))
    saved_paths["phase1_donor_major_proportions_primary_long"] = str(save_table(long_df, OUT_DIR / "phase1_donor_major_proportions_primary_long"))
    saved_paths["phase1_donor_major_proportions_no_platelet_wide"] = str(save_table(wide_no_platelet, OUT_DIR / "phase1_donor_major_proportions_no_platelet_wide"))
    saved_paths["phase1_cohort_summary_by_agegroup2"] = str(save_table(cohort_by_age2, OUT_DIR / "phase1_cohort_summary_by_agegroup2"))
    saved_paths["phase1_cohort_summary_by_agegroup4"] = str(save_table(cohort_by_age4, OUT_DIR / "phase1_cohort_summary_by_agegroup4"))
    saved_paths["phase1_donor_demographics_table"] = str(save_table(donor_demo, OUT_DIR / "phase1_donor_demographics_table"))
    saved_paths["phase1_stats_agegroup2_primary_all_cells"] = str(save_table(stats_primary_age2, OUT_DIR / "phase1_stats_agegroup2_primary_all_cells"))
    saved_paths["phase1_stats_agegroup2_no_platelet_sensitivity"] = str(save_table(stats_no_platelet_age2, OUT_DIR / "phase1_stats_agegroup2_no_platelet_sensitivity"))
    saved_paths["phase1_stats_continuous_age_primary_all_cells"] = str(save_table(stats_primary_continuous, OUT_DIR / "phase1_stats_continuous_age_primary_all_cells"))
    saved_paths["phase1_stats_continuous_age_no_platelet_sensitivity"] = str(save_table(stats_no_platelet_continuous, OUT_DIR / "phase1_stats_continuous_age_no_platelet_sensitivity"))

    # Save figures.
    fig_dir = OUT_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_donor_counts_by_age(cohort, fig_dir / "phase1_donor_counts_by_age.png")
    plot_mean_composition_agegroup2(long_df, fig_dir / "phase1_mean_composition_agegroup2_primary.png")
    plot_boxplots_by_agegroup2(long_df, fig_dir / "phase1_boxplots_agegroup2_primary.png")
    plot_boxplots_by_agegroup4(long_df, fig_dir / "phase1_boxplots_agegroup4_primary.png")
    plot_scatter_ageyears(long_df, fig_dir / "phase1_scatter_ageyears_primary.png")
    plot_effect_size_comparison(stats_primary_age2, stats_no_platelet_age2, fig_dir / "phase1_effect_size_primary_vs_no_platelet.png")

    # Compact JSON summary.
    cohort_summary = summarize_cohort(cohort)
    top_primary_hits = stats_primary_age2.sort_values(["model_age_fdr_bh", "mw_fdr_bh"], na_position="last").head(10)
    summary = {
        "input_phase0_5_dir": str(PHASE0_5_DIR),
        "output_dir": str(OUT_DIR),
        "analysis_lock": {
            "use_phase1_include_default": USE_PHASE1_INCLUDE_DEFAULT,
            "exclude_likely_controls": EXCLUDE_LIKELY_CONTROLS,
            "primary_denominator": "total_cells_all",
            "sensitivity_denominator": "total_cells_no_platelet",
            "major_cell_type_column": "major_cell_type_refined",
            "keep_unresolved_as_other_or_review": True,
            "include_country_in_primary_model": INCLUDE_COUNTRY_IN_PRIMARY_MODEL,
        },
        "software": {
            "scipy_available": SCIPY_AVAILABLE,
            "statsmodels_available": STATSMODELS_AVAILABLE,
        },
        "cohort_summary": cohort_summary,
        "n_controls_remaining_in_phase1_cohort": n_controls_remaining,
        "n_count_sum_mismatch": n_count_mismatch,
        "top_primary_agegroup2_hits": top_primary_hits[[
            "major_cell_type_refined", "median_young", "median_old", "age_coef_old_vs_young",
            "age_pvalue_old_vs_young", "model_age_fdr_bh", "direction_old_vs_young", "model_status"
        ]].to_dict(orient="records"),
        "saved_paths": {**saved_paths, "figures_dir": str(fig_dir)},
    }
    summary_path = OUT_DIR / "phase1_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str))

    logging.info("Phase 1 complete.")
    logging.info("Included donors: %d", cohort["donor_id"].nunique())
    logging.info("Primary denominator: all cells per donor")
    logging.info("Sensitivity denominator: all cells except Platelet per donor")
    logging.info("Summary JSON: %s", summary_path)
    logging.info("Key output: %s", saved_paths["phase1_cohort_used"])
    logging.info("Key output: %s", saved_paths["phase1_stats_agegroup2_primary_all_cells"])
    logging.info("Key output: %s", fig_dir / "phase1_boxplots_agegroup2_primary.png")


if __name__ == "__main__":
    main()