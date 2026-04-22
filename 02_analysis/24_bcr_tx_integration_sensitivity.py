#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from scipy.stats import spearmanr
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
DEFAULT_IN_DIR = Path("/mnt/18T/chibao/atlas/data/09_phase2_bcell_aim4_tx_bcr_integration")
DEFAULT_OUT_DIR = DEFAULT_IN_DIR

AGE2_ORDER = ["young_under50", "old_50plus"]
AGE4_ORDER = ["19_32", "33_40", "41_49", "50_77"]

ALL_SUBTYPE_ORDER = [
    "naive_B",
    "memory_B_IGHMhi",
    "memory_B_IGHMlo",
    "atypical_B",
    "memory_B_unknown",
    "B_unknown",
]
HIGHCONF_SUBTYPE_ORDER = [
    "naive_B",
    "memory_B_IGHMhi",
    "memory_B_IGHMlo",
    "atypical_B",
]

MIN_DONORS_FOR_MODEL = 20
MIN_DONORS_FOR_CORRELATION = 20
MIN_DONORS_PER_WITHIN_SUBTYPE_MODEL = 20
MIN_CELLS_PER_DONOR_WITHIN_SUBTYPE = 10
SMOOTHING_COUNT = 0.5

DEFAULT_TX_DEPTH_MIN = 50
DEFAULT_MAX_UNKNOWN_FRAC = 0.20
DEFAULT_DOWNSAMPLE_N = 10
DEFAULT_RANDOM_SEED = 42

SENSITIVITY_ADJUSTED_COLS = [
    "scenario", "feature_name", "feature_family", "age_lens",
    "base_coef", "base_se", "base_pvalue", "base_fdr_bh",
    "adjusted_coef", "adjusted_se", "adjusted_pvalue", "adjusted_fdr_bh",
    "coef_ratio_adjusted_over_base", "attenuation_pct_abs", "direction_consistent",
    "subtype_covariates_used", "subtype_reference_omitted",
    "n_donors", "base_r2", "adjusted_r2", "adjustment_label", "model_status",
    "base_formula", "adjusted_formula", "scenario_note",
]

SENSITIVITY_CORR_COLS = [
    "scenario", "feature_name", "feature_family", "subtype", "rho",
    "pvalue", "fdr_bh", "direction", "n_donors", "analysis_family",
]

SENSITIVITY_WITHIN_COLS = [
    "scenario", "subtype", "endpoint", "age_lens", "coef", "se", "pvalue",
    "fdr_bh", "direction", "n_donors", "median_cells_per_donor", "formula",
    "model_status", "r2",
]

STABILITY_COLS = [
    "feature_name", "feature_family", "age_lens",
    "primary_base_coef", "primary_base_fdr_bh",
    "primary_adjusted_coef", "primary_adjusted_fdr_bh",
    "n_estimable_scenarios", "n_supportive_scenarios", "supportive_scenarios",
    "any_sensitivity_significant", "direction_consistent_all_estimable",
    "within_subtype_downsample_support_label", "consensus_label",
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
    if path.suffix == ".parquet" and path.exists():
        return pd.read_parquet(path)
    if path.suffix in {".csv", ".gz"} and path.exists():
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


# =========================
# HELPERS
# =========================
def normalize_string_series(s: pd.Series) -> pd.Series:
    return s.astype("string").str.strip()


def ensure_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    numeric_like = {
        "rho", "pvalue", "fdr_bh", "n_donors", "coef", "se", "r2",
        "base_coef", "base_se", "base_pvalue", "base_fdr_bh",
        "adjusted_coef", "adjusted_se", "adjusted_pvalue", "adjusted_fdr_bh",
        "coef_ratio_adjusted_over_base", "attenuation_pct_abs",
        "median_cells_per_donor", "base_r2", "adjusted_r2",
        "primary_base_coef", "primary_base_fdr_bh", "primary_adjusted_coef",
        "primary_adjusted_fdr_bh", "n_estimable_scenarios", "n_supportive_scenarios",
    }
    for col in columns:
        if col not in out.columns:
            out[col] = pd.Series(dtype="float64" if col in numeric_like else "object")
    return out[columns]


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
    if float(x) > 0:
        return "higher"
    if float(x) < 0:
        return "lower"
    return "no_change"


def set_orders(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "age_group2" in out.columns:
        out["age_group2"] = pd.Categorical(out["age_group2"], categories=AGE2_ORDER, ordered=True)
    if "age_group4" in out.columns:
        out["age_group4"] = pd.Categorical(out["age_group4"], categories=AGE4_ORDER, ordered=True)
    return out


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


def get_age_term(lens: str) -> tuple[str, str]:
    if lens == "binary_age_group2":
        return "C(age_group2)", "C(age_group2)[T.old_50plus]"
    if lens == "continuous_age_years":
        return "age_years", "age_years"
    raise ValueError(f"Unsupported lens: {lens}")


def safe_formula_rhs(age_term: str, covariates: list[str], subtype_covariates: list[str] | None = None) -> str:
    pieces = [age_term] + covariates + (subtype_covariates or [])
    return " + ".join([x for x in pieces if x])


def fit_robust_ols(df: pd.DataFrame, y_col: str, rhs: str) -> dict[str, Any]:
    if not STATSMODELS_AVAILABLE:
        return {"model_status": "missing_statsmodels"}
    tmp = df.copy()
    tmp[y_col] = pd.to_numeric(tmp[y_col], errors="coerce")
    tmp = tmp[tmp[y_col].notna()].copy()
    n_donors = int(tmp["donor_id"].nunique()) if "donor_id" in tmp.columns else int(len(tmp))
    if n_donors < MIN_DONORS_FOR_MODEL:
        return {"model_status": "insufficient_donors", "n_donors": n_donors}
    try:
        fit = smf.ols(formula=f"Q('{y_col}') ~ {rhs}", data=tmp).fit(cov_type="HC3")
        return {
            "model_status": "ok",
            "formula": f"Q('{y_col}') ~ {rhs}",
            "n_donors": n_donors,
            "params": fit.params.to_dict(),
            "bse": fit.bse.to_dict(),
            "pvalues": fit.pvalues.to_dict(),
            "r2": float(getattr(fit, "rsquared", np.nan)),
        }
    except Exception as e:
        return {"model_status": f"model_failed:{type(e).__name__}", "n_donors": n_donors}


def attenuation_pct(base_coef: float | None, adjusted_coef: float | None) -> float:
    if base_coef is None or adjusted_coef is None or pd.isna(base_coef) or pd.isna(adjusted_coef):
        return np.nan
    if float(base_coef) == 0.0:
        return np.nan
    return (1.0 - (abs(float(adjusted_coef)) / abs(float(base_coef)))) * 100.0


def adjustment_label(base_fdr: float | None, adj_fdr: float | None, atten_pct: float | None, direction_consistent: bool | None) -> str:
    if pd.isna(base_fdr):
        return "not_estimable"
    if float(base_fdr) >= 0.05:
        return "no_primary_age_signal"
    if pd.notna(adj_fdr) and float(adj_fdr) < 0.05 and bool(direction_consistent):
        if pd.notna(atten_pct) and float(atten_pct) >= 30:
            return "persists_but_attenuated"
        return "persists_after_subtype_adjustment"
    if pd.notna(atten_pct) and float(atten_pct) >= 30:
        return "attenuated_after_subtype_adjustment"
    return "uncertain_after_subtype_adjustment"


def choose_selected_features(donor_matrix: pd.DataFrame, feature_manifest: pd.DataFrame | None) -> tuple[list[str], dict[str, str]]:
    numeric_cols = donor_matrix.select_dtypes(include=["number"]).columns.tolist()
    exclude_prefixes = ("tx_subtype_frac__", "tx_subtype_count__")
    exclude_exact = {
        "age_years", "tx_subtype_denominator", "tx_subtype_fraction_sum",
        "tx_subtype_highconf_fraction_sum",
    }
    candidates = [
        c for c in numeric_cols
        if c not in exclude_exact and not c.startswith(exclude_prefixes)
    ]

    feature_family_map: dict[str, str] = {}
    selected: list[str] = []

    if feature_manifest is not None and not feature_manifest.empty and "feature_name" in feature_manifest.columns:
        fm = feature_manifest.copy()
        fm["feature_name"] = fm["feature_name"].astype(str)
        if "feature_family" in fm.columns:
            feature_family_map = dict(zip(fm["feature_name"], fm["feature_family"].astype(str)))
        if "selected_for_bridge" in fm.columns:
            selected = fm.loc[fm["selected_for_bridge"].fillna(False), "feature_name"].astype(str).tolist()
            selected = [x for x in selected if x in candidates]

    if not selected:
        selected = [
            c for c in candidates
            if c.startswith((
                "clone_bridge_", "isotype_", "light_", "heavy_v_family_",
                "heavy_j_gene_", "light_v_family_", "light_j_gene_"
            ))
        ]

    if not selected:
        selected = candidates

    def infer_family(feat: str) -> str:
        if feat.startswith("clone_bridge_"):
            return "clone_bridge"
        if feat.startswith("isotype_"):
            return "isotype_scalar"
        if feat.startswith("light_") or "kappa" in feat.lower() or "lambda" in feat.lower():
            return "light_chain_balance"
        if feat.startswith("heavy_v_family_"):
            return "heavy_v_family"
        if feat.startswith("heavy_j_gene_"):
            return "heavy_j_gene"
        if feat.startswith("light_v_family_"):
            return "light_v_family"
        if feat.startswith("light_j_gene_"):
            return "light_j_gene"
        return feature_family_map.get(feat, "other_numeric")

    for feat in selected:
        if feat not in feature_family_map:
            feature_family_map[feat] = infer_family(feat)

    return selected, feature_family_map


def subtype_fraction_columns(df: pd.DataFrame, highconf_only: bool = False) -> list[str]:
    order = HIGHCONF_SUBTYPE_ORDER if highconf_only else ALL_SUBTYPE_ORDER
    return [f"tx_subtype_frac__{s}" for s in order if f"tx_subtype_frac__{s}" in df.columns]


def choose_subtype_covariates(
    df: pd.DataFrame,
    mode: str = "all",
) -> tuple[list[str], str | None]:
    if mode == "highconf_only":
        candidate_cols = subtype_fraction_columns(df, highconf_only=True)
    else:
        candidate_cols = subtype_fraction_columns(df, highconf_only=False)

    keep = []
    for c in candidate_cols:
        s = pd.to_numeric(df[c], errors="coerce") if c in df.columns else pd.Series(dtype=float)
        if s.notna().sum() < MIN_DONORS_FOR_MODEL:
            continue
        if s.nunique(dropna=True) <= 1:
            continue
        if int((s > 0).sum()) < 10:
            continue
        keep.append(c)

    if len(keep) < 2:
        return [], None

    preferred_ref = "tx_subtype_frac__naive_B"
    if preferred_ref in keep:
        ref = preferred_ref
    else:
        means = {c: float(pd.to_numeric(df[c], errors="coerce").mean()) for c in keep}
        ref = max(means, key=means.get)

    covariates = [f"Q('{c}')" for c in keep if c != ref]
    return covariates, ref.replace("tx_subtype_frac__", "") if ref else None


def build_unknown_fraction(df: pd.DataFrame) -> pd.Series:
    cols = [c for c in ["tx_subtype_frac__memory_B_unknown", "tx_subtype_frac__B_unknown"] if c in df.columns]
    if not cols:
        return pd.Series(np.nan, index=df.index, dtype=float)
    return df[cols].apply(pd.to_numeric, errors="coerce").sum(axis=1)


# =========================
# CORRELATION SENSITIVITY
# =========================
def build_subtype_correlations(
    donor_matrix: pd.DataFrame,
    features: list[str],
    feature_family_map: dict[str, str],
    scenario: str,
    subtype_mode: str = "all",
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if not SCIPY_AVAILABLE:
        return ensure_columns(pd.DataFrame(rows), SENSITIVITY_CORR_COLS)

    subtype_cols = subtype_fraction_columns(donor_matrix, highconf_only=(subtype_mode == "highconf_only"))
    base_df = donor_matrix.copy()
    if "bridge_has_tx_subtype_profile" in base_df.columns:
        base_df = base_df[base_df["bridge_has_tx_subtype_profile"].fillna(False)].copy()

    for feat in features:
        for subtype_col in subtype_cols:
            tmp = base_df[["donor_id", feat, subtype_col]].copy()
            tmp[feat] = pd.to_numeric(tmp[feat], errors="coerce")
            tmp[subtype_col] = pd.to_numeric(tmp[subtype_col], errors="coerce")
            tmp = tmp.dropna()
            if len(tmp) < MIN_DONORS_FOR_CORRELATION:
                rows.append({
                    "scenario": scenario,
                    "feature_name": feat,
                    "feature_family": feature_family_map.get(feat, "NA"),
                    "subtype": subtype_col.replace("tx_subtype_frac__", ""),
                    "rho": np.nan,
                    "pvalue": np.nan,
                    "direction": "NA",
                    "n_donors": int(len(tmp)),
                    "analysis_family": "spearman_feature_vs_subtype",
                })
                continue
            try:
                rho, pval = spearmanr(tmp[feat], tmp[subtype_col], nan_policy="omit")
            except Exception:
                rho, pval = np.nan, np.nan
            rows.append({
                "scenario": scenario,
                "feature_name": feat,
                "feature_family": feature_family_map.get(feat, "NA"),
                "subtype": subtype_col.replace("tx_subtype_frac__", ""),
                "rho": float(rho) if pd.notna(rho) else np.nan,
                "pvalue": float(pval) if pd.notna(pval) else np.nan,
                "direction": direction_label(rho),
                "n_donors": int(len(tmp)),
                "analysis_family": "spearman_feature_vs_subtype",
            })

    out = ensure_columns(pd.DataFrame(rows), SENSITIVITY_CORR_COLS)
    if not out.empty:
        for scenario_name in out["scenario"].astype("string").dropna().unique().tolist():
            mask = out["scenario"].astype("string").eq(scenario_name) & pd.to_numeric(out["pvalue"], errors="coerce").notna()
            out.loc[mask, "fdr_bh"] = benjamini_hochberg(pd.to_numeric(out.loc[mask, "pvalue"], errors="coerce"))
    return out


# =========================
# ADJUSTED-MODEL SENSITIVITY
# =========================
def fit_sensitivity_adjusted_models(
    donor_matrix: pd.DataFrame,
    features: list[str],
    feature_family_map: dict[str, str],
    scenario: str,
    scenario_note: str,
    subtype_mode: str = "all",
    include_country: bool = False,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    base_df = donor_matrix.copy()
    if "bridge_has_tx_subtype_profile" in base_df.columns:
        base_df = base_df[base_df["bridge_has_tx_subtype_profile"].fillna(False)].copy()

    subtype_covs, subtype_ref = choose_subtype_covariates(base_df, mode=subtype_mode)

    for feat in features:
        for lens in ["binary_age_group2", "continuous_age_years"]:
            age_term, term_key = get_age_term(lens)
            covs = choose_covariates(base_df, include_country=include_country, exclude={"age_group2"} if lens == "binary_age_group2" else set())
            rhs_base = safe_formula_rhs(age_term, covs)
            rhs_adj = safe_formula_rhs(age_term, covs, subtype_covs)

            fit_base = fit_robust_ols(base_df, feat, rhs_base)
            fit_adj = fit_robust_ols(base_df, feat, rhs_adj) if subtype_covs else {"model_status": "no_informative_subtype_covariates"}

            base_coef = pd.to_numeric(fit_base.get("params", {}).get(term_key, np.nan), errors="coerce")
            adj_coef = pd.to_numeric(fit_adj.get("params", {}).get(term_key, np.nan), errors="coerce")
            dir_consistent = bool(pd.notna(base_coef) and pd.notna(adj_coef) and np.sign(base_coef) == np.sign(adj_coef))
            atten_pct = attenuation_pct(base_coef, adj_coef)

            rows.append({
                "scenario": scenario,
                "feature_name": feat,
                "feature_family": feature_family_map.get(feat, "NA"),
                "age_lens": lens,
                "base_coef": base_coef,
                "base_se": pd.to_numeric(fit_base.get("bse", {}).get(term_key, np.nan), errors="coerce"),
                "base_pvalue": pd.to_numeric(fit_base.get("pvalues", {}).get(term_key, np.nan), errors="coerce"),
                "adjusted_coef": adj_coef,
                "adjusted_se": pd.to_numeric(fit_adj.get("bse", {}).get(term_key, np.nan), errors="coerce"),
                "adjusted_pvalue": pd.to_numeric(fit_adj.get("pvalues", {}).get(term_key, np.nan), errors="coerce"),
                "coef_ratio_adjusted_over_base": (adj_coef / base_coef) if pd.notna(base_coef) and base_coef != 0 and pd.notna(adj_coef) else np.nan,
                "attenuation_pct_abs": atten_pct,
                "direction_consistent": dir_consistent,
                "subtype_covariates_used": ", ".join([x.replace("Q('", "").replace("')", "") for x in subtype_covs]),
                "subtype_reference_omitted": subtype_ref,
                "n_donors": int(fit_base.get("n_donors", fit_adj.get("n_donors", np.nan))) if str(fit_base.get("n_donors", fit_adj.get("n_donors", ""))).strip() != "" else np.nan,
                "base_r2": pd.to_numeric(fit_base.get("r2", np.nan), errors="coerce"),
                "adjusted_r2": pd.to_numeric(fit_adj.get("r2", np.nan), errors="coerce"),
                "adjustment_label": pd.NA,
                "model_status": fit_base.get("model_status", "NA") if fit_base.get("model_status", "NA") != "ok" else fit_adj.get("model_status", "ok"),
                "base_formula": fit_base.get("formula", ""),
                "adjusted_formula": fit_adj.get("formula", ""),
                "scenario_note": scenario_note,
            })

    out = ensure_columns(pd.DataFrame(rows), SENSITIVITY_ADJUSTED_COLS)
    if out.empty:
        return out

    for scenario_name in out["scenario"].astype("string").dropna().unique().tolist():
        for lens in ["binary_age_group2", "continuous_age_years"]:
            mask_base = (
                out["scenario"].astype("string").eq(scenario_name)
                & out["age_lens"].astype("string").eq(lens)
                & pd.to_numeric(out["base_pvalue"], errors="coerce").notna()
            )
            mask_adj = (
                out["scenario"].astype("string").eq(scenario_name)
                & out["age_lens"].astype("string").eq(lens)
                & pd.to_numeric(out["adjusted_pvalue"], errors="coerce").notna()
            )
            out.loc[mask_base, "base_fdr_bh"] = benjamini_hochberg(pd.to_numeric(out.loc[mask_base, "base_pvalue"], errors="coerce"))
            out.loc[mask_adj, "adjusted_fdr_bh"] = benjamini_hochberg(pd.to_numeric(out.loc[mask_adj, "adjusted_pvalue"], errors="coerce"))

    out["adjustment_label"] = [
        adjustment_label(bf, af, at, dc)
        for bf, af, at, dc in zip(
            pd.to_numeric(out["base_fdr_bh"], errors="coerce"),
            pd.to_numeric(out["adjusted_fdr_bh"], errors="coerce"),
            pd.to_numeric(out["attenuation_pct_abs"], errors="coerce"),
            out["direction_consistent"],
        )
    ]
    return out


# =========================
# WITHIN-SUBTYPE SENSITIVITY
# =========================
def derive_isotype_simple(series: pd.Series) -> pd.Series:
    s = series.astype("string").str.upper()
    out = pd.Series(pd.NA, index=series.index, dtype="string")
    out = out.mask(s.str.contains("IGHA", na=False), "IGHA")
    out = out.mask(s.str.contains("IGHG", na=False), "IGHG")
    out = out.mask(s.str.contains("IGHE", na=False), "IGHE")
    out = out.mask(s.str.contains("IGHD", na=False) & ~s.str.contains("IGHM", na=False), "IGHD")
    out = out.mask(s.str.contains("IGHM", na=False), "IGHM")
    return out


def derive_light_locus(series: pd.Series) -> pd.Series:
    s = series.astype("string").str.upper()
    out = pd.Series(pd.NA, index=series.index, dtype="string")
    out = out.mask(s.str.contains("IGK", na=False), "IGK")
    out = out.mask(s.str.contains("IGL", na=False), "IGL")
    return out


def build_within_subtype_donor_metrics(cell_matrix: pd.DataFrame) -> pd.DataFrame:
    if cell_matrix is None or cell_matrix.empty:
        return pd.DataFrame()

    cells = cell_matrix.copy()
    cells["donor_id"] = normalize_string_series(cells["donor_id"])
    if "bcr_cell_subtype" not in cells.columns:
        raise KeyError("Expected bcr_cell_subtype in tx_bcr_bridge_cell_matrix.")
    cells["bcr_cell_subtype"] = normalize_string_series(cells["bcr_cell_subtype"])

    if "heavy_isotype_family" in cells.columns:
        cells["_isotype_simple"] = derive_isotype_simple(cells["heavy_isotype_family"])
    else:
        cells["_isotype_simple"] = pd.Series(pd.NA, index=cells.index, dtype="string")

    if "light_locus" in cells.columns:
        cells["_light_locus"] = derive_light_locus(cells["light_locus"])
    else:
        cells["_light_locus"] = pd.Series(pd.NA, index=cells.index, dtype="string")

    if "is_switched" in cells.columns:
        cells["_is_switched"] = pd.to_numeric(cells["is_switched"], errors="coerce").fillna(0).astype(int)
    else:
        cells["_is_switched"] = cells["_isotype_simple"].isin(["IGHA", "IGHG", "IGHE"]).astype(int)

    if "is_unswitched" in cells.columns:
        cells["_is_unswitched"] = pd.to_numeric(cells["is_unswitched"], errors="coerce").fillna(0).astype(int)
    else:
        cells["_is_unswitched"] = cells["_isotype_simple"].isin(["IGHM", "IGHD"]).astype(int)

    rows = []
    for subtype in HIGHCONF_SUBTYPE_ORDER:
        sub = cells[cells["bcr_cell_subtype"].astype("string") == subtype].copy()
        if sub.empty:
            continue

        donor_metrics = sub.groupby("donor_id", observed=False).agg(
            n_cells=("donor_id", "size"),
            age_years=("age_years", "first"),
            age_group2=("age_group2", "first"),
            age_group4=("age_group4", "first"),
            sex=("sex", "first"),
            self_reported_ethnicity=("self_reported_ethnicity", "first"),
            Country=("Country", "first") if "Country" in sub.columns else ("donor_id", "first"),
            switched_count=("_is_switched", "sum"),
            unswitched_count=("_is_unswitched", "sum"),
            igm_count=("_isotype_simple", lambda x: int((x == "IGHM").sum())),
            igd_count=("_isotype_simple", lambda x: int((x == "IGHD").sum())),
            iga_count=("_isotype_simple", lambda x: int((x == "IGHA").sum())),
            igg_count=("_isotype_simple", lambda x: int((x == "IGHG").sum())),
            ige_count=("_isotype_simple", lambda x: int((x == "IGHE").sum())),
            igk_count=("_light_locus", lambda x: int((x == "IGK").sum())),
            igl_count=("_light_locus", lambda x: int((x == "IGL").sum())),
        ).reset_index()

        donor_metrics = donor_metrics[donor_metrics["n_cells"] >= MIN_CELLS_PER_DONOR_WITHIN_SUBTYPE].copy()
        if donor_metrics.empty:
            continue

        d = pd.to_numeric(donor_metrics["n_cells"], errors="coerce")
        for num, out_col in [
            ("switched_count", "switched_fraction"),
            ("unswitched_count", "unswitched_fraction"),
            ("igm_count", "IGHM_fraction"),
            ("igd_count", "IGHD_fraction"),
            ("iga_count", "IGHA_fraction"),
            ("igg_count", "IGHG_fraction"),
            ("ige_count", "IGHE_fraction"),
            ("igk_count", "IGK_fraction"),
            ("igl_count", "IGL_fraction"),
        ]:
            donor_metrics[out_col] = (pd.to_numeric(donor_metrics[num], errors="coerce") + SMOOTHING_COUNT) / (d + 1.0)

        donor_metrics["subtype"] = subtype
        rows.append(donor_metrics)

    return pd.concat(rows, axis=0, ignore_index=True) if rows else pd.DataFrame()


def downsample_cell_matrix(cell_matrix: pd.DataFrame, n_per_group: int, random_seed: int) -> pd.DataFrame:
    if cell_matrix is None or cell_matrix.empty:
        return pd.DataFrame()
    if "donor_id" not in cell_matrix.columns or "bcr_cell_subtype" not in cell_matrix.columns:
        return pd.DataFrame()

    frames = []
    cells = cell_matrix.copy()
    cells["donor_id"] = normalize_string_series(cells["donor_id"])
    cells["bcr_cell_subtype"] = normalize_string_series(cells["bcr_cell_subtype"])

    for _, g in cells.groupby(["donor_id", "bcr_cell_subtype"], observed=False, sort=False):
        if len(g) < n_per_group:
            continue
        rs = int(abs(hash((str(g.iloc[0]["donor_id"]), str(g.iloc[0]["bcr_cell_subtype"]), random_seed))) % (2**32 - 1))
        frames.append(g.sample(n=n_per_group, replace=False, random_state=rs))

    return pd.concat(frames, axis=0, ignore_index=True) if frames else pd.DataFrame()


def fit_within_subtype_models(within_metrics: pd.DataFrame) -> pd.DataFrame:
    if within_metrics is None or within_metrics.empty:
        return ensure_columns(pd.DataFrame(), SENSITIVITY_WITHIN_COLS)

    endpoints = [
        "switched_fraction", "unswitched_fraction", "IGHM_fraction", "IGHD_fraction",
        "IGHA_fraction", "IGHG_fraction", "IGHE_fraction", "IGK_fraction", "IGL_fraction",
    ]
    rows = []

    for subtype in HIGHCONF_SUBTYPE_ORDER:
        sub = within_metrics[within_metrics["subtype"].astype("string") == subtype].copy()
        if sub["donor_id"].nunique() < MIN_DONORS_PER_WITHIN_SUBTYPE_MODEL:
            for endpoint in endpoints:
                for lens in ["binary_age_group2", "continuous_age_years"]:
                    rows.append({
                        "subtype": subtype,
                        "endpoint": endpoint,
                        "age_lens": lens,
                        "model_status": "insufficient_donors",
                        "n_donors": int(sub["donor_id"].nunique()),
                        "median_cells_per_donor": float(pd.to_numeric(sub["n_cells"], errors="coerce").median()) if len(sub) else np.nan,
                    })
            continue

        for endpoint in endpoints:
            sub[endpoint] = pd.to_numeric(sub[endpoint], errors="coerce")
            for lens in ["binary_age_group2", "continuous_age_years"]:
                age_term, term_key = get_age_term(lens)
                covs = choose_covariates(sub, include_country=False, exclude={"age_group2"} if lens == "binary_age_group2" else set())
                rhs = safe_formula_rhs(age_term, covs)
                fit = fit_robust_ols(sub, endpoint, rhs)
                rows.append({
                    "subtype": subtype,
                    "endpoint": endpoint,
                    "age_lens": lens,
                    "coef": pd.to_numeric(fit.get("params", {}).get(term_key, np.nan), errors="coerce"),
                    "se": pd.to_numeric(fit.get("bse", {}).get(term_key, np.nan), errors="coerce"),
                    "pvalue": pd.to_numeric(fit.get("pvalues", {}).get(term_key, np.nan), errors="coerce"),
                    "direction": direction_label(pd.to_numeric(fit.get("params", {}).get(term_key, np.nan), errors="coerce")),
                    "n_donors": int(fit.get("n_donors", np.nan)) if str(fit.get("n_donors", "")).strip() != "" else np.nan,
                    "median_cells_per_donor": float(pd.to_numeric(sub["n_cells"], errors="coerce").median()) if len(sub) else np.nan,
                    "formula": fit.get("formula", ""),
                    "model_status": fit.get("model_status", "NA"),
                    "r2": pd.to_numeric(fit.get("r2", np.nan), errors="coerce"),
                })

    out = ensure_columns(pd.DataFrame(rows), [c for c in SENSITIVITY_WITHIN_COLS if c != "scenario"])
    for subtype in HIGHCONF_SUBTYPE_ORDER:
        for lens in ["binary_age_group2", "continuous_age_years"]:
            mask = (
                out["subtype"].astype("string").eq(subtype)
                & out["age_lens"].astype("string").eq(lens)
                & pd.to_numeric(out["pvalue"], errors="coerce").notna()
            )
            out.loc[mask, "fdr_bh"] = benjamini_hochberg(pd.to_numeric(out.loc[mask, "pvalue"], errors="coerce"))
    return out


# =========================
# STABILITY SYNTHESIS
# =========================
def within_subtype_support_label(feature_family: str, age_lens: str, within_models: pd.DataFrame) -> str:
    if within_models is None or within_models.empty:
        return "not_tested"

    family_to_endpoints = {
        "isotype_scalar": {"IGHM_fraction", "IGHD_fraction", "IGHA_fraction", "IGHG_fraction", "IGHE_fraction", "switched_fraction", "unswitched_fraction"},
        "light_chain_balance": {"IGK_fraction", "IGL_fraction"},
    }
    endpoints = family_to_endpoints.get(feature_family)
    if not endpoints:
        return "not_tested_for_feature_family"

    sub = within_models[
        within_models["age_lens"].astype("string").eq(age_lens)
        & within_models["endpoint"].astype("string").isin(endpoints)
    ].copy()
    if sub.empty:
        return "not_tested"
    sig = pd.to_numeric(sub["fdr_bh"], errors="coerce").lt(0.05)
    return "within_subtype_signal_present" if bool(sig.any()) else "no_within_subtype_signal_detected"


def derive_consensus_label(
    primary_base_fdr: float | None,
    n_estimable: int,
    n_supportive: int,
    any_sig: bool,
    dir_consistent: bool,
) -> str:
    if pd.isna(primary_base_fdr):
        return "not_estimable"
    if float(primary_base_fdr) >= 0.05:
        return "no_primary_age_signal"
    if n_estimable == 0:
        return "not_estimable"
    if n_supportive >= 2 and dir_consistent and any_sig:
        return "stable_consensus"
    if n_supportive >= 1 and dir_consistent:
        return "stable_support"
    if any_sig and dir_consistent:
        return "supported_in_sensitivity"
    if dir_consistent:
        return "consistent"
    if n_supportive >= 1:
        return "mixed_support"
    return "unstable"


def build_stability_labels(
    primary_adjusted: pd.DataFrame,
    sensitivity_adjusted: pd.DataFrame,
    downsample_within_models: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    if primary_adjusted is None or primary_adjusted.empty:
        return ensure_columns(pd.DataFrame(rows), STABILITY_COLS)

    for _, prow in primary_adjusted.iterrows():
        feat = str(prow.get("feature_name", ""))
        fam = str(prow.get("feature_family", "NA"))
        lens = str(prow.get("age_lens", "NA"))
        p_base_coef = pd.to_numeric(prow.get("base_coef", np.nan), errors="coerce")
        p_base_fdr = pd.to_numeric(prow.get("base_fdr_bh", np.nan), errors="coerce")
        p_adj_coef = pd.to_numeric(prow.get("adjusted_coef", np.nan), errors="coerce")
        p_adj_fdr = pd.to_numeric(prow.get("adjusted_fdr_bh", np.nan), errors="coerce")

        ssub = sensitivity_adjusted[
            sensitivity_adjusted["feature_name"].astype("string").eq(feat)
            & sensitivity_adjusted["age_lens"].astype("string").eq(lens)
        ].copy() if sensitivity_adjusted is not None and not sensitivity_adjusted.empty else pd.DataFrame()

        n_estimable = 0
        n_supportive = 0
        supportive = []
        sig_flags = []
        dir_flags = []

        for _, srow in ssub.iterrows():
            status = str(srow.get("model_status", ""))
            coef = pd.to_numeric(srow.get("adjusted_coef", np.nan), errors="coerce")
            fdr = pd.to_numeric(srow.get("adjusted_fdr_bh", np.nan), errors="coerce")
            if status != "ok" or pd.isna(coef):
                continue
            n_estimable += 1
            same_dir = bool(pd.notna(p_base_coef) and pd.notna(coef) and np.sign(p_base_coef) == np.sign(coef))
            dir_flags.append(same_dir)
            is_sig = bool(pd.notna(fdr) and float(fdr) < 0.05)
            sig_flags.append(is_sig)
            if same_dir and is_sig:
                n_supportive += 1
                supportive.append(str(srow.get("scenario", "NA")))

        any_sig = any(sig_flags) if sig_flags else False
        dir_consistent = all(dir_flags) if dir_flags else False

        rows.append({
            "feature_name": feat,
            "feature_family": fam,
            "age_lens": lens,
            "primary_base_coef": p_base_coef,
            "primary_base_fdr_bh": p_base_fdr,
            "primary_adjusted_coef": p_adj_coef,
            "primary_adjusted_fdr_bh": p_adj_fdr,
            "n_estimable_scenarios": int(n_estimable),
            "n_supportive_scenarios": int(n_supportive),
            "supportive_scenarios": ";".join(sorted(set(supportive))) if supportive else "",
            "any_sensitivity_significant": any_sig,
            "direction_consistent_all_estimable": dir_consistent,
            "within_subtype_downsample_support_label": within_subtype_support_label(fam, lens, downsample_within_models),
            "consensus_label": derive_consensus_label(p_base_fdr, n_estimable, n_supportive, any_sig, dir_consistent),
        })

    return ensure_columns(pd.DataFrame(rows), STABILITY_COLS)


# =========================
# FIGURES
# =========================
def make_scenario_counts(sensitivity_adjusted: pd.DataFrame, out_dir: Path) -> None:
    if sensitivity_adjusted is None or sensitivity_adjusted.empty:
        return
    counts = sensitivity_adjusted["scenario"].astype("string").value_counts(dropna=False)
    if counts.empty:
        return
    plt.figure(figsize=(8, 4))
    counts.plot(kind="bar")
    plt.ylabel("Number of model rows")
    plt.xlabel("Sensitivity scenario")
    plt.title("Sensitivity model rows by scenario")
    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_dir / "tx_bcr_sensitivity_scenario_counts.png", dpi=300, bbox_inches="tight")
    plt.close()


def make_consensus_counts(stability: pd.DataFrame, out_dir: Path) -> None:
    if stability is None or stability.empty:
        return
    counts = stability["consensus_label"].astype("string").value_counts(dropna=False)
    if counts.empty:
        return
    plt.figure(figsize=(8, 4))
    counts.plot(kind="bar")
    plt.ylabel("Number of feature-lens tests")
    plt.xlabel("Consensus label")
    plt.title("Bridge sensitivity consensus labels")
    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_dir / "tx_bcr_sensitivity_consensus_labels.png", dpi=300, bbox_inches="tight")
    plt.close()


# =========================
# CLI / MAIN
# =========================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Script 24: transcriptome–BCR integration sensitivity workflow")
    parser.add_argument("--in-dir", type=Path, default=DEFAULT_IN_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--include-country-in-model", action="store_true")
    parser.add_argument("--tx-depth-min", type=int, default=DEFAULT_TX_DEPTH_MIN)
    parser.add_argument("--max-unknown-frac", type=float, default=DEFAULT_MAX_UNKNOWN_FRAC)
    parser.add_argument("--downsample-n", type=int, default=DEFAULT_DOWNSAMPLE_N)
    parser.add_argument("--random-seed", type=int, default=DEFAULT_RANDOM_SEED)
    parser.add_argument("--make-figures", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging()

    logging.info("Starting Script 24: transcriptome–BCR integration sensitivity workflow")
    logging.info("Input directory: %s", args.in_dir)
    logging.info("Output directory: %s", args.out_dir)

    donor_matrix = load_any_table(args.in_dir / "tx_bcr_bridge_donor_matrix")
    cell_matrix = load_any_table(args.in_dir / "tx_bcr_bridge_cell_matrix")
    feature_manifest = load_any_table(args.in_dir / "tx_bcr_bridge_feature_manifest")
    primary_adjusted = load_any_table(args.in_dir / "tx_bcr_subtype_adjusted_models")

    donor_matrix = set_orders(donor_matrix)
    cell_matrix = set_orders(cell_matrix)
    if "donor_id" in donor_matrix.columns:
        donor_matrix["donor_id"] = normalize_string_series(donor_matrix["donor_id"])
    if "donor_id" in cell_matrix.columns:
        cell_matrix["donor_id"] = normalize_string_series(cell_matrix["donor_id"])

    features, feature_family_map = choose_selected_features(donor_matrix, feature_manifest)
    logging.info("Selected bridge features for sensitivity testing: %d", len(features))

    # donor-level scenario definitions
    tx_depth = pd.to_numeric(donor_matrix.get("tx_subtype_denominator", pd.Series(np.nan, index=donor_matrix.index)), errors="coerce")
    unknown_frac = build_unknown_fraction(donor_matrix)

    scenario_specs = [
        {
            "name": "stricter_tx_depth_ge50",
            "mask": tx_depth.ge(args.tx_depth_min) if len(tx_depth) == len(donor_matrix) else pd.Series(True, index=donor_matrix.index),
            "note": f"Restrict donors to tx_subtype_denominator >= {args.tx_depth_min}",
            "subtype_mode": "all",
        },
        {
            "name": "highconf_only_covariates",
            "mask": pd.Series(True, index=donor_matrix.index),
            "note": "Use only high-confidence subtype fractions as subtype covariates",
            "subtype_mode": "highconf_only",
        },
        {
            "name": "low_unknown_tx_le20pct",
            "mask": unknown_frac.le(args.max_unknown_frac) if len(unknown_frac) == len(donor_matrix) else pd.Series(True, index=donor_matrix.index),
            "note": f"Restrict donors to unknown subtype fraction <= {args.max_unknown_frac:.2f}",
            "subtype_mode": "all",
        },
    ]

    adjusted_results = []
    corr_results = []

    for spec in scenario_specs:
        mask = spec["mask"].fillna(False) if isinstance(spec["mask"], pd.Series) else pd.Series(True, index=donor_matrix.index)
        sub_dm = donor_matrix.loc[mask].copy()
        logging.info("Running donor-level sensitivity scenario: %s (n donors = %s)", spec["name"], f"{sub_dm['donor_id'].nunique():,}" if 'donor_id' in sub_dm.columns else str(len(sub_dm)))

        adjusted_results.append(
            fit_sensitivity_adjusted_models(
                donor_matrix=sub_dm,
                features=features,
                feature_family_map=feature_family_map,
                scenario=spec["name"],
                scenario_note=spec["note"],
                subtype_mode=spec["subtype_mode"],
                include_country=args.include_country_in_model,
            )
        )
        corr_results.append(
            build_subtype_correlations(
                donor_matrix=sub_dm,
                features=features,
                feature_family_map=feature_family_map,
                scenario=spec["name"],
                subtype_mode=spec["subtype_mode"],
            )
        )

    sensitivity_adjusted = pd.concat(adjusted_results, axis=0, ignore_index=True) if adjusted_results else ensure_columns(pd.DataFrame(), SENSITIVITY_ADJUSTED_COLS)
    sensitivity_correlations = pd.concat(corr_results, axis=0, ignore_index=True) if corr_results else ensure_columns(pd.DataFrame(), SENSITIVITY_CORR_COLS)

    # within-subtype equalized-depth sensitivity
    logging.info("Running within-subtype downsampling sensitivity: %s cells per donor-subtype", args.downsample_n)
    downsampled_cells = downsample_cell_matrix(cell_matrix, n_per_group=args.downsample_n, random_seed=args.random_seed)
    downsample_within_metrics = build_within_subtype_donor_metrics(downsampled_cells)
    downsample_within_models = fit_within_subtype_models(downsample_within_metrics)
    if not downsample_within_models.empty:
        downsample_within_models.insert(0, "scenario", "within_subtype_downsampled")
        downsample_within_models = ensure_columns(downsample_within_models, SENSITIVITY_WITHIN_COLS)
    else:
        downsample_within_models = ensure_columns(pd.DataFrame(), SENSITIVITY_WITHIN_COLS)

    stability = build_stability_labels(
        primary_adjusted=primary_adjusted,
        sensitivity_adjusted=sensitivity_adjusted,
        downsample_within_models=downsample_within_models,
    )

    save_table(sensitivity_adjusted, args.out_dir / "tx_bcr_bridge_sensitivity_models")
    save_table(sensitivity_correlations, args.out_dir / "tx_bcr_bridge_sensitivity_correlations")
    save_table(downsample_within_models, args.out_dir / "tx_bcr_bridge_sensitivity_within_subtype_models")
    save_table(stability, args.out_dir / "tx_bcr_bridge_stability_labels")

    summary = {
        "n_primary_bridge_features": int(len(features)),
        "n_primary_adjusted_rows": int(len(primary_adjusted)),
        "n_sensitivity_adjusted_rows": int(len(sensitivity_adjusted)),
        "n_sensitivity_correlation_rows": int(len(sensitivity_correlations)),
        "n_within_subtype_downsample_rows": int(len(downsample_within_models)),
        "n_stability_rows": int(len(stability)),
        "scenario_names": [str(x) for x in sensitivity_adjusted["scenario"].astype("string").dropna().unique().tolist()] if not sensitivity_adjusted.empty else [],
        "n_stable_consensus": int(stability["consensus_label"].astype("string").eq("stable_consensus").sum()) if not stability.empty else 0,
        "n_stable_support": int(stability["consensus_label"].astype("string").eq("stable_support").sum()) if not stability.empty else 0,
        "n_unstable": int(stability["consensus_label"].astype("string").eq("unstable").sum()) if not stability.empty else 0,
        "downsample_n": int(args.downsample_n),
        "tx_depth_min": int(args.tx_depth_min),
        "max_unknown_frac": float(args.max_unknown_frac),
    }
    write_json(summary, args.out_dir / "tx_bcr_bridge_sensitivity_summary.json")

    if args.make_figures:
        fig_dir = args.out_dir / "figures"
        make_scenario_counts(sensitivity_adjusted, fig_dir)
        make_consensus_counts(stability, fig_dir)

    logging.info("Finished Script 24.")
    logging.info("Sensitivity adjusted-model rows: %s", f"{len(sensitivity_adjusted):,}")
    logging.info("Sensitivity correlation rows: %s", f"{len(sensitivity_correlations):,}")
    logging.info("Within-subtype downsample rows: %s", f"{len(downsample_within_models):,}")
    logging.info("Stability rows: %s", f"{len(stability):,}")


if __name__ == "__main__":
    main()