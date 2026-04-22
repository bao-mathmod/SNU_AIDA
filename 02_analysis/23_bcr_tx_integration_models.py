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

MIN_DONORS_FOR_CORRELATION = 20
MIN_DONORS_FOR_MODEL = 20
MIN_DONORS_PER_WITHIN_SUBTYPE_MODEL = 20
MIN_CELLS_PER_DONOR_WITHIN_SUBTYPE = 10
SMOOTHING_COUNT = 0.5

CORRELATION_COLS = [
    "feature_name", "feature_family", "subtype", "rho", "pvalue", "fdr_bh",
    "direction", "n_donors", "analysis_family",
]

ADJUSTED_MODEL_COLS = [
    "feature_name", "feature_family", "age_lens",
    "base_coef", "base_se", "base_pvalue", "base_fdr_bh",
    "adjusted_coef", "adjusted_se", "adjusted_pvalue", "adjusted_fdr_bh",
    "coef_ratio_adjusted_over_base", "attenuation_pct_abs", "direction_consistent",
    "subtype_covariates_used", "subtype_reference_omitted",
    "n_donors", "base_r2", "adjusted_r2", "adjustment_label", "model_status",
    "base_formula", "adjusted_formula",
]

WITHIN_SUBTYPE_MODEL_COLS = [
    "subtype", "endpoint", "age_lens", "coef", "se", "pvalue", "fdr_bh",
    "direction", "n_donors", "median_cells_per_donor", "formula",
    "model_status", "r2",
]

EVIDENCE_COLS = [
    "feature_name", "feature_family", "age_lens", "adjustment_label",
    "top_correlated_subtype", "top_correlation_rho", "top_correlation_fdr_bh",
    "within_subtype_support_label",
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
        "top_correlation_rho", "top_correlation_fdr_bh", "median_cells_per_donor",
        "base_r2", "adjusted_r2",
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
    if len(tmp) < MIN_DONORS_FOR_MODEL:
        return {"model_status": "insufficient_donors", "n_donors": int(tmp["donor_id"].nunique()) if "donor_id" in tmp.columns else int(len(tmp))}
    try:
        fit = smf.ols(formula=f"Q('{y_col}') ~ {rhs}", data=tmp).fit(cov_type="HC3")
        return {
            "model_status": "ok",
            "formula": f"Q('{y_col}') ~ {rhs}",
            "n_donors": int(tmp["donor_id"].nunique()) if "donor_id" in tmp.columns else int(len(tmp)),
            "params": fit.params.to_dict(),
            "bse": fit.bse.to_dict(),
            "pvalues": fit.pvalues.to_dict(),
            "r2": float(getattr(fit, "rsquared", np.nan)),
        }
    except Exception as e:
        return {"model_status": f"model_failed:{type(e).__name__}", "n_donors": int(tmp["donor_id"].nunique()) if "donor_id" in tmp.columns else int(len(tmp))}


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
    cols = [f"tx_subtype_frac__{s}" for s in order if f"tx_subtype_frac__{s}" in df.columns]
    return cols


def choose_subtype_covariates(df: pd.DataFrame) -> tuple[list[str], str | None]:
    # Prefer high-confidence subtype fractions when available with sufficient variation.
    highconf = subtype_fraction_columns(df, highconf_only=True)
    all_cols = subtype_fraction_columns(df, highconf_only=False)

    def informative(cols: list[str]) -> list[str]:
        keep = []
        for c in cols:
            s = pd.to_numeric(df[c], errors="coerce") if c in df.columns else pd.Series(dtype=float)
            if s.notna().sum() < MIN_DONORS_FOR_MODEL:
                continue
            if s.nunique(dropna=True) <= 1:
                continue
            if int((s > 0).sum()) < 10:
                continue
            keep.append(c)
        return keep

    usable_highconf = informative(highconf)
    usable_all = informative(all_cols)
    usable = usable_highconf if len(usable_highconf) >= 2 else usable_all
    if len(usable) < 2:
        return [], None

    preferred_ref = "tx_subtype_frac__naive_B"
    if preferred_ref in usable:
        ref = preferred_ref
    else:
        means = {c: float(pd.to_numeric(df[c], errors="coerce").mean()) for c in usable}
        ref = max(means, key=means.get)

    covariates = [f"Q('{c}')" for c in usable if c != ref]
    return covariates, ref.replace("tx_subtype_frac__", "") if ref else None


# =========================
# CORRELATION LAYER
# =========================
def build_subtype_correlations(donor_matrix: pd.DataFrame, features: list[str], feature_family_map: dict[str, str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if not SCIPY_AVAILABLE:
        return ensure_columns(pd.DataFrame(rows), CORRELATION_COLS)

    subtype_cols = subtype_fraction_columns(donor_matrix, highconf_only=False)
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
                "feature_name": feat,
                "feature_family": feature_family_map.get(feat, "NA"),
                "subtype": subtype_col.replace("tx_subtype_frac__", ""),
                "rho": float(rho) if pd.notna(rho) else np.nan,
                "pvalue": float(pval) if pd.notna(pval) else np.nan,
                "direction": direction_label(rho),
                "n_donors": int(len(tmp)),
                "analysis_family": "spearman_feature_vs_subtype",
            })

    out = ensure_columns(pd.DataFrame(rows), CORRELATION_COLS)
    if not out.empty:
        mask = pd.to_numeric(out["pvalue"], errors="coerce").notna()
        out.loc[mask, "fdr_bh"] = benjamini_hochberg(pd.to_numeric(out.loc[mask, "pvalue"], errors="coerce"))
    return out


# =========================
# SUBTYPE-ADJUSTED AGE MODELS
# =========================
def fit_subtype_adjusted_models(
    donor_matrix: pd.DataFrame,
    features: list[str],
    feature_family_map: dict[str, str],
    include_country: bool = False,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    base_df = donor_matrix.copy()
    if "bridge_has_tx_subtype_profile" in base_df.columns:
        base_df = base_df[base_df["bridge_has_tx_subtype_profile"].fillna(False)].copy()

    subtype_covs, subtype_ref = choose_subtype_covariates(base_df)

    for feat in features:
        for lens in ["binary_age_group2", "continuous_age_years"]:
            age_term, term_key = get_age_term(lens)
            covs = choose_covariates(base_df, include_country=include_country, exclude={"age_group2"} if lens == "binary_age_group2" else set())
            rhs_base = safe_formula_rhs(age_term, covs)
            rhs_adj = safe_formula_rhs(age_term, covs, subtype_covs)

            fit_base = fit_robust_ols(base_df, feat, rhs_base)
            fit_adj = fit_robust_ols(base_df, feat, rhs_adj) if subtype_covs else {"model_status": "no_subtype_covariates"}

            base_coef = pd.to_numeric(fit_base.get("params", {}).get(term_key, np.nan), errors="coerce")
            adj_coef = pd.to_numeric(fit_adj.get("params", {}).get(term_key, np.nan), errors="coerce")
            atten_pct = attenuation_pct(base_coef, adj_coef)
            dir_consistent = bool(np.sign(base_coef) == np.sign(adj_coef)) if pd.notna(base_coef) and pd.notna(adj_coef) else pd.NA

            rows.append({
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
                "model_status": fit_base.get("model_status", "NA") if fit_base.get("model_status", "NA") != "ok" else fit_adj.get("model_status", "ok"),
                "base_formula": fit_base.get("formula", ""),
                "adjusted_formula": fit_adj.get("formula", ""),
            })

    out = ensure_columns(pd.DataFrame(rows), ADJUSTED_MODEL_COLS)

    for lens in ["binary_age_group2", "continuous_age_years"]:
        mask1 = out["age_lens"].astype("string").eq(lens) & pd.to_numeric(out["base_pvalue"], errors="coerce").notna()
        mask2 = out["age_lens"].astype("string").eq(lens) & pd.to_numeric(out["adjusted_pvalue"], errors="coerce").notna()
        out.loc[mask1, "base_fdr_bh"] = benjamini_hochberg(pd.to_numeric(out.loc[mask1, "base_pvalue"], errors="coerce"))
        out.loc[mask2, "adjusted_fdr_bh"] = benjamini_hochberg(pd.to_numeric(out.loc[mask2, "adjusted_pvalue"], errors="coerce"))

    out["adjustment_label"] = [
        adjustment_label(bf, af, ap, dc)
        for bf, af, ap, dc in zip(
            pd.to_numeric(out["base_fdr_bh"], errors="coerce"),
            pd.to_numeric(out["adjusted_fdr_bh"], errors="coerce"),
            pd.to_numeric(out["attenuation_pct_abs"], errors="coerce"),
            out["direction_consistent"],
        )
    ]
    return out


# =========================
# WITHIN-SUBTYPE LAYER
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


def fit_within_subtype_models(within_metrics: pd.DataFrame, include_country: bool = False) -> pd.DataFrame:
    if within_metrics is None or within_metrics.empty:
        return ensure_columns(pd.DataFrame(), WITHIN_SUBTYPE_MODEL_COLS)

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
                covs = choose_covariates(sub, include_country=include_country, exclude={"age_group2"} if lens == "binary_age_group2" else set())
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

    out = ensure_columns(pd.DataFrame(rows), WITHIN_SUBTYPE_MODEL_COLS)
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
# EVIDENCE SYNTHESIS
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


def build_bridge_evidence(correlations: pd.DataFrame, adjusted_models: pd.DataFrame, within_models: pd.DataFrame) -> pd.DataFrame:
    rows = []
    corr_best = pd.DataFrame()
    if correlations is not None and not correlations.empty:
        corr = correlations.copy()
        corr["abs_rho"] = pd.to_numeric(corr["rho"], errors="coerce").abs()
        corr = corr.sort_values(["feature_name", "abs_rho"], ascending=[True, False])
        corr_best = corr.drop_duplicates("feature_name").copy()

    for _, row in adjusted_models.iterrows():
        feat = str(row["feature_name"])
        corr_row = corr_best[corr_best["feature_name"].astype(str) == feat].head(1)
        if corr_row.empty:
            top_subtype, top_rho, top_corr_fdr = pd.NA, np.nan, np.nan
        else:
            top_subtype = corr_row.iloc[0]["subtype"]
            top_rho = corr_row.iloc[0]["rho"]
            top_corr_fdr = corr_row.iloc[0]["fdr_bh"]

        rows.append({
            "feature_name": feat,
            "feature_family": row.get("feature_family", "NA"),
            "age_lens": row.get("age_lens", "NA"),
            "adjustment_label": row.get("adjustment_label", "NA"),
            "top_correlated_subtype": top_subtype,
            "top_correlation_rho": top_rho,
            "top_correlation_fdr_bh": top_corr_fdr,
            "within_subtype_support_label": within_subtype_support_label(str(row.get("feature_family", "NA")), str(row.get("age_lens", "NA")), within_models),
        })

    return ensure_columns(pd.DataFrame(rows), EVIDENCE_COLS)


# =========================
# FIGURES
# =========================
def make_correlation_heatmap(correlations: pd.DataFrame, out_dir: Path) -> None:
    if correlations is None or correlations.empty:
        return
    top = correlations.copy()
    top["abs_rho"] = pd.to_numeric(top["rho"], errors="coerce").abs()
    top = top.sort_values("abs_rho", ascending=False)
    top_feats = top["feature_name"].dropna().astype(str).drop_duplicates().head(20).tolist()
    if not top_feats:
        return
    mat = (
        top[top["feature_name"].astype(str).isin(top_feats)]
        .pivot_table(index="feature_name", columns="subtype", values="rho", aggfunc="mean")
        .reindex(top_feats)
    )
    if mat.empty:
        return
    plt.figure(figsize=(8, max(4, 0.35 * len(mat))))
    plt.imshow(mat.fillna(0.0).to_numpy(), aspect="auto")
    plt.xticks(range(len(mat.columns)), mat.columns, rotation=45, ha="right")
    plt.yticks(range(len(mat.index)), mat.index)
    plt.colorbar(label="Spearman rho")
    plt.title("Subtype–repertoire correlation heatmap")
    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_dir / "tx_bcr_subtype_correlation_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close()


def make_adjustment_label_counts(adjusted_models: pd.DataFrame, out_dir: Path) -> None:
    if adjusted_models is None or adjusted_models.empty or "adjustment_label" not in adjusted_models.columns:
        return
    counts = adjusted_models["adjustment_label"].astype("string").value_counts(dropna=False)
    if counts.empty:
        return
    plt.figure(figsize=(8, 4))
    counts.plot(kind="bar")
    plt.ylabel("Number of feature-lens tests")
    plt.xlabel("Adjustment label")
    plt.title("Subtype-adjustment label counts")
    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_dir / "tx_bcr_adjustment_label_counts.png", dpi=300, bbox_inches="tight")
    plt.close()


def make_top_attenuated_features(adjusted_models: pd.DataFrame, out_dir: Path) -> None:
    if adjusted_models is None or adjusted_models.empty:
        return
    top = adjusted_models.copy()
    top["attenuation_pct_abs"] = pd.to_numeric(top["attenuation_pct_abs"], errors="coerce")
    top = top.sort_values("attenuation_pct_abs", ascending=False)
    top = top[top["attenuation_pct_abs"].notna()].head(20)
    if top.empty:
        return
    labels = [f"{f}\n({a})" for f, a in zip(top["feature_name"].astype(str), top["age_lens"].astype(str))]
    plt.figure(figsize=(10, max(4, 0.35 * len(top))))
    plt.barh(labels, top["attenuation_pct_abs"])
    plt.xlabel("Absolute attenuation (%)")
    plt.ylabel("Feature (age lens)")
    plt.title("Top attenuated bridge features")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_dir / "tx_bcr_top_attenuated_features.png", dpi=300, bbox_inches="tight")
    plt.close()


# =========================
# CLI / MAIN
# =========================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Script 23: transcriptome–BCR integration models")
    parser.add_argument("--in-dir", type=Path, default=DEFAULT_IN_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--include-country-in-model", action="store_true")
    parser.add_argument("--make-figures", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging()

    logging.info("Starting Script 23: transcriptome–BCR integration models")
    logging.info("Input directory: %s", args.in_dir)
    logging.info("Output directory: %s", args.out_dir)

    donor_matrix = load_any_table(args.in_dir / "tx_bcr_bridge_donor_matrix")
    cell_matrix = load_any_table(args.in_dir / "tx_bcr_bridge_cell_matrix")
    feature_manifest = load_any_table(args.in_dir / "tx_bcr_bridge_feature_manifest")

    donor_matrix = set_orders(donor_matrix)
    cell_matrix = set_orders(cell_matrix)

    if "donor_id" in donor_matrix.columns:
        donor_matrix["donor_id"] = normalize_string_series(donor_matrix["donor_id"])
    if "donor_id" in cell_matrix.columns:
        cell_matrix["donor_id"] = normalize_string_series(cell_matrix["donor_id"])

    features, feature_family_map = choose_selected_features(donor_matrix, feature_manifest)
    logging.info("Selected bridge features for modeling: %d", len(features))

    correlations = build_subtype_correlations(donor_matrix, features, feature_family_map)
    adjusted_models = fit_subtype_adjusted_models(
        donor_matrix=donor_matrix,
        features=features,
        feature_family_map=feature_family_map,
        include_country=args.include_country_in_model,
    )
    within_metrics = build_within_subtype_donor_metrics(cell_matrix)
    within_models = fit_within_subtype_models(within_metrics, include_country=args.include_country_in_model)
    bridge_evidence = build_bridge_evidence(correlations, adjusted_models, within_models)

    save_table(correlations, args.out_dir / "tx_bcr_subtype_correlation")
    save_table(adjusted_models, args.out_dir / "tx_bcr_subtype_adjusted_models")
    save_table(within_metrics, args.out_dir / "tx_bcr_within_subtype_donor_metrics")
    save_table(within_models, args.out_dir / "tx_bcr_within_subtype_models")
    save_table(bridge_evidence, args.out_dir / "tx_bcr_bridge_evidence")

    summary = {
        "n_bridge_donors": int(donor_matrix["donor_id"].nunique()) if "donor_id" in donor_matrix.columns else 0,
        "n_bridge_cells": int(len(cell_matrix)),
        "n_selected_features": int(len(features)),
        "n_correlation_rows": int(len(correlations)),
        "n_adjusted_model_rows": int(len(adjusted_models)),
        "n_within_subtype_metric_rows": int(len(within_metrics)),
        "n_within_subtype_model_rows": int(len(within_models)),
        "n_bridge_evidence_rows": int(len(bridge_evidence)),
        "n_adjustment_labels_significant_base": int(pd.to_numeric(adjusted_models.get("base_fdr_bh", pd.Series(dtype=float)), errors="coerce").lt(0.05).sum()) if not adjusted_models.empty else 0,
        "n_adjustment_labels_significant_adjusted": int(pd.to_numeric(adjusted_models.get("adjusted_fdr_bh", pd.Series(dtype=float)), errors="coerce").lt(0.05).sum()) if not adjusted_models.empty else 0,
    }
    write_json(summary, args.out_dir / "tx_bcr_model_summary.json")

    if args.make_figures:
        fig_dir = args.out_dir / "figures"
        make_correlation_heatmap(correlations, fig_dir)
        make_adjustment_label_counts(adjusted_models, fig_dir)
        make_top_attenuated_features(adjusted_models, fig_dir)

    logging.info("Finished Script 23.")
    logging.info("Subtype-correlation rows: %s", f"{len(correlations):,}")
    logging.info("Subtype-adjusted model rows: %s", f"{len(adjusted_models):,}")
    logging.info("Within-subtype model rows: %s", f"{len(within_models):,}")


if __name__ == "__main__":
    main()