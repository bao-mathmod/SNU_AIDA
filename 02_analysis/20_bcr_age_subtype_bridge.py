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


DEFAULT_IN_DIR = Path("/mnt/18T/chibao/atlas/data/08_phase2_bcell_aim3_bcr_age_repertoire")
DEFAULT_AUDIT_DIR = DEFAULT_IN_DIR / "audit"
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

ADJUSTED_MODEL_COLS = [
    "feature_name","feature_family","age_lens","base_coef","base_se","base_pvalue","base_fdr_bh",
    "adjusted_coef","adjusted_se","adjusted_pvalue","adjusted_fdr_bh","coef_ratio_adjusted_over_base",
    "attenuation_pct_abs","direction_consistent","subtype_covariates_used","subtype_reference_omitted",
    "n_donors","base_r2","adjusted_r2","adjustment_label","model_status",
]

WITHIN_SUBTYPE_MODEL_COLS = [
    "subtype","endpoint","age_lens","coef","se","pvalue","fdr_bh","direction","n_donors",
    "median_cells_per_donor","formula","model_status","r2",
]

CORRELATION_COLS = [
    "feature_name","feature_family","subtype","rho","pvalue","fdr_bh","direction","n_donors","analysis_family",
]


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


def normalize_string_series(s: pd.Series) -> pd.Series:
    return s.astype("string").str.strip()


def ensure_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    numeric_like = {
        "base_coef","base_se","base_pvalue","base_fdr_bh","adjusted_coef","adjusted_se",
        "adjusted_pvalue","adjusted_fdr_bh","coef_ratio_adjusted_over_base","attenuation_pct_abs",
        "n_donors","base_r2","adjusted_r2","coef","se","pvalue","fdr_bh","r2","rho","median_cells_per_donor",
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
    if x > 0:
        return "higher"
    if x < 0:
        return "lower"
    return "no_change"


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


def safe_formula_rhs(age_term: str, covariates: list[str], subtype_covariates: list[str] | None = None) -> str:
    pieces = [age_term] + covariates
    if subtype_covariates:
        pieces += subtype_covariates
    return " + ".join([x for x in pieces if x])


def fit_robust_ols(df: pd.DataFrame, y_col: str, rhs: str) -> dict[str, Any]:
    if not STATSMODELS_AVAILABLE:
        return {"model_status": "missing_statsmodels"}
    tmp = df[df[y_col].notna()].copy()
    if len(tmp) < MIN_DONORS_FOR_MODEL:
        return {"model_status": "insufficient_donors"}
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
        return {"model_status": f"model_failed:{type(e).__name__}"}


def get_age_term(lens: str) -> tuple[str, str]:
    if lens == "binary_age_group2":
        return "C(age_group2)", "C(age_group2)[T.old_50plus]"
    if lens == "continuous_age_years":
        return "age_years", "age_years"
    raise ValueError(f"Unsupported lens: {lens}")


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
    if pd.notna(adj_fdr) and float(adj_fdr) < 0.05 and direction_consistent:
        if pd.notna(atten_pct) and atten_pct >= 30:
            return "persists_but_attenuated"
        return "persists_after_subtype_adjustment"
    if pd.notna(atten_pct) and atten_pct >= 30:
        return "attenuated_after_subtype_adjustment"
    return "uncertain_after_subtype_adjustment"


def parse_heavy_isotype(raw: Any) -> str | None:
    if pd.isna(raw):
        return None
    s = str(raw).upper()
    hits = [token for token in ["IGHM", "IGHD", "IGHA", "IGHG", "IGHE"] if token in s]
    if not hits:
        return None
    if "IGHA" in hits:
        return "IGHA"
    if "IGHG" in hits:
        return "IGHG"
    if "IGHE" in hits:
        return "IGHE"
    if "IGHD" in hits and "IGHM" not in hits:
        return "IGHD"
    if "IGHM" in hits:
        return "IGHM"
    return hits[0]


def parse_light_locus(raw_v: Any, raw_c: Any = None) -> str | None:
    text = " ".join([str(x) for x in [raw_v, raw_c] if pd.notna(x)]).upper()
    if "IGK" in text:
        return "IGK"
    if "IGL" in text:
        return "IGL"
    return None


def resolve_subtype_column(df: pd.DataFrame) -> str:
    for col in ["author_cell_type", "subtype", "locked_b_subtype", "b_cell_subtype", "cell_subtype"]:
        if col in df.columns:
            return col
    raise KeyError("Could not resolve B-cell subtype column in cell feature table.")


def resolve_heavy_c_column(df: pd.DataFrame) -> str | None:
    for col in ["heavy_c_call", "BCR_VDJ_C_call", "heavy_c_gene"]:
        if col in df.columns:
            return col
    return None


def resolve_light_v_column(df: pd.DataFrame) -> str | None:
    for col in ["light_v_call", "BCR_VJ_V_call", "light_v_gene"]:
        if col in df.columns:
            return col
    return None


def resolve_light_c_column(df: pd.DataFrame) -> str | None:
    for col in ["light_c_call", "BCR_VJ_C_call", "light_c_gene"]:
        if col in df.columns:
            return col
    return None


def build_subtype_bridge_matrix(donor_feature_matrix: pd.DataFrame, donor_subtype_coverage: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    coverage = donor_subtype_coverage.copy()
    for col in ["donor_id", "subtype"]:
        if col in coverage.columns:
            coverage[col] = normalize_string_series(coverage[col])

    frac_col = next((c for c in [
        "subtype_frac_within_repertoire_primary",
        "subtype_frac_within_repertoire",
        "subtype_fraction",
        "fraction",
    ] if c in coverage.columns), None)
    if frac_col is None:
        raise KeyError("Could not resolve subtype fraction column in donor subtype coverage table.")

    subtype_wide = (
        coverage.groupby(["donor_id", "subtype"], observed=False)[frac_col]
        .mean()
        .reset_index()
        .pivot_table(index="donor_id", columns="subtype", values=frac_col, aggfunc="mean", fill_value=0.0)
        .reset_index()
    )
    subtype_cols = []
    for subtype in [x for x in ALL_SUBTYPE_ORDER if x in subtype_wide.columns]:
        new_col = f"subtype_frac__{subtype}"
        subtype_wide[new_col] = pd.to_numeric(subtype_wide[subtype], errors="coerce").fillna(0.0)
        subtype_cols.append(new_col)
    subtype_wide = subtype_wide[["donor_id"] + subtype_cols].copy()

    out = donor_feature_matrix.copy()
    out["donor_id"] = normalize_string_series(out["donor_id"])

    # Script 17 may already have subtype_frac__* columns in the donor feature matrix.
    # Drop them before merging to avoid pandas suffixing them to _x/_y and making the
    # unsuffixed names unavailable downstream.
    existing_subtype_cols = [c for c in out.columns if str(c).startswith("subtype_frac__")]
    if existing_subtype_cols:
        out = out.drop(columns=existing_subtype_cols, errors="ignore")

    out = out.merge(subtype_wide, on="donor_id", how="left", validate="one_to_one")
    for col in subtype_cols:
        if col not in out.columns:
            out[col] = 0.0
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
    return out, subtype_cols


def choose_bridge_features(donor_feature_matrix: pd.DataFrame, feature_registry: pd.DataFrame | None, primary_evidence: pd.DataFrame | None, stability: pd.DataFrame | None) -> list[str]:
    numeric_cols = donor_feature_matrix.select_dtypes(include=["number"]).columns.tolist()
    exclude = {"age_years", "total_cells_all", "total_b_cells", "total_b_cells_fine_locked", "scenario_include_repertoire"}
    exclude |= {c for c in donor_feature_matrix.columns if c.startswith("subtype_frac__")}
    candidates = [c for c in numeric_cols if c not in exclude]

    selected: list[str] = []

    if primary_evidence is not None and not primary_evidence.empty and "feature_name" in primary_evidence.columns:
        selected.extend([x for x in primary_evidence["feature_name"].dropna().astype(str).tolist() if x in candidates])

    if stability is not None and not stability.empty and "feature_name" in stability.columns and "stability_label" in stability.columns:
        stable = stability[stability["stability_label"].astype("string").isin([
            "stable_support", "stable_consensus", "supported_in_sensitivity", "consistent"
        ])].copy()
        selected.extend([x for x in stable["feature_name"].dropna().astype(str).tolist() if x in candidates])

    if feature_registry is not None and not feature_registry.empty:
        for name_col in ["feature_name", "name"]:
            if name_col in feature_registry.columns and "feature_family" in feature_registry.columns:
                keep_families = {"clone_bridge", "isotype_scalar", "light_chain_balance", "heavy_usage_scalar"}
                reg = feature_registry[feature_registry["feature_family"].astype("string").isin(keep_families)].copy()
                selected.extend([x for x in reg[name_col].dropna().astype(str).tolist() if x in candidates])
                break

    if not selected:
        selected = [c for c in candidates if c.startswith(("clone_bridge_", "isotype_", "light_chain_", "kappa_", "lambda_"))]

    seen = set()
    ordered = []
    for x in selected:
        if x not in seen:
            seen.add(x)
            ordered.append(x)

    return ordered if ordered else candidates


def build_feature_family_map(features: list[str], feature_registry: pd.DataFrame | None) -> dict[str, str]:
    fam: dict[str, str] = {}
    if feature_registry is not None and not feature_registry.empty:
        name_col = "feature_name" if "feature_name" in feature_registry.columns else ("name" if "name" in feature_registry.columns else None)
        if name_col and "feature_family" in feature_registry.columns:
            sub = feature_registry[[name_col, "feature_family"]].dropna().copy()
            for _, r in sub.iterrows():
                fam[str(r[name_col])] = str(r["feature_family"])

    for feat in features:
        if feat not in fam:
            if feat.startswith("clone_bridge_"):
                fam[feat] = "clone_bridge"
            elif feat.startswith("isotype_"):
                fam[feat] = "isotype_scalar"
            elif "kappa" in feat.lower() or "lambda" in feat.lower():
                fam[feat] = "light_chain_balance"
            else:
                fam[feat] = "other_numeric"
    return fam


def build_subtype_correlations(bridge_df: pd.DataFrame, bridge_features: list[str], subtype_cols: list[str], feature_family_map: dict[str, str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if not SCIPY_AVAILABLE:
        return ensure_columns(pd.DataFrame(rows), CORRELATION_COLS)

    for feat in bridge_features:
        for subtype_col in subtype_cols:
            tmp = bridge_df[["donor_id", feat, subtype_col]].copy()
            tmp[feat] = pd.to_numeric(tmp[feat], errors="coerce")
            tmp[subtype_col] = pd.to_numeric(tmp[subtype_col], errors="coerce")
            tmp = tmp.dropna()
            if len(tmp) < MIN_DONORS_FOR_CORRELATION:
                rows.append({
                    "feature_name": feat,
                    "feature_family": feature_family_map.get(feat, "NA"),
                    "subtype": subtype_col.replace("subtype_frac__", ""),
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
                "subtype": subtype_col.replace("subtype_frac__", ""),
                "rho": float(rho) if pd.notna(rho) else np.nan,
                "pvalue": float(pval) if pd.notna(pval) else np.nan,
                "direction": direction_label(rho),
                "n_donors": int(len(tmp)),
                "analysis_family": "spearman_feature_vs_subtype",
            })

    out = ensure_columns(pd.DataFrame(rows), CORRELATION_COLS)
    for subtype in out["subtype"].dropna().astype(str).unique().tolist():
        mask = out["subtype"].astype("string").eq(subtype) & pd.to_numeric(out["pvalue"], errors="coerce").notna()
        out.loc[mask, "fdr_bh"] = benjamini_hochberg(pd.to_numeric(out.loc[mask, "pvalue"], errors="coerce"))
    return out


def fit_subtype_adjusted_models(bridge_df: pd.DataFrame, bridge_features: list[str], feature_family_map: dict[str, str], include_country: bool = False) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    available_hc = [f"subtype_frac__{x}" for x in HIGHCONF_SUBTYPE_ORDER if f"subtype_frac__{x}" in bridge_df.columns]
    if available_hc and "subtype_frac__naive_B" in available_hc:
        omitted = "subtype_frac__naive_B"
        subtype_covars = [x for x in available_hc if x != omitted]
    elif available_hc:
        omitted = available_hc[0]
        subtype_covars = available_hc[1:]
    else:
        omitted = None
        subtype_covars = []

    for feat in bridge_features:
        bridge_df[feat] = pd.to_numeric(bridge_df[feat], errors="coerce")
        if bridge_df[feat].notna().sum() < MIN_DONORS_FOR_MODEL:
            for lens in ["binary_age_group2", "continuous_age_years"]:
                rows.append({
                    "feature_name": feat,
                    "feature_family": feature_family_map.get(feat, "NA"),
                    "age_lens": lens,
                    "subtype_covariates_used": ";".join([x.replace("subtype_frac__", "") for x in subtype_covars]),
                    "subtype_reference_omitted": omitted.replace("subtype_frac__", "") if omitted else "NA",
                    "model_status": "insufficient_feature_donors",
                })
            continue

        for lens in ["binary_age_group2", "continuous_age_years"]:
            age_term, term_key = get_age_term(lens)
            covs = choose_covariates(bridge_df, include_country=include_country, exclude={"age_group2"} if lens == "binary_age_group2" else set())
            base_rhs = safe_formula_rhs(age_term, covs)
            adj_rhs = safe_formula_rhs(age_term, covs, subtype_covariates=subtype_covars)

            base = fit_robust_ols(bridge_df, feat, base_rhs)
            adj = fit_robust_ols(bridge_df, feat, adj_rhs) if subtype_covars else {"model_status": "no_subtype_covariates"}

            base_coef = pd.to_numeric(base.get("params", {}).get(term_key, np.nan), errors="coerce")
            adj_coef = pd.to_numeric(adj.get("params", {}).get(term_key, np.nan), errors="coerce")

            rows.append({
                "feature_name": feat,
                "feature_family": feature_family_map.get(feat, "NA"),
                "age_lens": lens,
                "base_coef": base_coef,
                "base_se": pd.to_numeric(base.get("bse", {}).get(term_key, np.nan), errors="coerce"),
                "base_pvalue": pd.to_numeric(base.get("pvalues", {}).get(term_key, np.nan), errors="coerce"),
                "adjusted_coef": adj_coef,
                "adjusted_se": pd.to_numeric(adj.get("bse", {}).get(term_key, np.nan), errors="coerce"),
                "adjusted_pvalue": pd.to_numeric(adj.get("pvalues", {}).get(term_key, np.nan), errors="coerce"),
                "coef_ratio_adjusted_over_base": float(adj_coef) / float(base_coef) if pd.notna(base_coef) and float(base_coef) != 0.0 and pd.notna(adj_coef) else np.nan,
                "attenuation_pct_abs": attenuation_pct(base_coef, adj_coef),
                "direction_consistent": bool(np.sign(base_coef) == np.sign(adj_coef)) if pd.notna(base_coef) and pd.notna(adj_coef) else pd.NA,
                "subtype_covariates_used": ";".join([x.replace("subtype_frac__", "") for x in subtype_covars]),
                "subtype_reference_omitted": omitted.replace("subtype_frac__", "") if omitted else "NA",
                "n_donors": int(base.get("n_donors", np.nan)) if str(base.get("n_donors", "")).strip() != "" else np.nan,
                "base_r2": pd.to_numeric(base.get("r2", np.nan), errors="coerce"),
                "adjusted_r2": pd.to_numeric(adj.get("r2", np.nan), errors="coerce"),
                "model_status": base.get("model_status", "NA") if base.get("model_status") != "ok" else adj.get("model_status", "ok"),
            })

    out = ensure_columns(pd.DataFrame(rows), ADJUSTED_MODEL_COLS)
    for lens in ["binary_age_group2", "continuous_age_years"]:
        mask = out["age_lens"].astype("string").eq(lens) & pd.to_numeric(out["base_pvalue"], errors="coerce").notna()
        out.loc[mask, "base_fdr_bh"] = benjamini_hochberg(pd.to_numeric(out.loc[mask, "base_pvalue"], errors="coerce"))
        mask2 = out["age_lens"].astype("string").eq(lens) & pd.to_numeric(out["adjusted_pvalue"], errors="coerce").notna()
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


def build_within_subtype_donor_metrics(cell_feature_table: pd.DataFrame) -> pd.DataFrame:
    cells = cell_feature_table.copy()
    subtype_col = resolve_subtype_column(cells)
    heavy_c_col = resolve_heavy_c_column(cells)
    light_v_col = resolve_light_v_column(cells)
    light_c_col = resolve_light_c_column(cells)

    cells["donor_id"] = normalize_string_series(cells["donor_id"])
    cells[subtype_col] = normalize_string_series(cells[subtype_col])

    cells["_isotype_simple"] = cells[heavy_c_col].map(parse_heavy_isotype) if heavy_c_col else pd.Series([None] * len(cells), index=cells.index, dtype="object")
    cells["_light_locus"] = [
        parse_light_locus(v, c if light_c_col is not None else None)
        for v, c in zip(
            cells[light_v_col] if light_v_col is not None else pd.Series([pd.NA] * len(cells), index=cells.index),
            cells[light_c_col] if light_c_col is not None else pd.Series([pd.NA] * len(cells), index=cells.index),
        )
    ]

    cells["_is_switched"] = cells["_isotype_simple"].isin(["IGHA", "IGHG", "IGHE"])
    cells["_is_unswitched"] = cells["_isotype_simple"].isin(["IGHM", "IGHD"])

    agg_rows = []
    for subtype in HIGHCONF_SUBTYPE_ORDER:
        sub = cells[cells[subtype_col].astype("string") == subtype].copy()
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
            igk_count=("_light_locus", lambda x: int((pd.Series(x).astype("string") == "IGK").sum())),
            igl_count=("_light_locus", lambda x: int((pd.Series(x).astype("string") == "IGL").sum())),
        ).reset_index()

        donor_metrics = donor_metrics[donor_metrics["n_cells"] >= MIN_CELLS_PER_DONOR_WITHIN_SUBTYPE].copy()
        if donor_metrics.empty:
            continue

        d = pd.to_numeric(donor_metrics["n_cells"], errors="coerce")
        for num, denom_name in [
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
            donor_metrics[denom_name] = (pd.to_numeric(donor_metrics[num], errors="coerce") + SMOOTHING_COUNT) / (d + 1.0)

        donor_metrics["subtype"] = subtype
        agg_rows.append(donor_metrics)

    return pd.concat(agg_rows, axis=0, ignore_index=True) if agg_rows else pd.DataFrame()


def fit_within_subtype_models(within_subtype_metrics: pd.DataFrame, include_country: bool = False) -> pd.DataFrame:
    if within_subtype_metrics is None or within_subtype_metrics.empty:
        return ensure_columns(pd.DataFrame(), WITHIN_SUBTYPE_MODEL_COLS)

    endpoints = [
        "switched_fraction", "unswitched_fraction", "IGHM_fraction", "IGHD_fraction",
        "IGHA_fraction", "IGHG_fraction", "IGK_fraction", "IGL_fraction",
    ]

    rows = []
    for subtype in HIGHCONF_SUBTYPE_ORDER:
        sub = within_subtype_metrics[within_subtype_metrics["subtype"].astype("string") == subtype].copy()
        if sub["donor_id"].nunique() < MIN_DONORS_PER_WITHIN_SUBTYPE_MODEL:
            for endpoint in endpoints:
                for lens in ["binary_age_group2", "continuous_age_years"]:
                    rows.append({
                        "subtype": subtype, "endpoint": endpoint, "age_lens": lens,
                        "model_status": "insufficient_donors", "n_donors": int(sub["donor_id"].nunique()),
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

        subtype_support = "NA"
        if within_models is not None and not within_models.empty:
            sub_support = within_models[
                (within_models["age_lens"].astype("string") == str(row["age_lens"]))
                & pd.to_numeric(within_models["fdr_bh"], errors="coerce").lt(0.05)
            ]
            subtype_support = "within_subtype_signal_present" if len(sub_support) > 0 else "no_within_subtype_signal_detected"

        rows.append({
            "feature_name": feat,
            "feature_family": row.get("feature_family", "NA"),
            "age_lens": row.get("age_lens", "NA"),
            "adjustment_label": row.get("adjustment_label", "NA"),
            "top_correlated_subtype": top_subtype,
            "top_correlation_rho": top_rho,
            "top_correlation_fdr_bh": top_corr_fdr,
            "subtype_support_label": subtype_support,
        })

    return pd.DataFrame(rows)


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
    plt.figure(figsize=(max(8, len(mat.columns) * 1.2), max(6, len(mat.index) * 0.35)))
    plt.imshow(mat.fillna(0.0).to_numpy(), aspect="auto")
    plt.xticks(range(len(mat.columns)), mat.columns.tolist(), rotation=45, ha="right")
    plt.yticks(range(len(mat.index)), mat.index.tolist())
    plt.colorbar(label="Spearman rho")
    plt.title("Subtype–repertoire feature correlations")
    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_dir / "bridge_subtype_correlation_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close()


def make_adjustment_label_counts(adjusted: pd.DataFrame, out_dir: Path) -> None:
    if adjusted is None or adjusted.empty:
        return
    counts = adjusted["adjustment_label"].astype("string").value_counts(dropna=False)
    if counts.empty:
        return
    plt.figure(figsize=(8, 4.5))
    plt.bar(range(len(counts)), counts.to_numpy())
    plt.xticks(range(len(counts)), counts.index.tolist(), rotation=45, ha="right")
    plt.ylabel("Feature-lens rows")
    plt.title("Subtype-adjustment outcome labels")
    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_dir / "bridge_adjustment_label_counts.png", dpi=300, bbox_inches="tight")
    plt.close()


def make_top_attenuated_features(adjusted: pd.DataFrame, out_dir: Path) -> None:
    if adjusted is None or adjusted.empty:
        return
    tmp = adjusted.copy()
    tmp["attenuation_pct_abs"] = pd.to_numeric(tmp["attenuation_pct_abs"], errors="coerce")
    tmp = tmp[tmp["attenuation_pct_abs"].notna()].sort_values("attenuation_pct_abs", ascending=False).head(15)
    if tmp.empty:
        return
    labels = [f"{a} | {b}" for a, b in zip(tmp["feature_name"].astype(str), tmp["age_lens"].astype(str))]
    plt.figure(figsize=(10, max(5, len(tmp) * 0.35)))
    plt.barh(range(len(tmp)), tmp["attenuation_pct_abs"].to_numpy())
    plt.yticks(range(len(tmp)), labels)
    plt.gca().invert_yaxis()
    plt.xlabel("Attenuation of age coefficient (%)")
    plt.title("Top attenuated repertoire features after subtype adjustment")
    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_dir / "bridge_top_attenuated_features.png", dpi=300, bbox_inches="tight")
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Script 20: subtype bridge for age-associated BCR repertoire analysis.")
    parser.add_argument("--in-dir", type=Path, default=DEFAULT_IN_DIR)
    parser.add_argument("--audit-dir", type=Path, default=DEFAULT_AUDIT_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--include-country-in-model", action="store_true")
    parser.add_argument("--make-figures", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging()

    logging.info("Starting Script 20: subtype bridge for age-associated BCR repertoire")
    logging.info("Input directory: %s", args.in_dir)
    logging.info("Audit directory: %s", args.audit_dir)
    logging.info("Output directory: %s", args.out_dir)

    donor_feature_matrix = load_any_table(args.in_dir / "bcr_age_donor_feature_matrix")
    cell_feature_table = load_any_table(args.in_dir / "bcr_age_cell_feature_table")
    donor_subtype_coverage = load_any_table(args.audit_dir / "bcr_age_donor_subtype_coverage")
    donor_master = load_any_table(args.audit_dir / "bcr_age_donor_master")

    feature_registry = None
    primary_evidence = None
    stability = None
    try:
        feature_registry = load_any_table(args.in_dir / "bcr_age_feature_registry")
    except Exception:
        pass
    try:
        primary_evidence = load_any_table(args.in_dir / "bcr_age_primary_evidence_summary")
    except Exception:
        pass
    try:
        stability = load_any_table(args.in_dir / "bcr_age_sensitivity_feature_stability")
    except Exception:
        pass

    logging.info("Loaded donor feature matrix: %s donors", f"{donor_feature_matrix['donor_id'].nunique():,}" if "donor_id" in donor_feature_matrix.columns else f"{len(donor_feature_matrix):,}")
    logging.info("Loaded cell feature table: %s cells", f"{len(cell_feature_table):,}")
    logging.info("Loaded donor subtype coverage rows: %s", f"{len(donor_subtype_coverage):,}")

    bridge_df, subtype_cols = build_subtype_bridge_matrix(donor_feature_matrix, donor_subtype_coverage)

    keep_meta = [c for c in ["donor_id", "age_years", "age_group2", "age_group4", "sex", "self_reported_ethnicity", "Country"] if c in donor_master.columns]
    donor_meta = donor_master[keep_meta].drop_duplicates("donor_id").copy()
    if "donor_id" in donor_meta.columns:
        donor_meta["donor_id"] = normalize_string_series(donor_meta["donor_id"])
        for col in [c for c in keep_meta if c != "donor_id" and c in bridge_df.columns]:
            bridge_df[col] = bridge_df[col].where(bridge_df[col].notna(), bridge_df["donor_id"].map(donor_meta.set_index("donor_id")[col]))

    bridge_features = choose_bridge_features(donor_feature_matrix, feature_registry, primary_evidence, stability)
    family_map = build_feature_family_map(bridge_features, feature_registry)

    correlations = build_subtype_correlations(bridge_df, bridge_features, subtype_cols, family_map)
    adjusted_models = fit_subtype_adjusted_models(bridge_df, bridge_features, family_map, include_country=args.include_country_in_model)
    within_metrics = build_within_subtype_donor_metrics(cell_feature_table)
    within_models = fit_within_subtype_models(within_metrics, include_country=args.include_country_in_model)
    bridge_evidence = build_bridge_evidence(correlations, adjusted_models, within_models)

    save_table(bridge_df, args.out_dir / "bcr_age_subtype_bridge_matrix")
    save_table(correlations, args.out_dir / "bcr_age_subtype_correlation")
    save_table(adjusted_models, args.out_dir / "bcr_age_subtype_adjusted_models")
    save_table(within_metrics, args.out_dir / "bcr_age_within_subtype_donor_metrics")
    save_table(within_models, args.out_dir / "bcr_age_within_subtype_models")
    save_table(bridge_evidence, args.out_dir / "bcr_age_subtype_bridge_evidence")

    summary = {
        "n_bridge_donors": int(bridge_df["donor_id"].nunique()) if "donor_id" in bridge_df.columns else int(len(bridge_df)),
        "n_bridge_features": int(len(bridge_features)),
        "n_subtype_fraction_columns": int(len(subtype_cols)),
        "n_correlation_rows": int(len(correlations)),
        "n_adjusted_model_rows": int(len(adjusted_models)),
        "n_within_subtype_donor_rows": int(len(within_metrics)),
        "n_within_subtype_model_rows": int(len(within_models)),
        "n_bridge_evidence_rows": int(len(bridge_evidence)),
        "subtype_covariates_available": [x.replace("subtype_frac__", "") for x in subtype_cols],
        "within_subtype_mode": "donor_level_isotype_bridge_mode",
    }
    write_json(summary, args.out_dir / "bcr_age_bridge_summary.json")

    if args.make_figures:
        fig_dir = args.out_dir / "figures"
        make_correlation_heatmap(correlations, fig_dir)
        make_adjustment_label_counts(adjusted_models, fig_dir)
        make_top_attenuated_features(adjusted_models, fig_dir)

    logging.info("Saved bridge matrix, subtype correlations, subtype-adjusted models, within-subtype metrics/models, evidence table, and summary JSON.")
    logging.info("Bridge rows: correlations=%s, adjusted_models=%s, within_models=%s", f"{len(correlations):,}", f"{len(adjusted_models):,}", f"{len(within_models):,}")


if __name__ == "__main__":
    main()