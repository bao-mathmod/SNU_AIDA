#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# =========================
# DEFAULT PATHS / CONFIG
# =========================
DEFAULT_BCR_IN_DIR = Path("/mnt/18T/chibao/atlas/data/08_phase2_bcell_aim3_bcr_age_repertoire")
DEFAULT_BCR_AUDIT_DIR = DEFAULT_BCR_IN_DIR / "audit"
DEFAULT_TX_HARDENED_DIR = Path("/mnt/18T/chibao/atlas/data/06_phase2_bcell_aim2_subtype_composition_hardened")
DEFAULT_TX_HIGHCONF_DIR = Path("/mnt/18T/chibao/atlas/data/06_phase2_bcell_aim2_subtype_composition_highconf")
DEFAULT_OUT_DIR = Path("/mnt/18T/chibao/atlas/data/09_phase2_bcell_aim4_tx_bcr_integration")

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

CORE_BRIDGE_FAMILIES = {
    "clone_bridge",
    "isotype_scalar",
    "light_chain_balance",
    "heavy_usage_scalar",
    "heavy_v_family",
    "heavy_j_gene",
    "light_v_family",
    "light_j_gene",
}
POSITIVE_STABILITY_LABELS = {
    "stable_consensus",
    "stable_support",
    "supported_in_sensitivity",
    "consistent",
}
POSITIVE_EVIDENCE_LABELS = {
    "robust_concordant",
    "supportive_single_lens",
}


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


def load_optional_table(path: Path) -> pd.DataFrame | None:
    try:
        return load_any_table(path)
    except Exception:
        return None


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


def set_orders(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "age_group2" in out.columns:
        out["age_group2"] = pd.Categorical(out["age_group2"], categories=AGE2_ORDER, ordered=True)
    if "age_group4" in out.columns:
        out["age_group4"] = pd.Categorical(out["age_group4"], categories=AGE4_ORDER, ordered=True)
    return out


def first_existing_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def safe_fraction(numer: pd.Series | np.ndarray | float | int, denom: pd.Series | np.ndarray | float | int) -> pd.Series:
    numer_s = pd.to_numeric(pd.Series(numer), errors="coerce")
    denom_s = pd.to_numeric(pd.Series(denom), errors="coerce")
    out = numer_s / denom_s.replace(0, np.nan)
    return out.where(denom_s > 0, np.nan)


def choose_cell_subtype_column(df: pd.DataFrame) -> str | None:
    return first_existing_column(df, [
        "author_cell_type",
        "subtype",
        "locked_b_subtype",
        "b_cell_subtype",
        "cell_subtype",
    ])


def choose_feature_name_col(df: pd.DataFrame) -> str | None:
    return first_existing_column(df, ["feature_name", "name"])


def choose_feature_family_col(df: pd.DataFrame) -> str | None:
    return first_existing_column(df, ["feature_family", "family"])


def infer_feature_family(feature_name: str) -> str:
    if feature_name.startswith("clone_bridge_"):
        return "clone_bridge"
    if feature_name.startswith("isotype_"):
        return "isotype_scalar"
    if feature_name.startswith("light_chain_") or "kappa" in feature_name.lower() or "lambda" in feature_name.lower():
        return "light_chain_balance"
    if feature_name.startswith("heavy_v_family_"):
        return "heavy_v_family"
    if feature_name.startswith("heavy_j_gene_"):
        return "heavy_j_gene"
    if feature_name.startswith("light_v_family_"):
        return "light_v_family"
    if feature_name.startswith("light_j_gene_"):
        return "light_j_gene"
    if feature_name.startswith("heavy_usage_"):
        return "heavy_usage_scalar"
    return "other_numeric"


def summarize_selection_reason(row: pd.Series) -> str:
    reasons: list[str] = []
    if bool(row.get("selected_from_primary_evidence", False)):
        reasons.append("primary_evidence")
    if bool(row.get("selected_from_stability", False)):
        reasons.append("stability")
    if bool(row.get("selected_from_core_family", False)):
        reasons.append("core_family")
    if not reasons:
        return "not_selected"
    return ";".join(reasons)


# =========================
# TRANSCRIPTOMIC SUBTYPE SOURCE RESOLUTION
# =========================
def resolve_subtype_source(args: argparse.Namespace) -> tuple[str, Path | None, str]:
    mode = args.subtype_source
    if mode == "v1_audit":
        return "v1_audit", args.bcr_audit_dir / "bcr_age_donor_subtype_coverage", "AIDAv1_audit_fallback"
    if mode == "v2_hardened":
        return "v2_hardened", args.tx_hardened_dir / "aim2h_backbone_hardened", "AIDAv2_hardened_backbone"
    if mode == "v2_highconf":
        return "v2_highconf", args.tx_highconf_dir / "aim2s_backbone_highconf", "AIDAv2_highconf_backbone"

    # auto mode
    auto_candidates = [
        ("v2_hardened", args.tx_hardened_dir / "aim2h_backbone_hardened", "AIDAv2_hardened_backbone"),
        ("v2_highconf", args.tx_highconf_dir / "aim2s_backbone_highconf", "AIDAv2_highconf_backbone"),
        ("v1_audit", args.bcr_audit_dir / "bcr_age_donor_subtype_coverage", "AIDAv1_audit_fallback"),
    ]
    for source_mode, source_path, source_label in auto_candidates:
        if load_optional_table(source_path) is not None:
            return source_mode, source_path, source_label
    return "none", None, "no_available_subtype_source"


def standardize_v1_subtype_long(df: pd.DataFrame, source_label: str) -> pd.DataFrame:
    out = df.copy()
    for col in [c for c in ["donor_id", "subtype", "sex", "self_reported_ethnicity", "Country"] if c in out.columns]:
        out[col] = normalize_string_series(out[col])

    frac_col = first_existing_column(out, ["subtype_frac_within_repertoire_primary", "subtype_fraction", "fraction"])
    count_col = first_existing_column(out, ["n_repertoire_primary_cells", "subtype_count", "n_cells"])
    denom_col = first_existing_column(out, ["n_repertoire_primary", "total_b_cells_fine_locked", "denominator_cells"])
    include_col = first_existing_column(out, ["aim3_v1_age_include_default", "phase1_include_default"])

    if frac_col is None:
        raise KeyError("Could not resolve subtype fraction column in AIDAv1 donor subtype coverage table.")

    keep_cols = [
        c for c in [
            "donor_id", "subtype", frac_col, count_col, denom_col,
            "age_years", "age_group2", "age_group4", "sex",
            "self_reported_ethnicity", "Country", include_col,
        ] if c is not None and c in out.columns
    ]
    out = out[keep_cols].copy()
    out = out.rename(columns={
        frac_col: "tx_subtype_fraction",
        count_col: "tx_subtype_count",
        denom_col: "tx_subtype_denominator",
        include_col: "tx_subtype_default_include",
    })
    if "tx_subtype_count" not in out.columns:
        out["tx_subtype_count"] = np.nan
    if "tx_subtype_denominator" not in out.columns:
        out["tx_subtype_denominator"] = np.nan
    if "tx_subtype_default_include" not in out.columns:
        out["tx_subtype_default_include"] = pd.NA
    out["tx_subtype_highconf"] = out["subtype"].astype("string").isin(HIGHCONF_SUBTYPE_ORDER)
    out["tx_subtype_source_mode"] = "v1_audit"
    out["tx_subtype_source_label"] = source_label
    return set_orders(out)


def standardize_v2_subtype_long(df: pd.DataFrame, source_mode: str, source_label: str) -> pd.DataFrame:
    out = df.copy()
    for col in [c for c in ["donor_id", "subtype", "sex", "self_reported_ethnicity", "Country"] if c in out.columns]:
        out[col] = normalize_string_series(out[col])

    frac_col = first_existing_column(out, [
        "frac_within_b_fine_locked",
        "frac_within_b_major",
        "fraction",
        "subtype_fraction",
    ])
    count_col = first_existing_column(out, ["subtype_count", "n_cells"])
    denom_col = first_existing_column(out, ["total_b_cells_fine_locked", "total_b_cells_major", "denominator_cells"])
    include_col = first_existing_column(out, ["eligible_within_b_main", "phase1_include_default"])

    if frac_col is None:
        raise KeyError("Could not resolve subtype fraction column in AIDAv2 subtype backbone.")

    keep_cols = [
        c for c in [
            "donor_id", "subtype", frac_col, count_col, denom_col,
            "age_years", "age_group2", "age_group4", "sex",
            "self_reported_ethnicity", "Country", include_col,
        ] if c is not None and c in out.columns
    ]
    out = out[keep_cols].copy()
    out = out.rename(columns={
        frac_col: "tx_subtype_fraction",
        count_col: "tx_subtype_count",
        denom_col: "tx_subtype_denominator",
        include_col: "tx_subtype_default_include",
    })
    if "tx_subtype_count" not in out.columns:
        out["tx_subtype_count"] = np.nan
    if "tx_subtype_denominator" not in out.columns:
        out["tx_subtype_denominator"] = np.nan
    if "tx_subtype_default_include" not in out.columns:
        out["tx_subtype_default_include"] = pd.NA
    out["tx_subtype_highconf"] = out["subtype"].astype("string").isin(HIGHCONF_SUBTYPE_ORDER)
    out["tx_subtype_source_mode"] = source_mode
    out["tx_subtype_source_label"] = source_label
    return set_orders(out)


def build_tx_subtype_long(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, Any]]:
    source_mode, source_path, source_label = resolve_subtype_source(args)
    if source_mode == "none" or source_path is None:
        empty = pd.DataFrame(columns=[
            "donor_id", "subtype", "tx_subtype_fraction", "tx_subtype_count",
            "tx_subtype_denominator", "tx_subtype_default_include", "tx_subtype_highconf",
            "tx_subtype_source_mode", "tx_subtype_source_label",
        ])
        return empty, {
            "source_mode": source_mode,
            "source_label": source_label,
            "source_path": None,
            "n_rows": 0,
        }

    src = load_any_table(source_path)
    if source_mode == "v1_audit":
        long_df = standardize_v1_subtype_long(src, source_label=source_label)
    else:
        long_df = standardize_v2_subtype_long(src, source_mode=source_mode, source_label=source_label)

    long_df = long_df[long_df["subtype"].astype("string").isin(ALL_SUBTYPE_ORDER)].copy()
    if long_df.empty:
        logging.warning("Chosen transcriptomic subtype source produced zero rows after subtype filtering.")

    return long_df, {
        "source_mode": source_mode,
        "source_label": source_label,
        "source_path": str(source_path),
        "n_rows": int(len(long_df)),
        "n_donors": int(long_df["donor_id"].nunique()) if "donor_id" in long_df.columns else 0,
        "subtypes_present": sorted(long_df["subtype"].dropna().astype(str).unique().tolist()) if "subtype" in long_df.columns else [],
    }


def build_tx_subtype_wide(long_df: pd.DataFrame) -> pd.DataFrame:
    if long_df is None or long_df.empty:
        return pd.DataFrame(columns=["donor_id"] + [f"tx_subtype_frac__{s}" for s in ALL_SUBTYPE_ORDER])

    donor_ids = sorted(long_df["donor_id"].dropna().astype(str).unique().tolist())
    grid = pd.MultiIndex.from_product([donor_ids, ALL_SUBTYPE_ORDER], names=["donor_id", "subtype"]).to_frame(index=False)

    tmp = long_df[["donor_id", "subtype", "tx_subtype_fraction", "tx_subtype_count", "tx_subtype_denominator"]].copy()
    tmp["donor_id"] = normalize_string_series(tmp["donor_id"])
    tmp["subtype"] = normalize_string_series(tmp["subtype"])
    tmp = (
        tmp.groupby(["donor_id", "subtype"], observed=False)
        .agg(
            tx_subtype_fraction=("tx_subtype_fraction", "mean"),
            tx_subtype_count=("tx_subtype_count", "mean"),
            tx_subtype_denominator=("tx_subtype_denominator", "mean"),
        )
        .reset_index()
    )
    tmp = grid.merge(tmp, on=["donor_id", "subtype"], how="left")
    tmp["tx_subtype_fraction"] = pd.to_numeric(tmp["tx_subtype_fraction"], errors="coerce").fillna(0.0)

    frac_wide = tmp.pivot(index="donor_id", columns="subtype", values="tx_subtype_fraction").fillna(0.0)
    frac_wide = frac_wide.reindex(columns=ALL_SUBTYPE_ORDER, fill_value=0.0)
    frac_wide.columns = [f"tx_subtype_frac__{c}" for c in frac_wide.columns]

    count_wide = tmp.pivot(index="donor_id", columns="subtype", values="tx_subtype_count")
    count_wide = count_wide.reindex(columns=ALL_SUBTYPE_ORDER)
    count_wide.columns = [f"tx_subtype_count__{c}" for c in count_wide.columns]

    denom = (
        tmp.groupby("donor_id", observed=False)["tx_subtype_denominator"]
        .mean()
        .rename("tx_subtype_denominator")
        .to_frame()
    )

    out = frac_wide.join(count_wide, how="left").join(denom, how="left").reset_index()
    frac_cols = [f"tx_subtype_frac__{s}" for s in ALL_SUBTYPE_ORDER]
    frac_numeric = out[frac_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    out[frac_cols] = frac_numeric
    out["tx_subtype_fraction_sum"] = frac_numeric.sum(axis=1)
    out["tx_subtype_available"] = frac_numeric.sum(axis=1) > 0
    highconf_cols = [f"tx_subtype_frac__{s}" for s in HIGHCONF_SUBTYPE_ORDER]
    out["tx_subtype_highconf_fraction_sum"] = frac_numeric[highconf_cols].sum(axis=1)
    return out


# =========================
# DONOR / CELL BACKBONE BUILDERS
# =========================
def build_bridge_donor_matrix(
    donor_feature_matrix: pd.DataFrame,
    donor_master: pd.DataFrame,
    tx_subtype_long: pd.DataFrame,
    tx_subtype_wide: pd.DataFrame,
    subtype_source_info: dict[str, Any],
) -> pd.DataFrame:
    out = donor_feature_matrix.copy()
    out["donor_id"] = normalize_string_series(out["donor_id"])

    donor_meta_cols = [
        c for c in [
            "donor_id", "age_years", "age_group2", "age_group4", "sex",
            "self_reported_ethnicity", "Country", "likely_control",
            "aim3_v1_age_include_default", "aim3_v1_age_include_isotype_default",
            "aim3_v1_age_include_light_default", "aim3_v1_age_include_maturity_default",
            "aim3_v1_age_include_clone_bridge_default",
        ] if c in donor_master.columns
    ]
    donor_meta = donor_master[donor_meta_cols].drop_duplicates("donor_id").copy()
    if "donor_id" in donor_meta.columns:
        donor_meta["donor_id"] = normalize_string_series(donor_meta["donor_id"])
        merge_cols = [c for c in donor_meta.columns if c != "donor_id" and c not in out.columns]
        if merge_cols:
            out = out.merge(donor_meta[["donor_id"] + merge_cols], on="donor_id", how="left", validate="one_to_one")

    if tx_subtype_wide is not None and not tx_subtype_wide.empty:
        tx_w = tx_subtype_wide.copy()
        tx_w["donor_id"] = normalize_string_series(tx_w["donor_id"])
        out = out.merge(tx_w, on="donor_id", how="left", validate="one_to_one")
    else:
        for subtype in ALL_SUBTYPE_ORDER:
            out[f"tx_subtype_frac__{subtype}"] = 0.0
            out[f"tx_subtype_count__{subtype}"] = np.nan
        out["tx_subtype_denominator"] = np.nan
        out["tx_subtype_fraction_sum"] = 0.0
        out["tx_subtype_available"] = False
        out["tx_subtype_highconf_fraction_sum"] = 0.0

    # donor-level subtype metadata from long table
    subtype_meta = pd.DataFrame(columns=["donor_id"])
    if tx_subtype_long is not None and not tx_subtype_long.empty:
        keep = [
            c for c in [
                "donor_id", "tx_subtype_default_include", "tx_subtype_source_mode", "tx_subtype_source_label"
            ] if c in tx_subtype_long.columns
        ]
        subtype_meta = tx_subtype_long[keep].drop_duplicates("donor_id").copy()
        subtype_meta["donor_id"] = normalize_string_series(subtype_meta["donor_id"])
        out = out.merge(subtype_meta, on="donor_id", how="left", validate="one_to_one")

    out["bridge_tx_subtype_source_mode"] = subtype_source_info.get("source_mode", "NA")
    out["bridge_tx_subtype_source_label"] = subtype_source_info.get("source_label", "NA")
    out["bridge_bcr_feature_source_mode"] = "AIDAv1_BCR_age_repertoire"
    out["bridge_has_tx_subtype_profile"] = out.get("tx_subtype_available", False).fillna(False)
    out["bridge_tx_profile_closure_ok"] = np.isclose(
        pd.to_numeric(out.get("tx_subtype_fraction_sum", np.nan), errors="coerce"),
        1.0,
        atol=0.05,
        equal_nan=False,
    )
    return set_orders(out)


def build_bridge_cell_matrix(cell_feature_table: pd.DataFrame, bridge_donor_matrix: pd.DataFrame) -> pd.DataFrame:
    out = cell_feature_table.copy()
    out["donor_id"] = normalize_string_series(out["donor_id"])

    subtype_col = choose_cell_subtype_column(out)
    if subtype_col is not None:
        out["bcr_cell_subtype"] = normalize_string_series(out[subtype_col])
    else:
        out["bcr_cell_subtype"] = pd.Series(pd.NA, index=out.index, dtype="string")

    out["bcr_cell_subtype_highconf"] = out["bcr_cell_subtype"].astype("string").isin(HIGHCONF_SUBTYPE_ORDER)

    keep_donor_cols = [
        c for c in bridge_donor_matrix.columns
        if c == "donor_id"
        or c.startswith("tx_subtype_frac__")
        or c in {
            "tx_subtype_fraction_sum",
            "tx_subtype_highconf_fraction_sum",
            "bridge_has_tx_subtype_profile",
            "bridge_tx_subtype_source_mode",
            "bridge_tx_subtype_source_label",
            "bridge_tx_profile_closure_ok",
        }
    ]
    donor_bridge = bridge_donor_matrix[keep_donor_cols].drop_duplicates("donor_id").copy()
    out = out.merge(donor_bridge, on="donor_id", how="left", validate="many_to_one")

    preferred_cols = [
        "cell_id",
        "donor_id",
        "age_years",
        "age_group2",
        "age_group4",
        "sex",
        "self_reported_ethnicity",
        "Country",
        "major_cell_type",
        "author_cell_type",
        "bcr_cell_subtype",
        "bcr_cell_subtype_highconf",
        "heavy_isotype_family",
        "light_locus",
        "class_switch_state",
        "heavy_v_family",
        "heavy_j_gene",
        "light_v_family",
        "light_j_gene",
        "effective_clone_id",
        "effective_clone_id_mode",
        "clone_bridge_source",
        "any_bcr_metadata",
        "usable_repertoire_primary",
        "usable_for_isotype_primary",
        "usable_for_light_v_usage_primary",
        "usable_for_maturity_proxy",
        "usable_for_clone_bridge",
        "is_switched",
        "is_unswitched",
        "is_kappa",
        "is_lambda",
        "bridge_has_tx_subtype_profile",
        "bridge_tx_subtype_source_mode",
        "bridge_tx_subtype_source_label",
        "bridge_tx_profile_closure_ok",
    ] + [f"tx_subtype_frac__{s}" for s in ALL_SUBTYPE_ORDER]

    keep = [c for c in preferred_cols if c in out.columns]
    if keep:
        out = out[keep].copy()
    return set_orders(out)


# =========================
# FEATURE MANIFEST
# =========================
def build_bridge_feature_manifest(
    donor_feature_matrix: pd.DataFrame,
    feature_registry: pd.DataFrame | None,
    primary_evidence: pd.DataFrame | None,
    stability: pd.DataFrame | None,
) -> pd.DataFrame:
    numeric_cols = donor_feature_matrix.select_dtypes(include=["number"]).columns.tolist()
    exclude_prefixes = ("tx_subtype_frac__", "tx_subtype_count__")
    exclude_exact = {
        "age_years",
        "tx_subtype_denominator",
        "tx_subtype_fraction_sum",
        "tx_subtype_highconf_fraction_sum",
    }
    feature_candidates = [
        c for c in numeric_cols
        if c not in exclude_exact and not c.startswith(exclude_prefixes)
    ]

    base_rows: list[dict[str, Any]] = []
    for feat in feature_candidates:
        base_rows.append({
            "feature_name": feat,
            "feature_family": infer_feature_family(feat),
            "present_in_donor_feature_matrix": True,
        })
    out = pd.DataFrame(base_rows)

    if feature_registry is not None and not feature_registry.empty:
        name_col = choose_feature_name_col(feature_registry)
        fam_col = choose_feature_family_col(feature_registry)
        if name_col is not None:
            reg = feature_registry.copy()
            reg[name_col] = reg[name_col].astype(str)
            keep_cols = [name_col] + [c for c in [fam_col, "retain_for_modeling_default", "mean_default_fraction", "mean_default_count"] if c is not None and c in reg.columns]
            reg = reg[keep_cols].drop_duplicates(name_col).copy()
            reg = reg.rename(columns={
                name_col: "feature_name",
                fam_col: "feature_family_registry" if fam_col is not None else "feature_family_registry",
            })
            out = out.merge(reg, on="feature_name", how="left")

    if primary_evidence is not None and not primary_evidence.empty and "feature_name" in primary_evidence.columns:
        pe = primary_evidence.copy()
        pe["feature_name"] = pe["feature_name"].astype(str)
        keep_cols = [
            c for c in [
                "feature_name",
                "feature_family",
                "analysis_family",
                "evidence_label",
                "binary_fdr_bh",
                "continuous_fdr_bh",
            ] if c in pe.columns
        ]
        pe = pe[keep_cols].drop_duplicates("feature_name").copy()
        pe = pe.rename(columns={
            "feature_family": "feature_family_primary_evidence",
            "analysis_family": "primary_analysis_family",
            "evidence_label": "primary_evidence_label",
        })
        out = out.merge(pe, on="feature_name", how="left")

    if stability is not None and not stability.empty and "feature_name" in stability.columns:
        st = stability.copy()
        st["feature_name"] = st["feature_name"].astype(str)
        keep_cols = [
            c for c in [
                "feature_name",
                "feature_family",
                "age_lens",
                "consensus_label",
                "stability_label",
                "n_supportive_scenarios",
            ] if c in st.columns
        ]
        st = st[keep_cols].drop_duplicates("feature_name").copy()
        st = st.rename(columns={
            "feature_family": "feature_family_stability",
            "consensus_label": "stability_label",
        })
        out = out.merge(st, on="feature_name", how="left")

    # Harmonize final feature family
    out["feature_family"] = out["feature_family"].where(out["feature_family"].notna(), out.get("feature_family_registry"))
    out["feature_family"] = out["feature_family"].where(out["feature_family"].notna(), out.get("feature_family_primary_evidence"))
    out["feature_family"] = out["feature_family"].where(out["feature_family"].notna(), out.get("feature_family_stability"))
    out["feature_family"] = out["feature_family"].fillna("other_numeric")

    out["selected_from_primary_evidence"] = out.get("primary_evidence_label", pd.Series(pd.NA, index=out.index)).astype("string").isin(POSITIVE_EVIDENCE_LABELS)
    out["selected_from_stability"] = out.get("stability_label", pd.Series(pd.NA, index=out.index)).astype("string").isin(POSITIVE_STABILITY_LABELS)
    out["selected_from_core_family"] = out["feature_family"].astype("string").isin(CORE_BRIDGE_FAMILIES)
    out["selected_for_bridge"] = out[["selected_from_primary_evidence", "selected_from_stability", "selected_from_core_family"]].any(axis=1)

    def _priority(row: pd.Series) -> int:
        score = 0
        if bool(row.get("selected_from_primary_evidence", False)):
            score += 2
        if bool(row.get("selected_from_stability", False)):
            score += 2
        if bool(row.get("selected_from_core_family", False)):
            score += 1
        return score

    out["bridge_priority_score"] = out.apply(_priority, axis=1)
    out["bridge_selection_reason"] = out.apply(summarize_selection_reason, axis=1)
    out = out.sort_values(
        ["selected_for_bridge", "bridge_priority_score", "feature_family", "feature_name"],
        ascending=[False, False, True, True],
    ).reset_index(drop=True)
    return out


# =========================
# SUMMARY
# =========================
def build_qc_summary(
    donor_feature_matrix: pd.DataFrame,
    cell_feature_table: pd.DataFrame,
    bridge_donor_matrix: pd.DataFrame,
    bridge_cell_matrix: pd.DataFrame,
    feature_manifest: pd.DataFrame,
    tx_subtype_long: pd.DataFrame,
    subtype_source_info: dict[str, Any],
) -> dict[str, Any]:
    selected = feature_manifest[feature_manifest["selected_for_bridge"]].copy() if not feature_manifest.empty else pd.DataFrame()
    selected_names = selected["feature_name"].astype(str).tolist() if not selected.empty else []

    summary = {
        "analysis_stage": "tx_bcr_integration_backbone",
        "bcr_source_mode": "AIDAv1_BCR_age_repertoire_outputs",
        "tx_subtype_source_mode": subtype_source_info.get("source_mode", "NA"),
        "tx_subtype_source_label": subtype_source_info.get("source_label", "NA"),
        "tx_subtype_source_path": subtype_source_info.get("source_path"),
        "n_bcr_donors_input": int(donor_feature_matrix["donor_id"].nunique()) if "donor_id" in donor_feature_matrix.columns else int(len(donor_feature_matrix)),
        "n_bcr_cells_input": int(len(cell_feature_table)),
        "n_tx_subtype_rows": int(len(tx_subtype_long)),
        "n_tx_donors": int(tx_subtype_long["donor_id"].nunique()) if "donor_id" in tx_subtype_long.columns and not tx_subtype_long.empty else 0,
        "n_bridge_donors": int(bridge_donor_matrix["donor_id"].nunique()) if "donor_id" in bridge_donor_matrix.columns else int(len(bridge_donor_matrix)),
        "n_bridge_cells": int(len(bridge_cell_matrix)),
        "n_bridge_donors_with_tx_profile": int(pd.to_numeric(bridge_donor_matrix.get("bridge_has_tx_subtype_profile", pd.Series(dtype=float)), errors="coerce").fillna(0).astype(bool).sum()),
        "n_bridge_features_total": int(len(feature_manifest)),
        "n_bridge_features_selected": int(len(selected)),
        "selected_feature_names": selected_names,
        "tx_subtypes_present": sorted(tx_subtype_long["subtype"].dropna().astype(str).unique().tolist()) if "subtype" in tx_subtype_long.columns and not tx_subtype_long.empty else [],
        "tx_profile_closure_ok_donors": int(pd.to_numeric(bridge_donor_matrix.get("bridge_tx_profile_closure_ok", pd.Series(dtype=float)), errors="coerce").fillna(0).astype(bool).sum()),
        "highconf_tx_profile_available_donors": int(pd.to_numeric(bridge_donor_matrix.get("tx_subtype_highconf_fraction_sum", pd.Series(dtype=float)), errors="coerce").fillna(0).gt(0).sum()),
    }
    return summary


# =========================
# CLI / MAIN
# =========================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Script 22: build transcriptome–BCR integration backbone objects.")
    parser.add_argument("--bcr-in-dir", type=Path, default=DEFAULT_BCR_IN_DIR)
    parser.add_argument("--bcr-audit-dir", type=Path, default=DEFAULT_BCR_AUDIT_DIR)
    parser.add_argument("--tx-hardened-dir", type=Path, default=DEFAULT_TX_HARDENED_DIR)
    parser.add_argument("--tx-highconf-dir", type=Path, default=DEFAULT_TX_HIGHCONF_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--subtype-source",
        type=str,
        default="auto",
        choices=["auto", "v1_audit", "v2_hardened", "v2_highconf"],
        help="Transcriptomic subtype source to use for bridge construction.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging()

    logging.info("Starting Script 22: transcriptome–BCR integration backbone")
    logging.info("BCR input directory: %s", args.bcr_in_dir)
    logging.info("BCR audit directory: %s", args.bcr_audit_dir)
    logging.info("Requested subtype source mode: %s", args.subtype_source)
    logging.info("Output directory: %s", args.out_dir)

    donor_feature_matrix = load_any_table(args.bcr_in_dir / "bcr_age_donor_feature_matrix")
    cell_feature_table = load_any_table(args.bcr_in_dir / "bcr_age_cell_feature_table")
    donor_master = load_any_table(args.bcr_audit_dir / "bcr_age_donor_master")

    feature_registry = load_optional_table(args.bcr_in_dir / "bcr_age_feature_registry")
    primary_evidence = load_optional_table(args.bcr_in_dir / "bcr_age_primary_evidence_summary")
    stability = load_optional_table(args.bcr_in_dir / "bcr_age_sensitivity_feature_stability")

    donor_feature_matrix["donor_id"] = normalize_string_series(donor_feature_matrix["donor_id"])
    cell_feature_table["donor_id"] = normalize_string_series(cell_feature_table["donor_id"])
    donor_master["donor_id"] = normalize_string_series(donor_master["donor_id"])

    tx_subtype_long, subtype_source_info = build_tx_subtype_long(args)
    tx_subtype_wide = build_tx_subtype_wide(tx_subtype_long)

    bridge_donor_matrix = build_bridge_donor_matrix(
        donor_feature_matrix=donor_feature_matrix,
        donor_master=donor_master,
        tx_subtype_long=tx_subtype_long,
        tx_subtype_wide=tx_subtype_wide,
        subtype_source_info=subtype_source_info,
    )
    bridge_cell_matrix = build_bridge_cell_matrix(cell_feature_table, bridge_donor_matrix)
    feature_manifest = build_bridge_feature_manifest(
        donor_feature_matrix=donor_feature_matrix,
        feature_registry=feature_registry,
        primary_evidence=primary_evidence,
        stability=stability,
    )
    qc_summary = build_qc_summary(
        donor_feature_matrix=donor_feature_matrix,
        cell_feature_table=cell_feature_table,
        bridge_donor_matrix=bridge_donor_matrix,
        bridge_cell_matrix=bridge_cell_matrix,
        feature_manifest=feature_manifest,
        tx_subtype_long=tx_subtype_long,
        subtype_source_info=subtype_source_info,
    )

    save_table(bridge_donor_matrix, args.out_dir / "tx_bcr_bridge_donor_matrix")
    save_table(bridge_cell_matrix, args.out_dir / "tx_bcr_bridge_cell_matrix")
    save_table(feature_manifest, args.out_dir / "tx_bcr_bridge_feature_manifest")
    save_table(tx_subtype_long, args.out_dir / "tx_bcr_bridge_donor_subtype_long")
    write_json(qc_summary, args.out_dir / "tx_bcr_bridge_qc_summary.json")

    logging.info("Finished Script 22.")
    logging.info("Bridge donors: %s", f"{qc_summary['n_bridge_donors']:,}")
    logging.info("Bridge cells: %s", f"{qc_summary['n_bridge_cells']:,}")
    logging.info("Selected bridge features: %s", f"{qc_summary['n_bridge_features_selected']:,}")
    logging.info("Subtype source used: %s", qc_summary["tx_subtype_source_label"])


if __name__ == "__main__":
    main()