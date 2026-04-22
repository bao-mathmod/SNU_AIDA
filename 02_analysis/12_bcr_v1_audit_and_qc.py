#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any, Iterable

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ===================== DEFAULT PATHS =====================
DEFAULT_INPUT_H5AD = Path("/mnt/18T/chibao/atlas/data/00_raw_data/AIDAv1DataFreezeCT.h5ad")
DEFAULT_OUT_DIR = Path("/mnt/18T/chibao/atlas/data/07_phase2_bcell_aim3_bcr_clonality_diversity/audit")

# ===================== ANALYSIS LOCK =====================
AGE2_ORDER = ["young_under50", "old_50plus"]
AGE4_ORDER = ["19_32", "33_40", "41_49", "50_77"]
AGE_GROUP2_CUTOFF = 50
AGE_BINS = [19, 32, 40, 49, 77]
AGE_LABELS = ["19_32", "33_40", "41_49", "50_77"]

MIN_USABLE_BCR_PRIMARY = 30
MIN_USABLE_BCR_STRICT = 50

B_CELL_LABELS = {
    "naive_B",
    "memory_B_IGHMhi",
    "memory_B_IGHMlo",
    "memory_B_unknown",
    "atypical_B",
    "B_unknown",
}

KNOWN_CONTROL_LOT_IDS = {
    "3038099",
    "3038016",
    "3038097",
    "3038306",
    "3030004",
}

NULL_LIKE = {
    "",
    "na",
    "n/a",
    "nan",
    "none",
    "null",
    "unknown",
    "unk",
    "not available",
    "missing",
    "no_contig",
    "no contig",
    "unassigned",
    "not_detected",
    "not detected",
}

TRUE_LIKE = {"true", "t", "1", "yes", "y", "productive", "high_confidence", "high-confidence", "paired"}
FALSE_LIKE = {"false", "f", "0", "no", "n", "unproductive", "low_confidence", "low-confidence", "unpaired"}

BCR_REGEX = re.compile(
    r"(bcr|vdj|cdr3|clono|isotype|productive|high.?conf|heavy|light|ig[hkldmaeg]|v_call|j_call|d_call|c_call)",
    flags=re.IGNORECASE,
)

# Exact AIDAv1 schema-aware mapping.
EXACT_AIDAV1_BCR_MAP = {
    "heavy_v_call": "BCR_VDJ_V_call",
    "heavy_d_call": "BCR_VDJ_D_call",
    "heavy_j_call": "BCR_VDJ_J_call",
    "heavy_c_call": "BCR_VDJ_C_call",
    "light_v_call": "BCR_VJ_V_call",
    "light_j_call": "BCR_VJ_J_call",
    "light_c_call": "BCR_VJ_C_call",
    "clonality": "BCR_Clonality",
    "clone_size": "BCR_Clone_size",
    "mu_freq": "BCR_mu_freq",
}

# Explicit clone-ID aliases. Note that AIDAv1 as shown by user does NOT expose one.
EXPLICIT_CLONE_ID_CANDIDATES = [
    "BCR_Clone_ID",
    "BCR_clone_id",
    "BCR_clonotype",
    "BCR_clonotype_id",
    "BCR_VDJ_clonotype",
    "BCR_VDJ_clonotype_id",
]

COLUMN_ALIASES = {
    "donor_id": ["donor_id", "donor", "donorID", "patient_id", "participant_id"],
    "development_stage": ["development_stage", "age", "age_group", "developmental_stage"],
    "age_years": ["age_years", "age"],
    "sex": ["sex", "gender"],
    "self_reported_ethnicity": [
        "self_reported_ethnicity",
        "ethnicity",
        "population",
        "self_reported_population",
    ],
    "Country": ["Country", "country"],
    "author_cell_type": ["author_cell_type", "cell_type", "celltype", "annotation", "cell_type_author"],
    "major_cell_type": ["major_cell_type", "major_cell_type_refined", "cell_type", "lineage"],
}

FORBIDDEN_AS_CLONE_ID_PATTERNS = [
    r"clone[_\-]?size",
    r"clonality",
    r"mu[_\-]?freq",
    r"isotype",
]

SEMANTIC_PRIORITY = {
    "explicit_clone_id": 100,
    "heavy_v_call": 95,
    "heavy_d_call": 94,
    "heavy_j_call": 93,
    "heavy_c_call": 92,
    "light_v_call": 91,
    "light_j_call": 90,
    "light_c_call": 89,
    "clonality": 60,
    "clone_size": 50,
    "mu_freq": 45,
    "other": 1,
}


# ===================== BASIC HELPERS =====================
def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Input H5AD does not exist: {path}")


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


def first_non_null(x: pd.Series) -> Any:
    x = x.dropna()
    return x.iloc[0] if not x.empty else pd.NA


def normalize_string_series(s: pd.Series) -> pd.Series:
    out = s.astype("string").str.strip()
    lowered = out.str.lower()
    out = out.mask(lowered.isin(NULL_LIKE), pd.NA)
    return out


def normalize_dash_string_series(s: pd.Series) -> pd.Series:
    return (
        normalize_string_series(s)
        .str.replace(r"[\u2010\u2011\u2012\u2013\u2014\u2212]", "-", regex=True)
        .str.replace(r"\s+", "", regex=True)
    )


def clean_string_for_validity(series: pd.Series) -> pd.Series:
    out = series.astype("string").str.strip()
    lowered = out.str.lower().str.replace(r"\s+", " ", regex=True)
    out = out.mask(lowered.isin(NULL_LIKE), pd.NA)
    return out


def parse_boolish_series(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    raw = series.copy()
    availability = raw.notna()

    if pd.api.types.is_bool_dtype(raw):
        return raw.astype("boolean"), availability

    if pd.api.types.is_numeric_dtype(raw):
        mapped = raw.map(lambda x: True if pd.notna(x) and float(x) == 1.0 else (False if pd.notna(x) and float(x) == 0.0 else pd.NA))
        return mapped.astype("boolean"), availability

    text = raw.astype("string").str.strip().str.lower()
    availability = availability & text.notna() & ~text.isin(NULL_LIKE)

    def _map_one(x: Any) -> Any:
        if pd.isna(x):
            return pd.NA
        x = str(x).strip().lower()
        if x in TRUE_LIKE:
            return True
        if x in FALSE_LIKE:
            return False
        return pd.NA

    return text.map(_map_one).astype("boolean"), availability


def resolve_column(obs_columns: Iterable[str], canonical_name: str) -> str | None:
    aliases = COLUMN_ALIASES.get(canonical_name, [canonical_name])
    obs_set = set(obs_columns)
    for cand in aliases:
        if cand in obs_set:
            return cand
    return None


def build_column_map(obs_columns: Iterable[str]) -> dict[str, str | None]:
    return {canonical: resolve_column(obs_columns, canonical) for canonical in COLUMN_ALIASES}


def extract_age_years(stage_series: pd.Series) -> pd.Series:
    age = stage_series.astype("string").str.extract(r"(\d+(?:\.\d+)?)")[0]
    return pd.to_numeric(age, errors="coerce")


def canonicalize_age_group2(s: pd.Series) -> pd.Series:
    out = normalize_dash_string_series(s).str.lower()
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
    out = df.copy()
    if "age_group2" in out.columns:
        out["age_group2"] = pd.Categorical(out["age_group2"], categories=AGE2_ORDER, ordered=True)
    if "age_group4" in out.columns:
        out["age_group4"] = pd.Categorical(out["age_group4"], categories=AGE4_ORDER, ordered=True)
    return out


def add_age_metadata(df: pd.DataFrame, age_years_col: str | None, development_stage_col: str | None) -> pd.DataFrame:
    out = df.copy()
    if age_years_col and age_years_col in out.columns and out[age_years_col].notna().any():
        out["age_years"] = pd.to_numeric(out[age_years_col], errors="coerce")
    elif development_stage_col and development_stage_col in out.columns:
        out["age_years"] = extract_age_years(out[development_stage_col])
    else:
        out["age_years"] = np.nan

    out["age_group2"] = pd.Series(pd.NA, index=out.index, dtype="object")
    has_age = out["age_years"].notna()
    out.loc[has_age & (out["age_years"] < AGE_GROUP2_CUTOFF), "age_group2"] = "young_under50"
    out.loc[has_age & (out["age_years"] >= AGE_GROUP2_CUTOFF), "age_group2"] = "old_50plus"
    out["age_group4"] = pd.cut(out["age_years"], bins=AGE_BINS, labels=AGE_LABELS, include_lowest=True).astype("string")
    return set_orders(out)


def is_b_cell_label(label: Any) -> bool:
    if pd.isna(label):
        return False
    s = str(label).strip()
    if s in B_CELL_LABELS:
        return True
    lower = s.lower()
    if "plasma" in lower or "plasmablast" in lower:
        return False
    if re.search(r"\bb[_-]|\bb cell\b|naive_b|memory_b|atypical_b|^b_unknown$", lower):
        return True
    return False


def is_forbidden_clone_id_name(column_name: str) -> bool:
    return any(re.search(patt, column_name, flags=re.IGNORECASE) for patt in FORBIDDEN_AS_CLONE_ID_PATTERNS)


def to_string_token(v: Any) -> str:
    if pd.isna(v):
        return "NA"
    return str(v).strip()


# ===================== COLUMN AUDIT =====================
def classify_bcr_semantic(column_name: str) -> str:
    c = column_name.lower()
    if column_name in EXACT_AIDAV1_BCR_MAP.values():
        for semantic, exact in EXACT_AIDAV1_BCR_MAP.items():
            if exact == column_name:
                return semantic
    if column_name in EXPLICIT_CLONE_ID_CANDIDATES:
        return "explicit_clone_id"
    if is_forbidden_clone_id_name(column_name):
        if re.search(r"clone[_\-]?size", c):
            return "clone_size"
        if re.search(r"clonality", c):
            return "clonality"
        if re.search(r"mu[_\-]?freq", c):
            return "mu_freq"
    return "other"


def semantic_priority_score(semantic: str, non_null_fraction: float, column_name: str) -> float:
    base = SEMANTIC_PRIORITY.get(semantic, 0)
    bonus = float(non_null_fraction) * 10.0
    exact_bonus = 5.0 if column_name in EXACT_AIDAV1_BCR_MAP.values() else 0.0
    return base + bonus + exact_bonus


def audit_bcr_columns(obs: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in obs.columns if BCR_REGEX.search(c)]
    rows: list[dict[str, Any]] = []
    n_total = len(obs)

    for col in cols:
        s_raw = obs[col]
        s_clean = clean_string_for_validity(s_raw)
        non_null = int(s_clean.notna().sum())
        frac = float(non_null / n_total) if n_total else 0.0
        examples = s_clean.dropna().astype("string").head(5).tolist()
        semantic = classify_bcr_semantic(col)
        rows.append(
            {
                "column": col,
                "dtype": str(s_raw.dtype),
                "semantic": semantic,
                "priority_score": semantic_priority_score(semantic, frac, col),
                "non_null_cells_clean": non_null,
                "non_null_fraction_clean": round(frac, 8),
                "n_unique_non_null_clean": int(s_clean.nunique(dropna=True)),
                "example_values_clean": " | ".join(map(str, examples)),
                "forbidden_as_clone_id": bool(is_forbidden_clone_id_name(col)),
                "is_exact_aidav1_mapping": bool(col in EXACT_AIDAV1_BCR_MAP.values()),
            }
        )

    if not rows:
        return pd.DataFrame(columns=[
            "column", "dtype", "semantic", "priority_score", "non_null_cells_clean",
            "non_null_fraction_clean", "n_unique_non_null_clean", "example_values_clean",
            "forbidden_as_clone_id", "is_exact_aidav1_mapping",
        ])

    return pd.DataFrame(rows).sort_values(
        ["priority_score", "non_null_cells_clean", "column"],
        ascending=[False, False, True],
    ).reset_index(drop=True)


def choose_best_bcr_columns(audit_df: pd.DataFrame, obs_columns: Iterable[str]) -> dict[str, str | None]:
    obs_set = set(obs_columns)
    selected: dict[str, str | None] = {}

    # Exact preferred mapping wins when present.
    for semantic, exact_col in EXACT_AIDAV1_BCR_MAP.items():
        selected[semantic] = exact_col if exact_col in obs_set else None

    # Explicit clone ID only if a true explicit column exists and is not blacklisted.
    explicit_clone_id = None
    for cand in EXPLICIT_CLONE_ID_CANDIDATES:
        if cand in obs_set and not is_forbidden_clone_id_name(cand):
            explicit_clone_id = cand
            break
    selected["explicit_clone_id"] = explicit_clone_id

    # Keep placeholders for absent semantic fields to stabilize downstream code.
    for needed in [
        "explicit_clone_id",
        "heavy_v_call", "heavy_d_call", "heavy_j_call", "heavy_c_call",
        "light_v_call", "light_j_call", "light_c_call",
        "clonality", "clone_size", "mu_freq",
        "high_confidence", "productive", "paired_chain",
        "heavy_cdr3_aa", "heavy_cdr3_nt", "light_cdr3_aa", "light_cdr3_nt",
    ]:
        selected.setdefault(needed, None)

    return selected


# ===================== DATA LOADING =====================
def load_obs_only(input_h5ad: Path) -> pd.DataFrame:
    require_file(input_h5ad)
    logging.info("Loading AIDAv1 in backed mode: %s", input_h5ad)
    adata = ad.read_h5ad(input_h5ad, backed="r")
    obs = adata.obs.copy()
    obs.insert(0, "cell_id", obs.index.astype("string"))
    logging.info("Loaded object: %s cells x %s genes", f"{adata.n_obs:,}", f"{adata.n_vars:,}")
    return obs


# ===================== CONTROL FLAGS =====================
def add_control_flags(donor_df: pd.DataFrame) -> pd.DataFrame:
    df = donor_df.copy()
    donor_str = df["donor_id"].astype("string").fillna("")
    ethnicity = df.get("self_reported_ethnicity", pd.Series(pd.NA, index=df.index)).astype("string").str.strip()
    country = df.get("Country", pd.Series(pd.NA, index=df.index)).astype("string").str.strip()

    df["control_by_lonza_prefix"] = donor_str.str.contains(r"lonza", case=False, na=False)
    df["control_by_known_lot"] = donor_str.str.extract(r"(\d{7})", expand=False).isin(KNOWN_CONTROL_LOT_IDS)
    df["control_by_european_ethnicity"] = ethnicity.str.fullmatch(r"european", case=False, na=False)
    df["control_by_missing_country_and_european"] = country.isna() & df["control_by_european_ethnicity"]

    df["likely_control"] = (
        df["control_by_lonza_prefix"]
        | df["control_by_known_lot"]
        | df["control_by_european_ethnicity"]
        | df["control_by_missing_country_and_european"]
    )

    reason_cols = [
        "control_by_lonza_prefix",
        "control_by_known_lot",
        "control_by_european_ethnicity",
        "control_by_missing_country_and_european",
    ]
    df["control_flag_reason"] = df[reason_cols].apply(
        lambda row: ";".join(col for col, val in row.items() if bool(val)) if row.any() else "",
        axis=1,
    )
    return df


# ===================== CELL-LEVEL QC =====================
def build_surrogate_clone_id(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    hv = df["heavy_v_call"]
    hd = df["heavy_d_call"]
    hj = df["heavy_j_call"]
    hc = df["heavy_c_call"]
    lv = df["light_v_call"]
    lj = df["light_j_call"]
    lc = df["light_c_call"]

    has_heavy_vj = hv.notna() & hj.notna()
    has_light_vj = lv.notna() & lj.notna()

    heavy_sig = (
        "H|V=" + hv.fillna("NA")
        + "|D=" + hd.fillna("NA")
        + "|J=" + hj.fillna("NA")
        + "|C=" + hc.fillna("NA")
    )
    light_sig = (
        "L|V=" + lv.fillna("NA")
        + "|J=" + lj.fillna("NA")
        + "|C=" + lc.fillna("NA")
    )

    surrogate = pd.Series(pd.NA, index=df.index, dtype="string")
    resolution = pd.Series(pd.NA, index=df.index, dtype="string")

    mask_h_only = has_heavy_vj & ~has_light_vj
    mask_hl = has_heavy_vj & has_light_vj

    surrogate.loc[mask_h_only] = heavy_sig.loc[mask_h_only].astype("string")
    resolution.loc[mask_h_only] = "heavy_vdj_signature"

    surrogate.loc[mask_hl] = (heavy_sig.loc[mask_hl] + "||" + light_sig.loc[mask_hl]).astype("string")
    resolution.loc[mask_hl] = "heavy_light_vj_signature"

    return surrogate, resolution


def build_cell_qc_table(obs: pd.DataFrame, column_map: dict[str, str | None], selected_bcr_cols: dict[str, str | None]) -> tuple[pd.DataFrame, dict[str, Any]]:
    out = pd.DataFrame(index=obs.index)
    out["cell_id"] = obs["cell_id"].astype("string")

    donor_col = column_map.get("donor_id")
    if donor_col is None:
        raise ValueError("Could not resolve donor_id column in AIDAv1 .obs")
    out["donor_id"] = normalize_string_series(obs[donor_col])

    author_cell_type_col = column_map.get("author_cell_type")
    out["author_cell_type"] = normalize_string_series(obs[author_cell_type_col]) if author_cell_type_col else pd.Series(pd.NA, index=obs.index, dtype="string")

    major_cell_type_col = column_map.get("major_cell_type")
    out["major_cell_type"] = normalize_string_series(obs[major_cell_type_col]) if major_cell_type_col else pd.Series(pd.NA, index=obs.index, dtype="string")

    for canonical in ["sex", "self_reported_ethnicity", "Country", "development_stage"]:
        col = column_map.get(canonical)
        out[canonical] = normalize_string_series(obs[col]) if col else pd.Series(pd.NA, index=obs.index, dtype="string")

    out = add_age_metadata(out, age_years_col=column_map.get("age_years"), development_stage_col="development_stage")
    out["is_b_cell"] = out["author_cell_type"].map(is_b_cell_label).fillna(False)

    # Selected raw fields.
    pull_map = {
        "explicit_clone_id": "explicit_clone_id_raw",
        "heavy_v_call": "heavy_v_call_raw",
        "heavy_d_call": "heavy_d_call_raw",
        "heavy_j_call": "heavy_j_call_raw",
        "heavy_c_call": "heavy_c_call_raw",
        "light_v_call": "light_v_call_raw",
        "light_j_call": "light_j_call_raw",
        "light_c_call": "light_c_call_raw",
        "clonality": "clonality_raw",
        "clone_size": "clone_size_raw",
        "mu_freq": "mu_freq_raw",
    }
    for semantic, out_col in pull_map.items():
        src = selected_bcr_cols.get(semantic)
        out[out_col] = obs[src] if (src is not None and src in obs.columns) else pd.Series(pd.NA, index=obs.index)

    # Clean / parse.
    out["explicit_clone_id_clean"] = clean_string_for_validity(out["explicit_clone_id_raw"])
    out["heavy_v_call"] = clean_string_for_validity(out["heavy_v_call_raw"])
    out["heavy_d_call"] = clean_string_for_validity(out["heavy_d_call_raw"])
    out["heavy_j_call"] = clean_string_for_validity(out["heavy_j_call_raw"])
    out["heavy_c_call"] = clean_string_for_validity(out["heavy_c_call_raw"])
    out["light_v_call"] = clean_string_for_validity(out["light_v_call_raw"])
    out["light_j_call"] = clean_string_for_validity(out["light_j_call_raw"])
    out["light_c_call"] = clean_string_for_validity(out["light_c_call_raw"])
    out["clonality"] = clean_string_for_validity(out["clonality_raw"])
    out["clone_size"] = pd.to_numeric(out["clone_size_raw"], errors="coerce")
    out["mu_freq"] = pd.to_numeric(out["mu_freq_raw"], errors="coerce")

    out["high_confidence_flag"] = pd.Series(pd.NA, index=out.index, dtype="boolean")
    out["productive_flag"] = pd.Series(pd.NA, index=out.index, dtype="boolean")
    out["paired_chain_flag_raw"] = pd.Series(pd.NA, index=out.index, dtype="boolean")
    out["high_confidence_info_available"] = False
    out["productive_info_available"] = False
    out["paired_chain_info_available"] = False

    out["heavy_chain_present"] = out[["heavy_v_call", "heavy_d_call", "heavy_j_call", "heavy_c_call"]].notna().any(axis=1)
    out["light_chain_present"] = out[["light_v_call", "light_j_call", "light_c_call"]].notna().any(axis=1)
    out["paired_chain_flag"] = (out["heavy_chain_present"] & out["light_chain_present"]).astype("boolean")

    out["has_heavy_vj"] = out["heavy_v_call"].notna() & out["heavy_j_call"].notna()
    out["has_light_vj"] = out["light_v_call"].notna() & out["light_j_call"].notna()
    out["has_heavy_c"] = out["heavy_c_call"].notna()
    out["has_light_c"] = out["light_c_call"].notna()

    out["surrogate_clone_id"], out["surrogate_clone_resolution"] = build_surrogate_clone_id(out)
    out["explicit_clone_id_valid"] = out["explicit_clone_id_clean"].notna()
    out["surrogate_clone_id_valid"] = out["surrogate_clone_id"].notna()

    # Effective analysis mode is global: explicit if a true explicit clone ID exists anywhere, else surrogate.
    explicit_clone_id_available_globally = bool(out["explicit_clone_id_valid"].any())
    effective_mode = "explicit_clone_id_mode" if explicit_clone_id_available_globally else "surrogate_chain_signature_mode"

    out["effective_clone_id"] = out["explicit_clone_id_clean"] if explicit_clone_id_available_globally else out["surrogate_clone_id"]
    out["effective_clone_id_valid"] = out["effective_clone_id"].notna()
    out["effective_clone_id_mode"] = effective_mode

    out["any_bcr_metadata"] = (
        out["explicit_clone_id_valid"]
        | out["surrogate_clone_id_valid"]
        | out["heavy_chain_present"]
        | out["light_chain_present"]
        | out["clonality"].notna()
        | out["clone_size"].notna()
        | out["mu_freq"].notna()
    )

    # Primary QC in this revised script:
    # - explicit mode: explicit clone ID + heavy V/J
    # - surrogate mode: surrogate clone key + heavy V/J
    out["passes_high_confidence_requirement"] = True
    out["passes_productive_requirement"] = True

    out["usable_bcr_primary_explicit"] = (
        out["is_b_cell"]
        & out["explicit_clone_id_valid"]
        & out["has_heavy_vj"]
    )
    out["usable_bcr_primary_surrogate"] = (
        out["is_b_cell"]
        & out["surrogate_clone_id_valid"]
        & out["has_heavy_vj"]
    )

    out["usable_bcr_primary"] = out["usable_bcr_primary_explicit"] if explicit_clone_id_available_globally else out["usable_bcr_primary_surrogate"]
    out["usable_bcr_strict"] = out["usable_bcr_primary"] & out["paired_chain_flag"].fillna(False)

    out["usable_bcr_descriptive"] = out["is_b_cell"] & out["any_bcr_metadata"]
    out = set_orders(out)

    cell_summary = {
        "explicit_clone_id_available_globally": explicit_clone_id_available_globally,
        "effective_clone_id_mode": effective_mode,
        "n_b_cells_total": int(out["is_b_cell"].sum()),
        "n_any_bcr_metadata_b_cells": int((out["is_b_cell"] & out["any_bcr_metadata"]).sum()),
        "n_chain_resolved_b_cells": int((out["is_b_cell"] & out["has_heavy_vj"]).sum()),
        "n_usable_bcr_primary": int(out["usable_bcr_primary"].sum()),
        "n_usable_bcr_strict": int(out["usable_bcr_strict"].sum()),
    }
    return out.reset_index(drop=True), cell_summary


# ===================== DONOR TABLES =====================
def build_donor_tables(obs: pd.DataFrame, cell_qc: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    donor_all = (
        cell_qc.groupby("donor_id", observed=False)
        .agg(
            n_total_cells=("cell_id", "size"),
            age_years=("age_years", lambda x: pd.to_numeric(x, errors="coerce").median()),
            age_group2=("age_group2", first_non_null),
            age_group4=("age_group4", first_non_null),
            sex=("sex", first_non_null),
            self_reported_ethnicity=("self_reported_ethnicity", first_non_null),
            Country=("Country", first_non_null),
            development_stage=("development_stage", first_non_null),
            n_total_b_cells=("is_b_cell", lambda x: int(pd.Series(x).fillna(False).sum())),
            n_descriptive_bcr_b_cells=("usable_bcr_descriptive", lambda x: int(pd.Series(x).fillna(False).sum())),
            n_any_bcr_cells=("any_bcr_metadata", lambda x: int(pd.Series(x).fillna(False).sum())),
            n_chain_resolved_bcr_cells=("has_heavy_vj", lambda x: int(pd.Series(x).fillna(False).sum())),
            n_explicit_clone_cells=("explicit_clone_id_valid", lambda x: int(pd.Series(x).fillna(False).sum())),
            n_surrogate_clone_cells=("surrogate_clone_id_valid", lambda x: int(pd.Series(x).fillna(False).sum())),
            n_usable_bcr_primary=("usable_bcr_primary", lambda x: int(pd.Series(x).fillna(False).sum())),
            n_usable_bcr_strict=("usable_bcr_strict", lambda x: int(pd.Series(x).fillna(False).sum())),
            effective_clone_id_mode=("effective_clone_id_mode", first_non_null),
        )
        .reset_index()
    )

    donor_all["bcr_capture_fraction_primary_of_b_cells"] = np.where(
        donor_all["n_total_b_cells"] > 0,
        donor_all["n_usable_bcr_primary"] / donor_all["n_total_b_cells"],
        np.nan,
    )
    donor_all["bcr_capture_fraction_strict_of_b_cells"] = np.where(
        donor_all["n_total_b_cells"] > 0,
        donor_all["n_usable_bcr_strict"] / donor_all["n_total_b_cells"],
        np.nan,
    )
    donor_all["eligible_primary_ge30"] = donor_all["n_usable_bcr_primary"].ge(MIN_USABLE_BCR_PRIMARY)
    donor_all["eligible_strict_ge50"] = donor_all["n_usable_bcr_strict"].ge(MIN_USABLE_BCR_STRICT)
    donor_all = add_control_flags(donor_all)

    donor_master = donor_all.copy()
    donor_master["aim3_v1_include_default"] = donor_master["eligible_primary_ge30"] & ~donor_master["likely_control"].fillna(False)
    donor_master = set_orders(donor_master)

    cohort = donor_master[donor_master["aim3_v1_include_default"]].copy()
    cohort_summary = {
        "n_donors_total": int(donor_master["donor_id"].nunique()),
        "n_primary_eligible": int(donor_master["eligible_primary_ge30"].sum()),
        "n_strict_eligible": int(donor_master["eligible_strict_ge50"].sum()),
        "n_default_include": int(donor_master["aim3_v1_include_default"].sum()),
        "effective_clone_id_mode": str(first_non_null(donor_master["effective_clone_id_mode"])),
        "age_group2_counts_default_include": cohort["age_group2"].value_counts(dropna=False).to_dict(),
        "age_group4_counts_default_include": cohort["age_group4"].value_counts(dropna=False).to_dict(),
    }
    return donor_all, donor_master, cohort_summary


# ===================== FIGURES =====================
def plot_column_coverage(audit_df: pd.DataFrame, out_dir: Path) -> None:
    if audit_df.empty:
        return
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    top = audit_df.head(20).copy()
    top = top.sort_values("non_null_fraction_clean", ascending=True)
    fig, ax = plt.subplots(figsize=(10, max(4, 0.4 * len(top))))
    ax.barh(top["column"], top["non_null_fraction_clean"])
    ax.set_xlabel("Clean non-null fraction")
    ax.set_ylabel("BCR-related column")
    ax.set_title("Top BCR candidate columns by clean coverage")
    fig.tight_layout()
    fig.savefig(fig_dir / "qc_candidate_column_coverage.png", dpi=200)
    plt.close(fig)


def _boxplot_counts(df: pd.DataFrame, group_col: str, value_col: str, order: list[str], title: str, out_path: Path) -> None:
    sub = df[df[group_col].notna()].copy()
    if sub.empty:
        return
    data_kept = []
    order_kept = []
    for grp in order:
        vals = pd.to_numeric(sub.loc[sub[group_col].astype("string") == grp, value_col], errors="coerce").dropna().tolist()
        if vals:
            data_kept.append(vals)
            order_kept.append(grp)
    if not data_kept:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.boxplot(data_kept, tick_labels=order_kept, showfliers=True)
    ax.set_ylabel(value_col)
    ax.set_title(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


# ===================== MAIN =====================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AIDAv1 BCR audit and QC for Aim 3 clonality/diversity.")
    parser.add_argument("--input-h5ad", type=Path, default=DEFAULT_INPUT_H5AD)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--make-figures", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    logging.info("Starting revised Script 12: BCR v1 audit and QC")
    obs = load_obs_only(args.input_h5ad)
    column_map = build_column_map(obs.columns)
    logging.info("Resolved core columns: %s", column_map)

    audit_df = audit_bcr_columns(obs)
    logging.info("Identified %s BCR-related candidate columns", len(audit_df))

    selected_bcr_cols = choose_best_bcr_columns(audit_df, obs.columns)
    logging.info("Selected BCR columns (schema-aware): %s", selected_bcr_cols)

    cell_qc, cell_summary = build_cell_qc_table(obs, column_map, selected_bcr_cols)
    donor_qc, donor_master, cohort_summary = build_donor_tables(obs, cell_qc)

    out_paths = {
        "column_audit": str(save_table(audit_df, out_dir / "bcr_v1_column_audit")),
        "cell_qc_table": str(save_table(cell_qc, out_dir / "bcr_v1_cell_qc_table")),
        "donor_qc_table": str(save_table(donor_qc, out_dir / "bcr_v1_donor_qc_table")),
        "donor_master": str(save_table(donor_master, out_dir / "bcr_v1_donor_master")),
    }

    manifest = {
        "input_h5ad": str(args.input_h5ad),
        "resolved_core_columns": column_map,
        "selected_bcr_columns": selected_bcr_cols,
        "cell_summary": cell_summary,
        "cohort_summary": cohort_summary,
        "important_caveat": (
            "No explicit BCR clone ID column was exposed in the observed AIDAv1 .obs schema; "
            "the script therefore falls back to surrogate_chain_signature_mode when needed."
        ),
        "outputs": out_paths,
    }
    write_json(manifest, out_dir / "bcr_v1_column_priority_manifest.json")
    write_json(manifest, out_dir / "bcr_v1_qc_summary.json")

    if args.make_figures:
        plot_column_coverage(audit_df, out_dir)
        fig_dir = out_dir / "figures"
        _boxplot_counts(
            donor_master,
            "age_group2",
            "n_usable_bcr_primary",
            AGE2_ORDER,
            "Usable BCR-positive B cells per donor by age_group2",
            fig_dir / "qc_usable_bcr_cells_by_agegroup2.png",
        )
        _boxplot_counts(
            donor_master,
            "age_group4",
            "n_usable_bcr_primary",
            AGE4_ORDER,
            "Usable BCR-positive B cells per donor by age_group4",
            fig_dir / "qc_usable_bcr_cells_by_agegroup4.png",
        )

    logging.info("Saved outputs: %s", out_paths)
    logging.info("Effective clone-ID mode: %s", cohort_summary["effective_clone_id_mode"])
    logging.info("Primary-eligible donors (>= %s usable BCR cells): %s", MIN_USABLE_BCR_PRIMARY, cohort_summary["n_primary_eligible"])
    logging.info("Strict-eligible donors (>= %s usable strict BCR cells): %s", MIN_USABLE_BCR_STRICT, cohort_summary["n_strict_eligible"])
    logging.info("Default include donors: %s", cohort_summary["n_default_include"])
    logging.info("Revised Script 12 completed successfully.")


if __name__ == "__main__":
    main()