#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

DEFAULT_ROOT_DIR = Path("/mnt/18T/chibao/atlas/data/08_phase2_bcell_aim3_bcr_age_repertoire")
DEFAULT_AUDIT_DIR = DEFAULT_ROOT_DIR / "audit"
DEFAULT_OUT_DIR = DEFAULT_ROOT_DIR / "tables"

AGE2_ORDER = ["young_under50", "old_50plus"]
AGE4_ORDER = ["19_32", "33_40", "41_49", "50_77"]
AGE_LENS_ORDER = [
    "binary_age_group2",
    "continuous_age_years",
    "age_group4",
    "extreme_19_32_vs_50_77",
]
SUBTYPE_ORDER = [
    "naive_B",
    "memory_B_IGHMhi",
    "memory_B_IGHMlo",
    "atypical_B",
    "memory_B_unknown",
    "B_unknown",
]
ADJUSTMENT_LABEL_ORDER = [
    "persists_after_subtype_adjustment",
    "persists_but_attenuated",
    "attenuated_after_subtype_adjustment",
    "uncertain_after_subtype_adjustment",
    "no_primary_age_signal",
    "not_estimable",
]
STABILITY_LABEL_ORDER = [
    "stable_consensus",
    "stable_support",
    "supported_in_sensitivity",
    "consistent",
    "mixed_support",
    "unstable",
    "not_estimable",
]
FEATURE_FAMILY_ORDER = [
    "isotype_scalar",
    "clone_bridge",
    "light_chain_balance",
    "heavy_usage_scalar",
    "heavy_v_family",
    "heavy_j_gene",
    "light_v_family",
    "light_j_gene",
    "other_numeric",
]


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export manuscript-ready supplementary tables for age-associated BCR repertoire analysis."
    )
    parser.add_argument("--root-dir", type=Path, default=DEFAULT_ROOT_DIR)
    parser.add_argument("--audit-dir", type=Path, default=DEFAULT_AUDIT_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--write-xlsx", action="store_true")
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required JSON not found: {path}")
    return json.loads(path.read_text())


def load_table(base_path: Path) -> pd.DataFrame:
    candidates = [
        base_path,
        base_path.with_suffix(".parquet"),
        base_path.with_suffix(".csv.gz"),
        base_path.with_suffix(".csv"),
    ]
    seen: set[Path] = set()
    for path in candidates:
        if path in seen:
            continue
        seen.add(path)
        if not path.exists():
            continue
        suffixes = "".join(path.suffixes)
        if suffixes.endswith(".parquet"):
            return pd.read_parquet(path)
        if suffixes.endswith(".csv.gz"):
            return pd.read_csv(path, compression="gzip")
        if suffixes.endswith(".csv"):
            return pd.read_csv(path)
    raise FileNotFoundError(f"Could not find table for base path: {base_path}")


def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def safe_sheet_name(name: str) -> str:
    bad = set(r'[]:*?/\\')
    cleaned = "".join("_" if c in bad else c for c in name)
    return cleaned[:31]


def sort_by_category(df: pd.DataFrame, column: str, order: list[str]) -> pd.DataFrame:
    if column not in df.columns:
        return df
    out = df.copy()
    out[column] = pd.Categorical(out[column], categories=order, ordered=True)
    out = out.sort_values(column).reset_index(drop=True)
    out[column] = out[column].astype(str)
    return out


def add_common_flags(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "fdr_bh" in out.columns:
        out["fdr_lt_0_05"] = pd.to_numeric(out["fdr_bh"], errors="coerce").lt(0.05)
        out["fdr_lt_0_10"] = pd.to_numeric(out["fdr_bh"], errors="coerce").lt(0.10)
    if "pvalue" in out.columns:
        out["p_lt_0_05"] = pd.to_numeric(out["pvalue"], errors="coerce").lt(0.05)
    if "base_fdr_bh" in out.columns:
        out["base_fdr_lt_0_05"] = pd.to_numeric(out["base_fdr_bh"], errors="coerce").lt(0.05)
    if "adjusted_fdr_bh" in out.columns:
        out["adjusted_fdr_lt_0_05"] = pd.to_numeric(out["adjusted_fdr_bh"], errors="coerce").lt(0.05)
    if "permanova_pvalue" in out.columns:
        out["permanova_p_lt_0_05"] = pd.to_numeric(out["permanova_pvalue"], errors="coerce").lt(0.05)
    if "permdisp_pvalue" in out.columns:
        out["permdisp_p_lt_0_05"] = pd.to_numeric(out["permdisp_pvalue"], errors="coerce").lt(0.05)
    return out


def round_numeric(df: pd.DataFrame, decimals: int = 6) -> pd.DataFrame:
    out = df.copy()
    num_cols = out.select_dtypes(include=["number"]).columns.tolist()
    if num_cols:
        out[num_cols] = out[num_cols].round(decimals)
    return out


def build_qc_and_cohort_summary(
    donor_master: pd.DataFrame,
    donor_qc: pd.DataFrame | None,
    qc_json: dict[str, Any] | None,
    feature_manifest_json: dict[str, Any] | None,
    primary_json: dict[str, Any] | None,
    sensitivity_json: dict[str, Any] | None,
    bridge_json: dict[str, Any] | None,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    if donor_master is not None and not donor_master.empty:
        dm = donor_master.copy()
        total_donors = int(dm["donor_id"].nunique()) if "donor_id" in dm.columns else len(dm)
        rows.append({
            "panel": "A_donor_master",
            "key": "n_donors_total",
            "value": total_donors,
            "note": "Donors present in Script 16 donor master",
        })
        for col in ["age_group2", "age_group4", "sex", "self_reported_ethnicity", "Country"]:
            if col in dm.columns:
                counts = dm[col].astype("string").value_counts(dropna=False)
                for level, n in counts.items():
                    rows.append({
                        "panel": f"A_donor_master_{col}",
                        "key": str(level),
                        "value": int(n),
                        "note": f"Counts in donor master by {col}",
                    })
        if "age_years" in dm.columns:
            age = pd.to_numeric(dm["age_years"], errors="coerce")
            rows.extend([
                {"panel": "A_donor_master", "key": "median_age_years", "value": float(age.median()), "note": "Median donor age"},
                {"panel": "A_donor_master", "key": "min_age_years", "value": float(age.min()), "note": "Minimum donor age"},
                {"panel": "A_donor_master", "key": "max_age_years", "value": float(age.max()), "note": "Maximum donor age"},
            ])

    if donor_qc is not None and not donor_qc.empty:
        dq = donor_qc.copy()
        for col in [c for c in dq.columns if c not in {"donor_id"}]:
            if pd.api.types.is_numeric_dtype(dq[col]):
                rows.append({
                    "panel": "B_donor_qc_numeric",
                    "key": col,
                    "value": float(pd.to_numeric(dq[col], errors="coerce").median()),
                    "note": "Median across donors in donor QC table",
                })

    for panel, payload in [
        ("C_qc_summary_json", qc_json),
        ("D_feature_manifest_json", feature_manifest_json),
        ("E_primary_summary_json", primary_json),
        ("F_sensitivity_summary_json", sensitivity_json),
        ("G_bridge_summary_json", bridge_json),
    ]:
        if not payload:
            continue
        for k, v in payload.items():
            if isinstance(v, (dict, list)):
                rows.append({
                    "panel": panel,
                    "key": k,
                    "value": json.dumps(v, ensure_ascii=False),
                    "note": "Serialized JSON field",
                })
            else:
                rows.append({
                    "panel": panel,
                    "key": k,
                    "value": v,
                    "note": "Summary JSON field",
                })

    return pd.DataFrame(rows)


def transform_descriptive_scalar(df: pd.DataFrame) -> pd.DataFrame:
    out = add_common_flags(df)
    for col in ["feature_family", "feature_name", "age_group2", "age_group4"]:
        if col in out.columns and out[col].dtype == object:
            out[col] = out[col].astype(str)
    out = sort_by_category(out, "feature_family", FEATURE_FAMILY_ORDER)
    out = sort_by_category(out, "age_group2", AGE2_ORDER)
    out = sort_by_category(out, "age_group4", AGE4_ORDER)
    sort_cols = [c for c in ["feature_family", "feature_name", "age_group2", "age_group4"] if c in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols).reset_index(drop=True)
    return round_numeric(out)


def transform_descriptive_comp(df: pd.DataFrame) -> pd.DataFrame:
    out = add_common_flags(df)
    out = sort_by_category(out, "age_group2", AGE2_ORDER)
    out = sort_by_category(out, "age_group4", AGE4_ORDER)
    out = sort_by_category(out, "subtype", SUBTYPE_ORDER)
    out = sort_by_category(out, "feature_family", FEATURE_FAMILY_ORDER)
    sort_cols = [c for c in ["feature_family", "feature_name", "subtype", "age_group2", "age_group4"] if c in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols).reset_index(drop=True)
    return round_numeric(out)


def transform_primary_models(df: pd.DataFrame) -> pd.DataFrame:
    out = add_common_flags(df)
    out = sort_by_category(out, "age_lens", AGE_LENS_ORDER)
    out = sort_by_category(out, "feature_family", FEATURE_FAMILY_ORDER)
    out = sort_by_category(out, "subtype", SUBTYPE_ORDER)
    sort_cols = [c for c in ["feature_family", "feature_name", "subtype", "age_lens"] if c in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols).reset_index(drop=True)
    return round_numeric(out)


def transform_global(df: pd.DataFrame) -> pd.DataFrame:
    out = add_common_flags(df)
    if "test_label" in out.columns:
        out = out.sort_values("test_label").reset_index(drop=True)
    return round_numeric(out)


def transform_primary_evidence(df: pd.DataFrame) -> pd.DataFrame:
    out = add_common_flags(df)
    for col in ["feature_family", "consensus_label", "evidence_label", "stability_label"]:
        if col in out.columns:
            order = FEATURE_FAMILY_ORDER if col == "feature_family" else None
            if order:
                out = sort_by_category(out, col, order)
    sort_cols = [c for c in ["feature_family", "feature_name"] if c in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols).reset_index(drop=True)
    return round_numeric(out)


def transform_sensitivity_scenario(df: pd.DataFrame) -> pd.DataFrame:
    out = add_common_flags(df)
    if "scenario" in out.columns:
        out = out.sort_values("scenario").reset_index(drop=True)
    return round_numeric(out)


def transform_stability(df: pd.DataFrame) -> pd.DataFrame:
    out = add_common_flags(df)
    out = sort_by_category(out, "stability_label", STABILITY_LABEL_ORDER)
    out = sort_by_category(out, "feature_family", FEATURE_FAMILY_ORDER)
    sort_cols = [c for c in ["stability_label", "feature_family", "feature_name"] if c in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols).reset_index(drop=True)
    return round_numeric(out)


def transform_subtype_corr(df: pd.DataFrame) -> pd.DataFrame:
    out = add_common_flags(df)
    out = sort_by_category(out, "subtype", SUBTYPE_ORDER)
    out = sort_by_category(out, "feature_family", FEATURE_FAMILY_ORDER)
    if "rho" in out.columns:
        out["abs_rho"] = pd.to_numeric(out["rho"], errors="coerce").abs()
    sort_cols = [c for c in ["subtype", "feature_family", "abs_rho"] if c in out.columns]
    ascending = [True, True, False][:len(sort_cols)]
    if sort_cols:
        out = out.sort_values(sort_cols, ascending=ascending).reset_index(drop=True)
    return round_numeric(out)


def transform_adjusted(df: pd.DataFrame) -> pd.DataFrame:
    out = add_common_flags(df)
    out = sort_by_category(out, "age_lens", AGE_LENS_ORDER)
    out = sort_by_category(out, "adjustment_label", ADJUSTMENT_LABEL_ORDER)
    out = sort_by_category(out, "feature_family", FEATURE_FAMILY_ORDER)
    sort_cols = [c for c in ["adjustment_label", "feature_family", "feature_name", "age_lens"] if c in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols).reset_index(drop=True)
    return round_numeric(out)


def transform_within(df: pd.DataFrame) -> pd.DataFrame:
    out = add_common_flags(df)
    out = sort_by_category(out, "subtype", SUBTYPE_ORDER)
    out = sort_by_category(out, "age_lens", AGE_LENS_ORDER)
    sort_cols = [c for c in ["subtype", "endpoint", "age_lens"] if c in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols).reset_index(drop=True)
    return round_numeric(out)


def transform_bridge_evidence(df: pd.DataFrame) -> pd.DataFrame:
    out = add_common_flags(df)
    out = sort_by_category(out, "age_lens", AGE_LENS_ORDER)
    out = sort_by_category(out, "feature_family", FEATURE_FAMILY_ORDER)
    sort_cols = [c for c in ["feature_family", "feature_name", "age_lens"] if c in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols).reset_index(drop=True)
    return round_numeric(out)


def build_manifest(records: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(records)
    if df.empty:
        return df
    if "table_name" in df.columns:
        df = df.sort_values("table_name").reset_index(drop=True)
    return df


def write_readme(path: Path, manifest_df: pd.DataFrame) -> None:
    lines = [
        "# BCR Aim 2 / Result 3: age-associated repertoire supplementary tables",
        "",
        "This directory contains manuscript-ready CSV exports derived from Scripts 16-20.",
        "",
        "Interpretation logic:",
        "- BCRA1 summarizes QC, cohort structure, and JSON run metadata.",
        "- BCRA2-BCRA5 are descriptive tables.",
        "- BCRA6-BCRA15 summarize the primary age models and evidence synthesis.",
        "- BCRA16-BCRA20 summarize sensitivity analyses.",
        "- BCRA21-BCRA24 summarize the subtype bridge / transcriptome-repertoire integration.",
        "",
        "Typical example:",
        "If a feature is significant in BCRA15, remains supported in BCRA20, and is labeled",
        "as 'attenuated_after_subtype_adjustment' in BCRA22/BCRA24, then the age effect is",
        "likely partly explained by B-cell subtype composition.",
        "",
        "Tables exported:",
    ]
    if manifest_df is not None and not manifest_df.empty:
        for _, row in manifest_df.iterrows():
            lines.append(f"- {row['table_name']}: {row.get('description', '')}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    setup_logging()

    root_dir = args.root_dir
    audit_dir = args.audit_dir
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    logging.info("Root directory: %s", root_dir)
    logging.info("Audit directory: %s", audit_dir)
    logging.info("Output directory: %s", out_dir)

    donor_master = load_table(audit_dir / "bcr_age_donor_master")
    donor_qc = None
    qc_json = None
    feature_manifest_json = None
    primary_json = None
    sensitivity_json = None
    bridge_json = None

    try:
        donor_qc = load_table(audit_dir / "bcr_age_donor_qc_table")
    except Exception:
        logging.warning("Optional donor QC table not found; BCRA1 will use donor master + JSONs only.")
    try:
        qc_json = read_json(audit_dir / "bcr_age_qc_summary.json")
    except Exception:
        logging.warning("Optional bcr_age_qc_summary.json not found.")
    try:
        feature_manifest_json = read_json(audit_dir / "bcr_age_feature_family_manifest.json")
    except Exception:
        logging.warning("Optional bcr_age_feature_family_manifest.json not found.")
    try:
        primary_json = read_json(root_dir / "bcr_age_primary_summary.json")
    except Exception:
        logging.warning("Optional bcr_age_primary_summary.json not found.")
    try:
        sensitivity_json = read_json(root_dir / "bcr_age_sensitivity_summary.json")
    except Exception:
        logging.warning("Optional bcr_age_sensitivity_summary.json not found.")
    try:
        bridge_json = read_json(root_dir / "bcr_age_bridge_summary.json")
    except Exception:
        logging.warning("Optional bcr_age_bridge_summary.json not found.")

    table_specs: list[dict[str, Any]] = [
        {
            "table_name": "Supplementary_Table_BCRA1_qc_and_cohort_summary.csv",
            "description": "QC, cohort structure, and summary JSON fields for the age-associated BCR repertoire workflow.",
            "builder": lambda: build_qc_and_cohort_summary(
                donor_master, donor_qc, qc_json, feature_manifest_json, primary_json, sensitivity_json, bridge_json
            ),
        },
        {
            "table_name": "Supplementary_Table_BCRA2_descriptive_scalar_agegroup2.csv",
            "description": "Donor-level descriptive scalar repertoire summaries across binary age groups.",
            "source": root_dir / "bcr_age_descriptive_scalar_agegroup2",
            "transform": transform_descriptive_scalar,
        },
        {
            "table_name": "Supplementary_Table_BCRA3_descriptive_scalar_agegroup4.csv",
            "description": "Donor-level descriptive scalar repertoire summaries across four age bins.",
            "source": root_dir / "bcr_age_descriptive_scalar_agegroup4",
            "transform": transform_descriptive_scalar,
        },
        {
            "table_name": "Supplementary_Table_BCRA4_descriptive_composition_agegroup2.csv",
            "description": "Descriptive repertoire composition summaries across binary age groups.",
            "source": root_dir / "bcr_age_descriptive_composition_agegroup2",
            "transform": transform_descriptive_comp,
        },
        {
            "table_name": "Supplementary_Table_BCRA5_descriptive_composition_agegroup4.csv",
            "description": "Descriptive repertoire composition summaries across four age bins.",
            "source": root_dir / "bcr_age_descriptive_composition_agegroup4",
            "transform": transform_descriptive_comp,
        },
        {
            "table_name": "Supplementary_Table_BCRA6_primary_scalar_binary.csv",
            "description": "Primary scalar feature models for binary age_group2.",
            "source": root_dir / "bcr_age_models_scalar_binary",
            "transform": transform_primary_models,
        },
        {
            "table_name": "Supplementary_Table_BCRA7_primary_scalar_continuous.csv",
            "description": "Primary scalar feature models for continuous age.",
            "source": root_dir / "bcr_age_models_scalar_continuous",
            "transform": transform_primary_models,
        },
        {
            "table_name": "Supplementary_Table_BCRA8_primary_scalar_agegroup4.csv",
            "description": "Primary scalar feature models for age_group4.",
            "source": root_dir / "bcr_age_models_scalar_agegroup4",
            "transform": transform_primary_models,
        },
        {
            "table_name": "Supplementary_Table_BCRA9_primary_scalar_extreme.csv",
            "description": "Primary scalar feature models for the extreme-bin contrast.",
            "source": root_dir / "bcr_age_models_scalar_extreme",
            "transform": transform_primary_models,
        },
        {
            "table_name": "Supplementary_Table_BCRA10_primary_composition_binary.csv",
            "description": "Primary composition-feature models for binary age_group2.",
            "source": root_dir / "bcr_age_models_composition_binary",
            "transform": transform_primary_models,
        },
        {
            "table_name": "Supplementary_Table_BCRA11_primary_composition_continuous.csv",
            "description": "Primary composition-feature models for continuous age.",
            "source": root_dir / "bcr_age_models_composition_continuous",
            "transform": transform_primary_models,
        },
        {
            "table_name": "Supplementary_Table_BCRA12_primary_composition_agegroup4.csv",
            "description": "Primary composition-feature models for age_group4.",
            "source": root_dir / "bcr_age_models_composition_agegroup4",
            "transform": transform_primary_models,
        },
        {
            "table_name": "Supplementary_Table_BCRA13_primary_composition_extreme.csv",
            "description": "Primary composition-feature models for the extreme-bin contrast.",
            "source": root_dir / "bcr_age_models_composition_extreme",
            "transform": transform_primary_models,
        },
        {
            "table_name": "Supplementary_Table_BCRA14_primary_global_composition_tests.csv",
            "description": "Global composition tests for isotype and usage matrices.",
            "source": root_dir / "bcr_age_global_composition_tests",
            "transform": transform_global,
        },
        {
            "table_name": "Supplementary_Table_BCRA15_primary_evidence_summary.csv",
            "description": "Primary evidence synthesis across repertoire features.",
            "source": root_dir / "bcr_age_primary_evidence_summary",
            "transform": transform_primary_evidence,
        },
        {
            "table_name": "Supplementary_Table_BCRA16_sensitivity_scenario_summary.csv",
            "description": "Scenario-level summary of sensitivity analyses.",
            "source": root_dir / "bcr_age_sensitivity_scenario_summary",
            "transform": transform_sensitivity_scenario,
        },
        {
            "table_name": "Supplementary_Table_BCRA17_sensitivity_scalar_models.csv",
            "description": "Sensitivity scalar feature models across scenarios.",
            "source": root_dir / "bcr_age_sensitivity_scalar_models",
            "transform": transform_primary_models,
        },
        {
            "table_name": "Supplementary_Table_BCRA18_sensitivity_composition_models.csv",
            "description": "Sensitivity composition-feature models across scenarios.",
            "source": root_dir / "bcr_age_sensitivity_composition_models",
            "transform": transform_primary_models,
        },
        {
            "table_name": "Supplementary_Table_BCRA19_sensitivity_global_tests.csv",
            "description": "Sensitivity global composition tests across scenarios.",
            "source": root_dir / "bcr_age_sensitivity_global_tests",
            "transform": transform_global,
        },
        {
            "table_name": "Supplementary_Table_BCRA20_sensitivity_feature_stability.csv",
            "description": "Stability synthesis table comparing primary and sensitivity evidence.",
            "source": root_dir / "bcr_age_sensitivity_feature_stability",
            "transform": transform_stability,
        },
        {
            "table_name": "Supplementary_Table_BCRA21_subtype_correlation.csv",
            "description": "Subtype–repertoire feature correlations at the donor level.",
            "source": root_dir / "bcr_age_subtype_correlation",
            "transform": transform_subtype_corr,
        },
        {
            "table_name": "Supplementary_Table_BCRA22_subtype_adjusted_models.csv",
            "description": "Age models before and after adjustment for transcriptomic B-cell subtype composition.",
            "source": root_dir / "bcr_age_subtype_adjusted_models",
            "transform": transform_adjusted,
        },
        {
            "table_name": "Supplementary_Table_BCRA23_within_subtype_models.csv",
            "description": "Within-subtype donor-level age models for repertoire summaries.",
            "source": root_dir / "bcr_age_within_subtype_models",
            "transform": transform_within,
        },
        {
            "table_name": "Supplementary_Table_BCRA24_subtype_bridge_evidence.csv",
            "description": "Integrated evidence table summarizing subtype correlations, attenuation, and within-subtype support.",
            "source": root_dir / "bcr_age_subtype_bridge_evidence",
            "transform": transform_bridge_evidence,
        },
    ]

    manifest_records: list[dict[str, Any]] = []
    xlsx_frames: dict[str, pd.DataFrame] = {}

    for spec in table_specs:
        table_name = spec["table_name"]
        out_path = out_dir / table_name

        try:
            if "builder" in spec:
                df = spec["builder"]()
            else:
                df = load_table(spec["source"])
                if "transform" in spec and spec["transform"] is not None:
                    df = spec["transform"](df)
                else:
                    df = round_numeric(add_common_flags(df))

            save_csv(df, out_path)
            manifest_records.append({
                "table_name": table_name,
                "status": "written",
                "rows": int(len(df)),
                "columns": int(df.shape[1]),
                "description": spec.get("description", ""),
                "source": str(spec.get("source", "derived_builder")),
            })
            xlsx_frames[safe_sheet_name(table_name.replace("Supplementary_Table_", "").replace(".csv", ""))] = df
            logging.info("Wrote %s (%s rows)", table_name, len(df))
        except Exception as e:
            manifest_records.append({
                "table_name": table_name,
                "status": f"skipped:{type(e).__name__}",
                "rows": np.nan,
                "columns": np.nan,
                "description": spec.get("description", ""),
                "source": str(spec.get("source", "derived_builder")),
                "error": str(e),
            })
            logging.warning("Skipped %s due to %s: %s", table_name, type(e).__name__, e)

    manifest_df = build_manifest(manifest_records)
    manifest_path = out_dir / "Supplementary_Table_BCRA_manifest.csv"
    save_csv(manifest_df, manifest_path)

    readme_path = out_dir / "README_BCR_Aim2_age_repertoire_tables.md"
    write_readme(readme_path, manifest_df)

    if args.write_xlsx and xlsx_frames:
        xlsx_path = out_dir / "Supplementary_Tables_BCR_Aim2_age_repertoire.xlsx"
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
            for sheet_name, df in xlsx_frames.items():
                df.to_excel(writer, index=False, sheet_name=sheet_name)
            manifest_df.to_excel(writer, index=False, sheet_name="Manifest")
        logging.info("Wrote Excel workbook: %s", xlsx_path)

    logging.info("Finished Script 21 supplementary export. Manifest rows: %s", len(manifest_df))


if __name__ == "__main__":
    main()