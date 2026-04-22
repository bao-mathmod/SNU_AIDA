#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Callable

import pandas as pd

DEFAULT_ROOT_DIR = Path("/mnt/18T/chibao/atlas/data/09_phase2_bcell_aim4_tx_bcr_integration")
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
HIGHCONF_SUBTYPE_ORDER = [
    "naive_B",
    "memory_B_IGHMhi",
    "memory_B_IGHMlo",
    "atypical_B",
]
ADJUSTMENT_LABEL_ORDER = [
    "persists_after_subtype_adjustment",
    "persists_but_attenuated",
    "attenuated_after_subtype_adjustment",
    "uncertain_after_subtype_adjustment",
    "no_primary_age_signal",
    "not_estimable",
]
CONSENSUS_LABEL_ORDER = [
    "stable_consensus",
    "stable_support",
    "supported_in_sensitivity",
    "consistent",
    "mixed_support",
    "unstable",
    "not_estimable",
]
SCENARIO_ORDER = [
    "stricter_tx_depth_ge50",
    "highconf_only_covariates",
    "low_unknown_tx_le20pct",
]


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export manuscript-ready supplementary tables for transcriptome-BCR integration."
    )
    parser.add_argument("--root-dir", type=Path, default=DEFAULT_ROOT_DIR)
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


def round_numeric(df: pd.DataFrame, decimals: int = 6) -> pd.DataFrame:
    out = df.copy()
    num_cols = out.select_dtypes(include=["number"]).columns.tolist()
    if num_cols:
        out[num_cols] = out[num_cols].round(decimals)
    return out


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
    return out


def safe_sheet_name(name: str) -> str:
    bad = set(r'[]:*?/\\')
    cleaned = "".join("_" if c in bad else c for c in name)
    return cleaned[:31]


# -------------------- BUILDERS --------------------
def build_txbcr1_qc_and_run_summary(
    qc_json: dict[str, Any],
    model_json: dict[str, Any] | None,
    sensitivity_json: dict[str, Any] | None,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    def add_block(panel: str, data: dict[str, Any] | None, note: str) -> None:
        if not data:
            return
        for key, value in data.items():
            if isinstance(value, (dict, list)):
                value = json.dumps(value, ensure_ascii=False)
            rows.append({
                "panel": panel,
                "key": key,
                "value": value,
                "note": note,
            })

    add_block("A_bridge_qc_summary", qc_json, "Backbone summary exported by Script 22")
    add_block("B_model_summary", model_json, "Primary bridge-model summary exported by Script 23")
    add_block("C_sensitivity_summary", sensitivity_json, "Sensitivity summary exported by Script 24")

    return pd.DataFrame(rows)


def transform_txbcr2(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out = sort_by_category(out, "age_group2", AGE2_ORDER)
    out = sort_by_category(out, "age_group4", AGE4_ORDER)
    sort_cols = [c for c in ["age_group4", "age_years", "donor_id"] if c in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols).reset_index(drop=True)
    return round_numeric(out)


def transform_txbcr3(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out = sort_by_category(out, "subtype", SUBTYPE_ORDER)
    sort_cols = [c for c in ["donor_id", "subtype"] if c in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols).reset_index(drop=True)
    return round_numeric(out)


def transform_txbcr4(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "selected_for_bridge" in out.columns:
        out = out.sort_values(["selected_for_bridge", "feature_name"], ascending=[False, True]).reset_index(drop=True)
    elif "feature_name" in out.columns:
        out = out.sort_values("feature_name").reset_index(drop=True)
    return round_numeric(out)


def transform_txbcr5(df: pd.DataFrame) -> pd.DataFrame:
    out = add_common_flags(df)
    out = sort_by_category(out, "subtype", SUBTYPE_ORDER)
    sort_cols = [c for c in ["feature_family", "feature_name", "subtype"] if c in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols).reset_index(drop=True)
    return round_numeric(out)


def transform_txbcr6(df: pd.DataFrame) -> pd.DataFrame:
    out = add_common_flags(df)
    out = sort_by_category(out, "age_lens", AGE_LENS_ORDER)
    out = sort_by_category(out, "adjustment_label", ADJUSTMENT_LABEL_ORDER)
    sort_cols = [c for c in ["feature_family", "feature_name", "age_lens", "adjustment_label"] if c in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols).reset_index(drop=True)
    return round_numeric(out)


def transform_txbcr7(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out = sort_by_category(out, "subtype", SUBTYPE_ORDER)
    out = sort_by_category(out, "age_group2", AGE2_ORDER)
    out = sort_by_category(out, "age_group4", AGE4_ORDER)
    sort_cols = [c for c in ["subtype", "donor_id"] if c in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols).reset_index(drop=True)
    return round_numeric(out)


def transform_txbcr8(df: pd.DataFrame) -> pd.DataFrame:
    out = add_common_flags(df)
    out = sort_by_category(out, "subtype", SUBTYPE_ORDER)
    out = sort_by_category(out, "age_lens", AGE_LENS_ORDER)
    sort_cols = [c for c in ["subtype", "endpoint", "age_lens"] if c in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols).reset_index(drop=True)
    return round_numeric(out)


def transform_txbcr9(df: pd.DataFrame) -> pd.DataFrame:
    out = sort_by_category(df.copy(), "age_lens", AGE_LENS_ORDER)
    out = sort_by_category(out, "adjustment_label", ADJUSTMENT_LABEL_ORDER)
    sort_cols = [c for c in ["feature_family", "feature_name", "age_lens"] if c in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols).reset_index(drop=True)
    return round_numeric(out)


def transform_txbcr10(df: pd.DataFrame) -> pd.DataFrame:
    out = add_common_flags(df)
    out = sort_by_category(out, "scenario", SCENARIO_ORDER)
    out = sort_by_category(out, "age_lens", AGE_LENS_ORDER)
    sort_cols = [c for c in ["scenario", "feature_family", "feature_name", "age_lens"] if c in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols).reset_index(drop=True)
    return round_numeric(out)


def transform_txbcr11(df: pd.DataFrame) -> pd.DataFrame:
    out = add_common_flags(df)
    out = sort_by_category(out, "scenario", SCENARIO_ORDER)
    out = sort_by_category(out, "subtype", SUBTYPE_ORDER)
    sort_cols = [c for c in ["scenario", "feature_family", "feature_name", "subtype"] if c in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols).reset_index(drop=True)
    return round_numeric(out)


def transform_txbcr12(df: pd.DataFrame) -> pd.DataFrame:
    out = add_common_flags(df)
    out = sort_by_category(out, "scenario", SCENARIO_ORDER)
    out = sort_by_category(out, "subtype", SUBTYPE_ORDER)
    out = sort_by_category(out, "age_lens", AGE_LENS_ORDER)
    sort_cols = [c for c in ["scenario", "subtype", "endpoint", "age_lens"] if c in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols).reset_index(drop=True)
    return round_numeric(out)


def transform_txbcr13(df: pd.DataFrame) -> pd.DataFrame:
    out = sort_by_category(df.copy(), "age_lens", AGE_LENS_ORDER)
    out = sort_by_category(out, "consensus_label", CONSENSUS_LABEL_ORDER)
    sort_cols = [c for c in ["feature_family", "feature_name", "age_lens"] if c in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols).reset_index(drop=True)
    return round_numeric(out)


def build_readme_text(records: list[dict[str, Any]]) -> str:
    lines = [
        "# Transcriptome-BCR integration supplementary tables",
        "",
        "These tables export the production outputs from Scripts 22-24 into visible",
        "CSV files for manuscript assembly and interpretation.",
        "",
        "## Table guide",
        "",
    ]
    for rec in records:
        lines.extend([
            f"- **{rec['table_id']}**: {rec['filename']}",
            f"  - Source: {rec['source_base']}",
            f"  - Description: {rec['description']}",
            f"  - Rows: {rec['n_rows']}",
        ])
    lines.extend([
        "",
        "## Interpretation notes",
        "",
        "- In subtype-adjusted models, a large attenuation percentage indicates that the age-associated BCR effect becomes smaller after adjusting for transcriptomic subtype composition.",
        "- In stability labels, stronger consensus categories indicate broader support across the primary and sensitivity analyses.",
        "- Within-subtype tables should be interpreted as donor-level subtype-restricted analyses, not as direct contig-level clonotype-to-transcriptome coupling.",
    ])
    return "\n".join(lines) + "\n"


# -------------------- MAIN --------------------
def main() -> None:
    args = parse_args()
    setup_logging()

    logging.info("Starting Script 25: export transcriptome-BCR supplementary tables")
    logging.info("Root directory: %s", args.root_dir)
    logging.info("Output directory: %s", args.out_dir)

    qc_json = read_json(args.root_dir / "tx_bcr_bridge_qc_summary.json")
    model_json = read_json(args.root_dir / "tx_bcr_model_summary.json") if (args.root_dir / "tx_bcr_model_summary.json").exists() else None
    sensitivity_json = read_json(args.root_dir / "tx_bcr_bridge_sensitivity_summary.json") if (args.root_dir / "tx_bcr_bridge_sensitivity_summary.json").exists() else None

    donors = load_table(args.root_dir / "tx_bcr_bridge_donor_matrix")
    subtype_long = load_table(args.root_dir / "tx_bcr_bridge_donor_subtype_long")
    feature_manifest = load_table(args.root_dir / "tx_bcr_bridge_feature_manifest")
    subtype_corr = load_table(args.root_dir / "tx_bcr_subtype_correlation")
    adjusted = load_table(args.root_dir / "tx_bcr_subtype_adjusted_models")
    within_metrics = load_table(args.root_dir / "tx_bcr_within_subtype_donor_metrics")
    within_models = load_table(args.root_dir / "tx_bcr_within_subtype_models")
    evidence = load_table(args.root_dir / "tx_bcr_bridge_evidence")
    sens_models = load_table(args.root_dir / "tx_bcr_bridge_sensitivity_models")
    sens_corr = load_table(args.root_dir / "tx_bcr_bridge_sensitivity_correlations")
    sens_within = load_table(args.root_dir / "tx_bcr_bridge_sensitivity_within_subtype_models")
    stability = load_table(args.root_dir / "tx_bcr_bridge_stability_labels")

    table_specs: list[tuple[str, str, str, str, Callable[[], pd.DataFrame]]] = [
        ("TXBCR1", "Supplementary_Table_TXBCR1_qc_and_run_summary.csv", "tx_bcr_bridge_qc_summary.json + summaries", "Bridge QC, primary model summary, and sensitivity summary.", lambda: build_txbcr1_qc_and_run_summary(qc_json, model_json, sensitivity_json)),
        ("TXBCR2", "Supplementary_Table_TXBCR2_bridge_donor_matrix.csv", "tx_bcr_bridge_donor_matrix", "Bridge donor-level matrix combining donor metadata, transcriptomic subtype fractions, and retained BCR features.", lambda: transform_txbcr2(donors)),
        ("TXBCR3", "Supplementary_Table_TXBCR3_bridge_donor_subtype_long.csv", "tx_bcr_bridge_donor_subtype_long", "Long-format donor-by-subtype transcriptomic composition table used in the bridge analyses.", lambda: transform_txbcr3(subtype_long)),
        ("TXBCR4", "Supplementary_Table_TXBCR4_bridge_feature_manifest.csv", "tx_bcr_bridge_feature_manifest", "Bridge feature registry indicating feature family, supporting evidence, and bridge selection status.", lambda: transform_txbcr4(feature_manifest)),
        ("TXBCR5", "Supplementary_Table_TXBCR5_subtype_correlation.csv", "tx_bcr_subtype_correlation", "Donor-level correlations between transcriptomic subtype fractions and BCR repertoire features.", lambda: transform_txbcr5(subtype_corr)),
        ("TXBCR6", "Supplementary_Table_TXBCR6_subtype_adjusted_models.csv", "tx_bcr_subtype_adjusted_models", "Base versus subtype-adjusted age models for BCR repertoire features.", lambda: transform_txbcr6(adjusted)),
        ("TXBCR7", "Supplementary_Table_TXBCR7_within_subtype_donor_metrics.csv", "tx_bcr_within_subtype_donor_metrics", "Donor-level BCR metrics recalculated within transcriptomic B-cell subtypes.", lambda: transform_txbcr7(within_metrics)),
        ("TXBCR8", "Supplementary_Table_TXBCR8_within_subtype_models.csv", "tx_bcr_within_subtype_models", "Within-subtype donor-level age models for BCR repertoire features.", lambda: transform_txbcr8(within_models)),
        ("TXBCR9", "Supplementary_Table_TXBCR9_bridge_evidence.csv", "tx_bcr_bridge_evidence", "Evidence synthesis table linking subtype adjustment, subtype correlations, and within-subtype support.", lambda: transform_txbcr9(evidence)),
        ("TXBCR10", "Supplementary_Table_TXBCR10_sensitivity_models.csv", "tx_bcr_bridge_sensitivity_models", "Sensitivity-layer subtype-adjusted models across alternative donor and covariate scenarios.", lambda: transform_txbcr10(sens_models)),
        ("TXBCR11", "Supplementary_Table_TXBCR11_sensitivity_correlations.csv", "tx_bcr_bridge_sensitivity_correlations", "Sensitivity-layer feature-to-subtype correlations across alternative donor scenarios.", lambda: transform_txbcr11(sens_corr)),
        ("TXBCR12", "Supplementary_Table_TXBCR12_sensitivity_within_subtype_models.csv", "tx_bcr_bridge_sensitivity_within_subtype_models", "Within-subtype downsampling sensitivity models.", lambda: transform_txbcr12(sens_within)),
        ("TXBCR13", "Supplementary_Table_TXBCR13_stability_labels.csv", "tx_bcr_bridge_stability_labels", "Consensus stability labels summarizing support across primary and sensitivity bridge analyses.", lambda: transform_txbcr13(stability)),
    ]

    records: list[dict[str, Any]] = []
    workbook_tables: list[tuple[str, pd.DataFrame]] = []

    for table_id, filename, source_base, description, builder in table_specs:
        df = builder()
        out_path = args.out_dir / filename
        save_csv(df, out_path)
        workbook_tables.append((table_id, df))
        records.append({
            "table_id": table_id,
            "filename": filename,
            "source_base": source_base,
            "description": description,
            "n_rows": int(len(df)),
            "n_columns": int(df.shape[1]),
        })
        logging.info("Wrote %s (%s rows)", filename, f"{len(df):,}")

    manifest_df = pd.DataFrame(records)
    save_csv(manifest_df, args.out_dir / "Supplementary_Table_TXBCR_manifest.csv")

    readme_text = build_readme_text(records)
    (args.out_dir / "README_TX_BCR_integration_tables.md").write_text(readme_text, encoding="utf-8")

    if args.write_xlsx:
        xlsx_path = args.out_dir / "Supplementary_Tables_TX_BCR_integration.xlsx"
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
            for sheet_name, df in workbook_tables:
                df.to_excel(writer, sheet_name=safe_sheet_name(sheet_name), index=False)
            manifest_df.to_excel(writer, sheet_name="MANIFEST", index=False)
        logging.info("Wrote Excel workbook: %s", xlsx_path)

    logging.info("Finished Script 25.")
    logging.info("Supplementary tables exported: %s", len(records))


if __name__ == "__main__":
    main()