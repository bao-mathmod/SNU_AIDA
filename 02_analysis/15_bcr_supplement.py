#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

DEFAULT_ROOT_DIR = Path(
    "/mnt/18T/chibao/atlas/data/07_phase2_bcell_aim3_bcr_clonality_diversity"
)
DEFAULT_AUDIT_DIR = DEFAULT_ROOT_DIR / "audit"
DEFAULT_OUT_DIR = DEFAULT_ROOT_DIR / "tables"

AGE2_ORDER = ["young_under50", "old_50plus"]
AGE4_ORDER = ["19_32", "33_40", "41_49", "50_77"]
PRIMARY_METRIC_ORDER = [
    "normalized_shannon",
    "max_clone_fraction",
    "expanded_fraction_ge2",
    "expanded_fraction_ge5",
    "singleton_fraction",
    "clones_per_cell",
    "n_analysis_cells",
    "n_analysis_clones",
    "top5_clone_fraction",
    "d50",
]
SCENARIO_ORDER = [
    "primary_default",
    "strict_usable_definition",
    "primary_threshold_ge50",
    "downsampled30_mean",
    "memory_only_primary",
]
AGE_LENS_ORDER = [
    "binary_age_group2",
    "continuous_age_years",
    "age_group4",
    "extreme_19_32_vs_50_77",
]


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export supplementary tables for Aim 1 BCR clonality/diversity."
    )
    parser.add_argument("--root-dir", type=Path, default=DEFAULT_ROOT_DIR)
    parser.add_argument("--audit-dir", type=Path, default=DEFAULT_AUDIT_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--write-xlsx", action="store_true")
    return parser.parse_args()


# -------------------- IO --------------------
def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required JSON not found: {path}")
    return json.loads(path.read_text())


def _read_parquet_safe(path: Path) -> pd.DataFrame:
    try:
        return pd.read_parquet(path)
    except Exception:
        import pyarrow.parquet as pq

        return pq.read_table(path).to_pandas()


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
            return _read_parquet_safe(path)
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


def safe_sheet_name(name: str) -> str:
    bad = set(r'[]:*?/\\')
    cleaned = "".join("_" if c in bad else c for c in name)
    return cleaned[:31]


# -------------------- BUILDERS --------------------
def build_bcr1_qc_summary(
    qc_json: dict[str, Any],
    primary_json: dict[str, Any],
    sensitivity_json: dict[str, Any],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    resolved = qc_json.get("resolved_core_columns", {})
    for k, v in resolved.items():
        rows.append(
            {
                "panel": "A_resolved_core_columns",
                "key": k,
                "value": v,
                "note": "Resolved column mapping used by Script 12",
            }
        )

    selected = qc_json.get("selected_bcr_columns", {})
    for k, v in selected.items():
        rows.append(
            {
                "panel": "B_selected_bcr_columns",
                "key": k,
                "value": v,
                "note": "Selected BCR field used by Script 12",
            }
        )

    for k, v in qc_json.get("cell_summary", {}).items():
        rows.append(
            {
                "panel": "C_cell_summary",
                "key": k,
                "value": v,
                "note": "Cell-level BCR QC summary",
            }
        )

    for k, v in qc_json.get("cohort_summary", {}).items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                rows.append(
                    {
                        "panel": "D_cohort_summary",
                        "key": f"{k}:{kk}",
                        "value": vv,
                        "note": "Donor-level BCR cohort summary",
                    }
                )
        else:
            rows.append(
                {
                    "panel": "D_cohort_summary",
                    "key": k,
                    "value": v,
                    "note": "Donor-level BCR cohort summary",
                }
            )

    rows.extend(
        [
            {
                "panel": "E_primary_summary",
                "key": "n_default_included_donors",
                "value": primary_json.get("n_default_included_donors", np.nan),
                "note": "Donors entering Script 13 primary analysis",
            },
            {
                "panel": "E_primary_summary",
                "key": "n_analysis_cells_total",
                "value": primary_json.get("n_analysis_cells_total", np.nan),
                "note": "Primary analysis cells from Script 13",
            },
            {
                "panel": "E_primary_summary",
                "key": "n_analysis_clones_total",
                "value": primary_json.get("n_analysis_clones_total", np.nan),
                "note": "Primary analysis clones from Script 13",
            },
            {
                "panel": "E_primary_summary",
                "key": "analysis_clone_id_mode",
                "value": primary_json.get("analysis_clone_id_mode", ""),
                "note": "Primary clone-ID mode",
            },
            {
                "panel": "F_sensitivity_summary",
                "key": "downsample_n",
                "value": sensitivity_json.get("downsample_n", np.nan),
                "note": "Cells sampled per donor in downsampling sensitivity",
            },
            {
                "panel": "F_sensitivity_summary",
                "key": "downsample_iter",
                "value": sensitivity_json.get("downsample_iter", np.nan),
                "note": "Number of downsampling iterations per donor",
            },
            {
                "panel": "F_sensitivity_summary",
                "key": "n_sensitivity_model_rows",
                "value": sensitivity_json.get("n_sensitivity_model_rows", np.nan),
                "note": "Total model rows exported by Script 14",
            },
        ]
    )

    rows.append(
        {
            "panel": "G_caveat",
            "key": "important_caveat",
            "value": primary_json.get("important_caveat", qc_json.get("important_caveat", "")),
            "note": "This caveat should be carried into the manuscript",
        }
    )

    return round_numeric(pd.DataFrame(rows))


def transform_bcr2_donor_qc(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ["age_group2", "age_group4"]:
        if col in out.columns:
            order = AGE2_ORDER if col == "age_group2" else AGE4_ORDER
            out = sort_by_category(out, col, order)
    sort_cols = [c for c in ["aim3_v1_include_default", "eligible_primary_ge30", "eligible_strict_ge50", "age_group2", "age_group4", "donor_id"] if c in out.columns]
    ascending = [False, False, False, True, True, True][: len(sort_cols)]
    if sort_cols:
        out = out.sort_values(sort_cols, ascending=ascending).reset_index(drop=True)
    return round_numeric(out)


def transform_bcr3_primary_metrics(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "age_group4" in out.columns:
        out = sort_by_category(out, "age_group4", AGE4_ORDER)
    if "age_group2" in out.columns:
        out = sort_by_category(out, "age_group2", AGE2_ORDER)
    out = out.sort_values([c for c in ["age_group4", "donor_id"] if c in out.columns]).reset_index(drop=True)
    return round_numeric(out)


def transform_bcr4_binary(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "metric" in out.columns:
        out["metric"] = pd.Categorical(out["metric"], categories=PRIMARY_METRIC_ORDER, ordered=True)
        out = out.sort_values(["is_primary_metric", "metric"], ascending=[False, True]).reset_index(drop=True)
        out["metric"] = out["metric"].astype(str)
    return round_numeric(out)


def transform_bcr5_continuous(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "metric" in out.columns:
        out["metric"] = pd.Categorical(out["metric"], categories=PRIMARY_METRIC_ORDER, ordered=True)
        out = out.sort_values(["is_primary_metric", "metric"], ascending=[False, True]).reset_index(drop=True)
        out["metric"] = out["metric"].astype(str)
    return round_numeric(out)


def build_bcr6_age4_and_extreme(age4_df: pd.DataFrame, extreme_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    if len(age4_df):
        a = age4_df.copy()
        a.insert(0, "source_lens", "age_group4")
        rows.append(a)
    if len(extreme_df):
        e = extreme_df.copy()
        e.insert(0, "source_lens", "extreme_19_32_vs_50_77")
        rows.append(e)
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    if "metric" in out.columns:
        out["metric"] = pd.Categorical(out["metric"], categories=PRIMARY_METRIC_ORDER, ordered=True)
    if "source_lens" in out.columns:
        out["source_lens"] = pd.Categorical(out["source_lens"], categories=["age_group4", "extreme_19_32_vs_50_77"], ordered=True)
    out = out.sort_values([c for c in ["source_lens", "is_primary_metric", "metric"] if c in out.columns], ascending=[True, False, True]).reset_index(drop=True)
    if "metric" in out.columns:
        out["metric"] = out["metric"].astype(str)
    if "source_lens" in out.columns:
        out["source_lens"] = out["source_lens"].astype(str)
    return round_numeric(out)


def transform_bcr7_sensitivity_summary(df: pd.DataFrame) -> pd.DataFrame:
    out = sort_by_category(df.copy(), "scenario", SCENARIO_ORDER)
    return round_numeric(out)


def transform_bcr8_sensitivity_models(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out = sort_by_category(out, "scenario", SCENARIO_ORDER)
    out = sort_by_category(out, "age_lens", AGE_LENS_ORDER)
    if "metric" in out.columns:
        out["metric"] = pd.Categorical(out["metric"], categories=PRIMARY_METRIC_ORDER, ordered=True)
    out = out.sort_values([c for c in ["scenario", "age_lens", "is_primary_metric", "metric"] if c in out.columns], ascending=[True, True, False, True]).reset_index(drop=True)
    if "metric" in out.columns:
        out["metric"] = out["metric"].astype(str)
    return round_numeric(out)


def _get_row(df: pd.DataFrame, scenario: str, age_lens: str, metric: str) -> pd.Series | None:
    sub = df[(df["scenario"] == scenario) & (df["age_lens"] == age_lens) & (df["metric"] == metric)]
    if len(sub) == 0:
        return None
    return sub.iloc[0]


def build_bcr9_evidence_lock(
    primary_json: dict[str, Any],
    sensitivity_json: dict[str, Any],
    sens_models: pd.DataFrame,
) -> pd.DataFrame:
    metrics = ["normalized_shannon", "max_clone_fraction", "expanded_fraction_ge2"]
    statement_map = {
        "normalized_shannon": "Older donors show slightly lower proxy repertoire diversity.",
        "max_clone_fraction": "Older donors show slightly higher dominant proxy-clone fraction.",
        "expanded_fraction_ge2": "Older donors show slightly higher fraction of cells in expanded proxy clones.",
    }
    rows: list[dict[str, Any]] = []

    main_scenarios = [
        "primary_default",
        "strict_usable_definition",
        "primary_threshold_ge50",
        "downsampled30_mean",
    ]

    for metric in metrics:
        binary_dirs = []
        continuous_dirs = []
        for scenario in main_scenarios:
            row_bin = _get_row(sens_models, scenario, "binary_age_group2", metric)
            if row_bin is not None and pd.notna(row_bin.get("direction_old_vs_young")):
                binary_dirs.append(str(row_bin["direction_old_vs_young"]))
            row_cont = _get_row(sens_models, scenario, "continuous_age_years", metric)
            if row_cont is not None and pd.notna(row_cont.get("direction_continuous_age")):
                continuous_dirs.append(str(row_cont["direction_continuous_age"]))

        row_primary_bin = _get_row(sens_models, "primary_default", "binary_age_group2", metric)
        row_primary_cont = _get_row(sens_models, "primary_default", "continuous_age_years", metric)

        primary_binary_direction = None if row_primary_bin is None else row_primary_bin.get("direction_old_vs_young")
        primary_cont_direction = None if row_primary_cont is None else row_primary_cont.get("direction_continuous_age")

        binary_consistency_n = sum(1 for x in binary_dirs if x == primary_binary_direction and x not in {None, "NA", "no_change"})
        continuous_consistency_n = sum(1 for x in continuous_dirs if x == primary_cont_direction and x not in {None, "NA", "no_change"})

        binary_model_fdr = np.nan if row_primary_bin is None else row_primary_bin.get("model_fdr_bh_primary_metrics", np.nan)
        binary_mw_fdr = np.nan if row_primary_bin is None else row_primary_bin.get("mw_fdr_bh", np.nan)
        cont_model_fdr = np.nan if row_primary_cont is None else row_primary_cont.get("model_age_years_fdr_bh_primary_metrics", np.nan)
        cont_spearman_fdr = np.nan if row_primary_cont is None else row_primary_cont.get("spearman_fdr_bh", np.nan)

        if pd.notna(binary_model_fdr) and float(binary_model_fdr) < 0.05 and binary_consistency_n >= 3:
            support_level = "robust_supported"
        elif binary_consistency_n >= 3 and (
            (pd.notna(binary_mw_fdr) and float(binary_mw_fdr) < 0.05)
            or (pd.notna(cont_spearman_fdr) and float(cont_spearman_fdr) < 0.05)
        ):
            support_level = "directionally_supported_but_not_covariate_robust"
        else:
            support_level = "limited_or_inconclusive"

        rows.append(
            {
                "claim_id": f"Aim1_{metric}",
                "claim_type": "primary_metric",
                "metric": metric,
                "statement": statement_map[metric],
                "support_level": support_level,
                "primary_binary_direction": primary_binary_direction,
                "primary_binary_mw_fdr": binary_mw_fdr,
                "primary_binary_model_fdr_primary_metrics": binary_model_fdr,
                "primary_continuous_direction": primary_cont_direction,
                "primary_continuous_spearman_fdr": cont_spearman_fdr,
                "primary_continuous_model_fdr_primary_metrics": cont_model_fdr,
                "binary_direction_consistency_n_of_4": binary_consistency_n,
                "continuous_direction_consistency_n_of_4": continuous_consistency_n,
                "analysis_clone_id_mode": primary_json.get("analysis_clone_id_mode", ""),
                "important_caveat": primary_json.get("important_caveat", sensitivity_json.get("important_caveat", "")),
            }
        )

    rows.append(
        {
            "claim_id": "Aim1_overall",
            "claim_type": "overall_statement",
            "metric": "overall",
            "statement": "Aim 1 supports a modest, directionally consistent trend toward greater clonal concentration with older age, but the signal is not robust after covariate-adjusted multiple-testing correction under the current surrogate clone-ID framework.",
            "support_level": "bounded_result",
            "primary_binary_direction": "mixed_primary_metrics_same_biological_axis",
            "primary_binary_mw_fdr": np.nan,
            "primary_binary_model_fdr_primary_metrics": np.nan,
            "primary_continuous_direction": "mixed_primary_metrics_same_biological_axis",
            "primary_continuous_spearman_fdr": np.nan,
            "primary_continuous_model_fdr_primary_metrics": np.nan,
            "binary_direction_consistency_n_of_4": np.nan,
            "continuous_direction_consistency_n_of_4": np.nan,
            "analysis_clone_id_mode": primary_json.get("analysis_clone_id_mode", ""),
            "important_caveat": primary_json.get("important_caveat", sensitivity_json.get("important_caveat", "")),
        }
    )

    rows.append(
        {
            "claim_id": "Aim1_limitations",
            "claim_type": "did_not_show",
            "metric": "overall",
            "statement": "Aim 1 did not demonstrate a robust, covariate-adjusted, FDR-significant age effect across the primary clonality/diversity metrics, and it does not establish definitive true clonotype remodeling because explicit clone IDs and CDR3-level fields were not exposed in the observed AIDAv1 .obs schema.",
            "support_level": "locked_limitation",
            "primary_binary_direction": np.nan,
            "primary_binary_mw_fdr": np.nan,
            "primary_binary_model_fdr_primary_metrics": np.nan,
            "primary_continuous_direction": np.nan,
            "primary_continuous_spearman_fdr": np.nan,
            "primary_continuous_model_fdr_primary_metrics": np.nan,
            "binary_direction_consistency_n_of_4": np.nan,
            "continuous_direction_consistency_n_of_4": np.nan,
            "analysis_clone_id_mode": primary_json.get("analysis_clone_id_mode", ""),
            "important_caveat": primary_json.get("important_caveat", sensitivity_json.get("important_caveat", "")),
        }
    )

    return round_numeric(pd.DataFrame(rows))


# -------------------- README / MANIFEST --------------------
def build_manifest(table_specs: list[dict[str, str]]) -> pd.DataFrame:
    return pd.DataFrame(table_specs)


def write_readme(out_dir: Path, manifest_df: pd.DataFrame) -> None:
    lines = [
        "# Aim 1 BCR Supplementary Tables\n",
        "These tables were exported from Scripts 12, 13, and 14 for the AIDAv1 BCR clonality/diversity workflow.\n",
        "The current analysis uses `surrogate_chain_signature_mode` because the observed AIDAv1 `.obs` schema did not expose an explicit BCR clone ID or CDR3-level field.\n",
        "\n",
        "## What this export layer locks\n",
        "- the exact QC / cohort-construction summary from Script 12\n",
        "- the donor-level primary clonality/diversity outputs from Script 13\n",
        "- the sensitivity results from Script 14\n",
        "- an evidence-lock table that records both what Aim 1 did show and what it did not show\n",
        "\n",
        "## Table inventory\n",
    ]
    for row in manifest_df.itertuples(index=False):
        lines.append(
            f"- **{row.supplementary_table_id}** — {row.title}  \n"
            f"  Source: `{row.source_file}`  \n"
            f"  Output: `{row.output_csv}`\n"
        )
    (out_dir / "README_BCR_Aim1_tables.md").write_text("".join(lines), encoding="utf-8")


# -------------------- MAIN --------------------
def main() -> None:
    args = parse_args()
    setup_logging()

    root_dir = args.root_dir
    audit_dir = args.audit_dir
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    logging.info("Loading Aim 1 BCR outputs from %s and %s", audit_dir, root_dir)

    qc_json = read_json(audit_dir / "bcr_v1_qc_summary.json")
    primary_json = read_json(root_dir / "bcr_v1_primary_summary.json")
    sensitivity_json = read_json(root_dir / "bcr_v1_sensitivity_summary.json")

    donor_qc = load_table(audit_dir / "bcr_v1_donor_qc_table")
    donor_metrics_primary = load_table(root_dir / "bcr_v1_donor_metrics_primary")
    age_models_binary = load_table(root_dir / "bcr_v1_age_models_binary")
    age_models_continuous = load_table(root_dir / "bcr_v1_age_models_continuous")
    age_models_age4 = load_table(root_dir / "bcr_v1_age_models_age4")
    age_models_extreme = load_table(root_dir / "bcr_v1_age_models_extreme")
    sensitivity_scenario_summary = load_table(root_dir / "bcr_v1_sensitivity_scenario_summary")
    sensitivity_models = load_table(root_dir / "bcr_v1_sensitivity_models")

    table_bcr1 = build_bcr1_qc_summary(qc_json, primary_json, sensitivity_json)
    table_bcr2 = transform_bcr2_donor_qc(donor_qc)
    table_bcr3 = transform_bcr3_primary_metrics(donor_metrics_primary)
    table_bcr4 = transform_bcr4_binary(age_models_binary)
    table_bcr5 = transform_bcr5_continuous(age_models_continuous)
    table_bcr6 = build_bcr6_age4_and_extreme(age_models_age4, age_models_extreme)
    table_bcr7 = transform_bcr7_sensitivity_summary(sensitivity_scenario_summary)
    table_bcr8 = transform_bcr8_sensitivity_models(sensitivity_models)
    table_bcr9 = build_bcr9_evidence_lock(primary_json, sensitivity_json, sensitivity_models)

    tables: list[tuple[str, pd.DataFrame, str, str]] = [
        (
            "Supplementary Table BCR1",
            table_bcr1,
            "Supplementary_Table_BCR1_cohort_qc_and_schema_summary.csv",
            "QC and schema summary from Script 12 plus primary/sensitivity run metadata",
        ),
        (
            "Supplementary Table BCR2",
            table_bcr2,
            "Supplementary_Table_BCR2_donor_qc.csv",
            "Donor-level BCR QC and eligibility table",
        ),
        (
            "Supplementary Table BCR3",
            table_bcr3,
            "Supplementary_Table_BCR3_primary_donor_metrics.csv",
            "Primary donor-level clonality/diversity metrics",
        ),
        (
            "Supplementary Table BCR4",
            table_bcr4,
            "Supplementary_Table_BCR4_primary_binary_age_models.csv",
            "Primary binary age-group models from Script 13",
        ),
        (
            "Supplementary Table BCR5",
            table_bcr5,
            "Supplementary_Table_BCR5_primary_continuous_age_models.csv",
            "Primary continuous-age models from Script 13",
        ),
        (
            "Supplementary Table BCR6",
            table_bcr6,
            "Supplementary_Table_BCR6_primary_agegroup4_and_extreme_models.csv",
            "Primary age-group4 and extreme-bin models from Script 13",
        ),
        (
            "Supplementary Table BCR7",
            table_bcr7,
            "Supplementary_Table_BCR7_sensitivity_scenario_summary.csv",
            "Scenario-level sensitivity summary from Script 14",
        ),
        (
            "Supplementary Table BCR8",
            table_bcr8,
            "Supplementary_Table_BCR8_sensitivity_models.csv",
            "Metric-level sensitivity models across scenarios and age lenses",
        ),
        (
            "Supplementary Table BCR9",
            table_bcr9,
            "Supplementary_Table_BCR9_evidence_lock.csv",
            "Evidence-lock table recording what Aim 1 did and did not show",
        ),
    ]

    manifest_rows: list[dict[str, str]] = []
    workbook_path = out_dir / "Supplementary_Tables_BCR_Aim1.xlsx"
    writer = pd.ExcelWriter(workbook_path, engine="openpyxl") if args.write_xlsx else None
    try:
        for table_id, df, out_name, title in tables:
            out_path = out_dir / out_name
            save_csv(df, out_path)
            manifest_rows.append(
                {
                    "supplementary_table_id": table_id,
                    "title": title,
                    "source_file": "multiple upstream outputs",
                    "output_csv": out_name,
                    "n_rows": str(len(df)),
                    "n_columns": str(df.shape[1]),
                }
            )
            if writer is not None:
                df.to_excel(writer, sheet_name=safe_sheet_name(table_id), index=False)

        manifest_df = build_manifest(manifest_rows)
        manifest_path = out_dir / "Supplementary_Table_BCR_manifest.csv"
        save_csv(manifest_df, manifest_path)
        if writer is not None:
            manifest_df.to_excel(writer, sheet_name="BCR_manifest", index=False)
            writer.close()

        write_readme(out_dir, manifest_df)

        logging.info("Wrote %s supplementary tables to %s", len(tables), out_dir)
        logging.info("Manifest path: %s", manifest_path)
        if args.write_xlsx:
            logging.info("Workbook path: %s", workbook_path)

    finally:
        if writer is not None:
            try:
                writer.close()
            except Exception:
                pass


if __name__ == "__main__":
    main()