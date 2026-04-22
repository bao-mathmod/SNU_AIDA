#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Callable

import pandas as pd


DEFAULT_HARDENED_DIR = Path(
    "/mnt/18T/chibao/atlas/data/06_phase2_bcell_aim2_subtype_composition_hardened"
)
DEFAULT_HIGHCONF_DIR = Path(
    "/mnt/18T/chibao/atlas/data/06_phase2_bcell_aim2_subtype_composition_highconf"
)
DEFAULT_OUT_DIR = Path(
    "/mnt/18T/chibao/atlas/data/06_phase2_bcell_aim2_subtype_composition_hardened/tables"
)

AGE_ORDER = ["19_32", "33_40", "41_49", "50_77"]
LOCKED_SUBTYPE_ORDER = [
    "naive_B",
    "memory_B_IGHMhi",
    "memory_B_IGHMlo",
    "memory_B_unknown",
    "atypical_B",
    "B_unknown",
]
HIGHCONF_SUBTYPE_ORDER = [
    "naive_B",
    "memory_B_IGHMhi",
    "memory_B_IGHMlo",
    "atypical_B",
]
AGE_LENS_ORDER = ["continuous", "extreme_19_32_vs_50_77"]
ENDPOINT_ORDER = ["among_pbmc_all", "among_pbmc_no_platelet"]


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def read_parquet_required(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required parquet not found: {path}")
    return pd.read_parquet(path)


def sort_by_category(df: pd.DataFrame, column: str, order: list[str]) -> pd.DataFrame:
    if column not in df.columns:
        return df
    out = df.copy()
    out[column] = pd.Categorical(out[column], categories=order, ordered=True)
    return out.sort_values(column).reset_index(drop=True)


def add_common_flags(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "fdr_bh" in out.columns:
        out["fdr_lt_0_05"] = out["fdr_bh"].lt(0.05)
        out["fdr_lt_0_10"] = out["fdr_bh"].lt(0.10)
    if "pvalue" in out.columns:
        out["p_lt_0_05"] = out["pvalue"].lt(0.05)
    return out


def round_numeric(df: pd.DataFrame, decimals: int = 6) -> pd.DataFrame:
    out = df.copy()
    num_cols = out.select_dtypes(include=["number"]).columns.tolist()
    if num_cols:
        out[num_cols] = out[num_cols].round(decimals)
    return out


def transform_b6(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out = sort_by_category(out, "subtype", LOCKED_SUBTYPE_ORDER)
    out = sort_by_category(out, "age_group4", AGE_ORDER)
    out = out.sort_values(["subtype", "age_group4"]).reset_index(drop=True)
    return round_numeric(out)


def transform_b7(df: pd.DataFrame) -> pd.DataFrame:
    out = add_common_flags(df)
    out = sort_by_category(out, "subtype", LOCKED_SUBTYPE_ORDER)
    out = sort_by_category(out, "age_lens", AGE_LENS_ORDER)
    out = out.sort_values(["subtype", "age_lens"]).reset_index(drop=True)
    return round_numeric(out)


def transform_b8(df: pd.DataFrame) -> pd.DataFrame:
    out = add_common_flags(df)
    out = sort_by_category(out, "subtype", LOCKED_SUBTYPE_ORDER)
    out = sort_by_category(out, "age_lens", AGE_LENS_ORDER)
    out = out.sort_values(["subtype", "age_lens"]).reset_index(drop=True)
    return round_numeric(out)


def transform_b9(df: pd.DataFrame) -> pd.DataFrame:
    out = add_common_flags(df)
    out = sort_by_category(out, "subtype", LOCKED_SUBTYPE_ORDER)
    out = sort_by_category(out, "endpoint", ENDPOINT_ORDER)
    out = out.sort_values(["subtype", "endpoint"]).reset_index(drop=True)
    return round_numeric(out)


def transform_b10(df: pd.DataFrame) -> pd.DataFrame:
    out = add_common_flags(df)
    out = sort_by_category(out, "subtype", LOCKED_SUBTYPE_ORDER)
    out = out.sort_values(["subtype"]).reset_index(drop=True)
    return round_numeric(out)


def transform_b11(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["permanova_p_lt_0_05"] = out["permanova_pvalue"].lt(0.05)
    out["permdisp_p_lt_0_05"] = out["permdisp_pvalue"].lt(0.05)
    out = out.sort_values(["test_label"]).reset_index(drop=True)
    return round_numeric(out)


def transform_b12(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out = sort_by_category(out, "subtype", HIGHCONF_SUBTYPE_ORDER)
    out = sort_by_category(out, "age_group4", AGE_ORDER)
    out = out.sort_values(["subtype", "age_group4"]).reset_index(drop=True)
    return round_numeric(out)


def transform_b13(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out = sort_by_category(out, "subtype", HIGHCONF_SUBTYPE_ORDER)
    out = out.sort_values(["subtype"]).reset_index(drop=True)
    return round_numeric(out)


def transform_b14(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["permanova_p_lt_0_05"] = out["permanova_pvalue"].lt(0.05)
    out["permdisp_p_lt_0_05"] = out["permdisp_pvalue"].lt(0.05)
    out = out.sort_values(["test_label"]).reset_index(drop=True)
    return round_numeric(out)


def transform_b15(df: pd.DataFrame) -> pd.DataFrame:
    out = add_common_flags(df)
    out = sort_by_category(out, "age_lens", AGE_LENS_ORDER)
    out = out.sort_values(["age_lens"]).reset_index(drop=True)
    return round_numeric(out)


def safe_sheet_name(name: str) -> str:
    bad = set(r'[]:*?/\\')
    cleaned = "".join("_" if c in bad else c for c in name)
    return cleaned[:31]


def write_readme(out_dir: Path, manifest_df: pd.DataFrame) -> None:
    lines = [
        "# Aim 2 Supplementary Tables\n",
        "These tables were exported from the hardened and high-confidence Aim 2 parquet outputs.\n",
        "Each CSV corresponds to one manuscript supplementary table.\n",
        "\n",
        "## Table inventory\n",
    ]
    for row in manifest_df.itertuples(index=False):
        lines.append(
            f"- **{row.supplementary_table_id}** — {row.title}  \n"
            f"  Source: `{row.source_file}`  \n"
            f"  Output: `{row.output_csv}`\n"
        )
    (out_dir / "README_Aim2_supplementary_tables.md").write_text("".join(lines), encoding="utf-8")


def build_table_specs(hardened_dir: Path, highconf_dir: Path) -> list[dict[str, object]]:
    return [
        {
            "supplementary_table_id": "Supplementary Table B6",
            "title": "Full locked B-cell descriptive subtype composition across age groups",
            "source_file": hardened_dir / "aim2h_descriptive_agegroup4.parquet",
            "output_csv": "Table_B6_full_locked_descriptive_agegroup4.csv",
            "transform": transform_b6,
        },
        {
            "supplementary_table_id": "Supplementary Table B7",
            "title": "Full locked donor-conservative confirmation models (empirical-logit)",
            "source_file": hardened_dir / "aim2h_confirm_empirical_logit_models.parquet",
            "output_csv": "Table_B7_full_locked_confirm_empirical_logit_models.csv",
            "transform": transform_b7,
        },
        {
            "supplementary_table_id": "Supplementary Table B8",
            "title": "Full locked weighted-count screening models",
            "source_file": hardened_dir / "aim2h_screen_weighted_count_models.parquet",
            "output_csv": "Table_B8_full_locked_screen_weighted_count_models.csv",
            "transform": transform_b8,
        },
        {
            "supplementary_table_id": "Supplementary Table B9",
            "title": "PBMC-context secondary models",
            "source_file": hardened_dir / "aim2h_secondary_pbmc_models.parquet",
            "output_csv": "Table_B9_secondary_pbmc_models.csv",
            "transform": transform_b9,
        },
        {
            "supplementary_table_id": "Supplementary Table B10",
            "title": "Age × sex interaction models",
            "source_file": hardened_dir / "aim2h_interaction_models.parquet",
            "output_csv": "Table_B10_age_sex_interaction_models.csv",
            "transform": transform_b10,
        },
        {
            "supplementary_table_id": "Supplementary Table B11",
            "title": "Full locked global composition tests",
            "source_file": hardened_dir / "aim2h_global_composition_tests.parquet",
            "output_csv": "Table_B11_full_locked_global_composition_tests.csv",
            "transform": transform_b11,
        },
        {
            "supplementary_table_id": "Supplementary Table B12",
            "title": "High-confidence B-cell descriptive subtype composition across age groups",
            "source_file": highconf_dir / "aim2s_descriptive_agegroup4_highconf.parquet",
            "output_csv": "Table_B12_highconf_descriptive_agegroup4.csv",
            "transform": transform_b12,
        },
        {
            "supplementary_table_id": "Supplementary Table B13",
            "title": "High-confidence evidence summary",
            "source_file": highconf_dir / "aim2s_evidence_summary.parquet",
            "output_csv": "Table_B13_highconf_evidence_summary.csv",
            "transform": transform_b13,
        },
        {
            "supplementary_table_id": "Supplementary Table B14",
            "title": "High-confidence global composition tests",
            "source_file": highconf_dir / "aim2s_global_composition_tests.parquet",
            "output_csv": "Table_B14_highconf_global_composition_tests.csv",
            "transform": transform_b14,
        },
        {
            "supplementary_table_id": "Supplementary Table B15",
            "title": "Retention models for high-confidence B-cell fraction",
            "source_file": highconf_dir / "aim2s_retention_models.parquet",
            "output_csv": "Table_B15_highconf_retention_models.csv",
            "transform": transform_b15,
        },
    ]


def write_tables(
    hardened_dir: Path,
    highconf_dir: Path,
    out_dir: Path,
    write_xlsx: bool = False,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = build_table_specs(hardened_dir, highconf_dir)

    manifest_rows: list[dict[str, str]] = []
    exported_tables: list[tuple[str, pd.DataFrame]] = []

    for spec in specs:
        source_path = spec["source_file"]
        output_csv = out_dir / str(spec["output_csv"])
        transform: Callable[[pd.DataFrame], pd.DataFrame] = spec["transform"]  # type: ignore[assignment]

        logging.info("Reading %s", source_path)
        df = read_parquet_required(source_path)
        table_df = transform(df)
        table_df.to_csv(output_csv, index=False)
        logging.info("Wrote %s (%s rows x %s cols)", output_csv, len(table_df), len(table_df.columns))

        manifest_rows.append(
            {
                "supplementary_table_id": str(spec["supplementary_table_id"]),
                "title": str(spec["title"]),
                "source_file": str(source_path),
                "output_csv": output_csv.name,
                "n_rows": str(len(table_df)),
                "n_cols": str(len(table_df.columns)),
            }
        )
        exported_tables.append((str(spec["supplementary_table_id"]), table_df))

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(out_dir / "supplementary_tables_manifest.csv", index=False)
    write_readme(out_dir, manifest_df)
    logging.info("Wrote manifest and README")

    if write_xlsx:
        xlsx_path = out_dir / "Aim2_supplementary_tables_bundle.xlsx"
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
            manifest_df.to_excel(writer, sheet_name="Manifest", index=False)
            for table_id, table_df in exported_tables:
                table_df.to_excel(writer, sheet_name=safe_sheet_name(table_id), index=False)
        logging.info("Wrote workbook bundle: %s", xlsx_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create visible supplementary CSV tables for Aim 2 results."
    )
    parser.add_argument("--hardened-dir", type=Path, default=DEFAULT_HARDENED_DIR)
    parser.add_argument("--highconf-dir", type=Path, default=DEFAULT_HIGHCONF_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--write-xlsx",
        action="store_true",
        help="Also write a multi-sheet Excel workbook bundling all supplementary tables.",
    )
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    logging.info("=== Create Aim 2 supplementary tables ===")
    logging.info("Hardened dir: %s", args.hardened_dir)
    logging.info("High-confidence dir: %s", args.highconf_dir)
    logging.info("Output dir: %s", args.out_dir)
    write_tables(
        hardened_dir=args.hardened_dir,
        highconf_dir=args.highconf_dir,
        out_dir=args.out_dir,
        write_xlsx=bool(args.write_xlsx),
    )
    logging.info("Done.")


if __name__ == "__main__":
    main()