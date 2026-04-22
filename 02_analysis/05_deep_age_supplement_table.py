import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_INPUT_DIR = Path("/mnt/18T/chibao/atlas/data/04_phase1_age_deep")

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_INPUT_DIR = Path("/mnt/18T/chibao/atlas/data/04_phase1_age_deep")
DEFAULT_OUTPUT_DIR = DEFAULT_INPUT_DIR / "tables"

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
SEX_ORDER = ["female", "male"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create supplementary CSV tables for deep age analysis.")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_table(base_path: Path) -> pd.DataFrame:
    """Load a table from .parquet, .csv.gz, or .csv using the same base path."""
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
            try:
                return pd.read_parquet(path)
            except Exception as e:
                raise RuntimeError(
                    f"Found parquet input but could not read it: {path}\n"
                    f"Install pyarrow or fastparquet in your environment.\n"
                    f"Original error: {type(e).__name__}: {e}"
                )
        if suffixes.endswith(".csv.gz"):
            return pd.read_csv(path, compression="gzip")
        if suffixes.endswith(".csv"):
            return pd.read_csv(path)
    raise FileNotFoundError(f"Could not find table for base path: {base_path}")


def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def pct(n: int | float, d: int | float) -> float:
    return float(n) / float(d) * 100.0 if d else np.nan


def fmt_range(min_v: Any, max_v: Any) -> str:
    if pd.isna(min_v) or pd.isna(max_v):
        return "NA"
    return f"{int(min_v)}-{int(max_v)}"


def direction_from_effect(x: Any) -> str:
    if pd.isna(x):
        return "NA"
    x = float(x)
    if x > 0:
        return "higher_with_older_age"
    if x < 0:
        return "lower_with_older_age"
    return "no_direction"


def age_signal_label(effect: Any, fdr: Any, alpha: float = 0.05) -> str:
    if pd.isna(effect) or pd.isna(fdr):
        return "not_estimable"
    if float(fdr) >= alpha:
        return "not_robust_after_adjustment"
    return direction_from_effect(effect)


def significance_label(fdr: Any, alpha: float = 0.05) -> str:
    if pd.isna(fdr):
        return "not_estimable"
    return "significant" if float(fdr) < alpha else "not_significant"


def order_major(df: pd.DataFrame, col: str = "major_cell_type_refined") -> pd.DataFrame:
    if col in df.columns:
        df[col] = pd.Categorical(df[col], categories=MAJOR_CELL_ORDER, ordered=True)
        df = df.sort_values(col).reset_index(drop=True)
        df[col] = df[col].astype(str)
    return df


def add_rank_by_column(df: pd.DataFrame, col: str, rank_col: str) -> pd.DataFrame:
    out = df.copy()
    out[rank_col] = pd.to_numeric(out[col], errors="coerce").rank(method="dense", ascending=True)
    return out


def build_s1_cohort_characteristics(cohort: pd.DataFrame, summary: dict[str, Any]) -> pd.DataFrame:
    cohort = cohort.copy()
    total = int(cohort["donor_id"].nunique())

    rows: list[dict[str, Any]] = []

    def add_group_rows(panel: str, variable: str, series_name: str, categories: list[str] | None = None) -> None:
        if series_name not in cohort.columns:
            return
        subdf = cohort.copy()
        if categories is None:
            categories = [x for x in subdf[series_name].dropna().astype(str).unique().tolist()]
        for cat in categories:
            g = subdf[subdf[series_name].astype(str) == str(cat)].copy()
            n = int(g["donor_id"].nunique())
            rows.append(
                {
                    "panel": panel,
                    "variable": variable,
                    "category": cat,
                    "n_donors": n,
                    "pct_donors": round(pct(n, total), 3),
                    "median_age_years": round(pd.to_numeric(g["age_years"], errors="coerce").median(), 3) if len(g) else np.nan,
                    "min_age_years": pd.to_numeric(g["age_years"], errors="coerce").min() if len(g) else np.nan,
                    "max_age_years": pd.to_numeric(g["age_years"], errors="coerce").max() if len(g) else np.nan,
                    "age_range": fmt_range(
                        pd.to_numeric(g["age_years"], errors="coerce").min() if len(g) else np.nan,
                        pd.to_numeric(g["age_years"], errors="coerce").max() if len(g) else np.nan,
                    ),
                    "median_total_cells_all": round(pd.to_numeric(g.get("total_cells_all"), errors="coerce").median(), 3) if len(g) and "total_cells_all" in g.columns else np.nan,
                    "median_total_cells_no_platelet": round(pd.to_numeric(g.get("total_cells_no_platelet"), errors="coerce").median(), 3) if len(g) and "total_cells_no_platelet" in g.columns else np.nan,
                    "n_female": int((g["sex"].astype(str) == "female").sum()) if "sex" in g.columns else np.nan,
                    "n_male": int((g["sex"].astype(str) == "male").sum()) if "sex" in g.columns else np.nan,
                }
            )

    rows.append(
        {
            "panel": "Overall",
            "variable": "overall",
            "category": "all_included_donors",
            "n_donors": total,
            "pct_donors": 100.0,
            "median_age_years": round(pd.to_numeric(cohort["age_years"], errors="coerce").median(), 3),
            "min_age_years": pd.to_numeric(cohort["age_years"], errors="coerce").min(),
            "max_age_years": pd.to_numeric(cohort["age_years"], errors="coerce").max(),
            "age_range": fmt_range(
                pd.to_numeric(cohort["age_years"], errors="coerce").min(),
                pd.to_numeric(cohort["age_years"], errors="coerce").max(),
            ),
            "median_total_cells_all": round(pd.to_numeric(cohort.get("total_cells_all"), errors="coerce").median(), 3) if "total_cells_all" in cohort.columns else np.nan,
            "median_total_cells_no_platelet": round(pd.to_numeric(cohort.get("total_cells_no_platelet"), errors="coerce").median(), 3) if "total_cells_no_platelet" in cohort.columns else np.nan,
            "n_female": int((cohort["sex"].astype(str) == "female").sum()) if "sex" in cohort.columns else np.nan,
            "n_male": int((cohort["sex"].astype(str) == "male").sum()) if "sex" in cohort.columns else np.nan,
        }
    )

    add_group_rows("A", "age_group2", "age_group2", AGE2_ORDER)
    add_group_rows("B", "age_group4", "age_group4", AGE4_ORDER)
    add_group_rows("C", "sex", "sex", SEX_ORDER)
    add_group_rows("D", "self_reported_ethnicity", "self_reported_ethnicity")
    if "Country" in cohort.columns:
        add_group_rows("E", "Country", "Country")

    out = pd.DataFrame(rows)
    return out


def build_s2_binary_age(age2: pd.DataFrame) -> pd.DataFrame:
    keep = [
        "major_cell_type_refined",
        "n_donors",
        "n_young",
        "n_old",
        "median_young",
        "median_old",
        "delta_median_old_minus_young",
        "mw_pvalue",
        "mw_fdr_bh",
        "age_coef_old_vs_young",
        "age_pvalue_old_vs_young",
        "model_age_fdr_bh",
        "model_r2",
        "direction_old_vs_young",
        "model_status",
    ]
    out = age2[keep].copy()
    out = order_major(out)
    out["summary_interpretation"] = [age_signal_label(e, f) for e, f in zip(out["age_coef_old_vs_young"], out["model_age_fdr_bh"])]
    out = add_rank_by_column(out, "model_age_fdr_bh", "rank_by_adjusted_age_pvalue")
    return out


def build_s3_continuous_age(cont: pd.DataFrame) -> pd.DataFrame:
    keep = [
        "major_cell_type_refined",
        "n_donors",
        "spearman_r",
        "spearman_pvalue",
        "spearman_fdr_bh",
        "age_years_coef",
        "age_years_pvalue",
        "model_age_years_fdr_bh",
        "model_r2",
        "direction_continuous_age",
        "model_status",
    ]
    out = cont[keep].copy()
    out = order_major(out)
    out["summary_interpretation"] = [age_signal_label(e, f) for e, f in zip(out["age_years_coef"], out["model_age_years_fdr_bh"])]
    out = add_rank_by_column(out, "model_age_years_fdr_bh", "rank_by_adjusted_age_pvalue")
    return out


def build_s4a_agegroup4(age4: pd.DataFrame) -> pd.DataFrame:
    keep = [
        "major_cell_type_refined",
        "n_donors",
        "n_age_bins_present",
        "kruskal_pvalue",
        "kruskal_fdr_bh",
        "overall_agegroup4_model_pvalue",
        "overall_agegroup4_fdr_bh",
        "coef_33_40_vs_19_32",
        "pvalue_33_40_vs_19_32",
        "coef_41_49_vs_19_32",
        "pvalue_41_49_vs_19_32",
        "coef_50_77_vs_19_32",
        "pvalue_50_77_vs_19_32",
        "oldest_vs_youngest_coef",
        "oldest_vs_youngest_pvalue",
        "oldest_vs_youngest_fdr_bh",
        "model_r2",
        "model_status",
    ]
    out = age4[keep].copy()
    out = order_major(out)
    out["overall_model_significance"] = out["overall_agegroup4_fdr_bh"].map(significance_label)
    out["oldest_vs_youngest_interpretation"] = [age_signal_label(e, f) for e, f in zip(out["oldest_vs_youngest_coef"], out["oldest_vs_youngest_fdr_bh"])]
    out = add_rank_by_column(out, "overall_agegroup4_fdr_bh", "rank_by_overall_agegroup4_fdr")
    return out


def build_s4b_extreme(extreme: pd.DataFrame) -> pd.DataFrame:
    keep = [
        "major_cell_type_refined",
        "n_donors",
        "n_19_32",
        "n_50_77",
        "mw_pvalue",
        "mw_fdr_bh",
        "extreme_age_coef_50_77_vs_19_32",
        "extreme_age_pvalue_50_77_vs_19_32",
        "model_extreme_age_fdr_bh",
        "model_r2",
        "direction_extreme_age",
        "model_status",
    ]
    out = extreme[keep].copy()
    out = order_major(out)
    out["summary_interpretation"] = [age_signal_label(e, f) for e, f in zip(out["extreme_age_coef_50_77_vs_19_32"], out["model_extreme_age_fdr_bh"])]
    out = add_rank_by_column(out, "model_extreme_age_fdr_bh", "rank_by_adjusted_extreme_age_fdr")
    return out


def build_s5_evidence(evidence: pd.DataFrame) -> pd.DataFrame:
    out = evidence.copy()
    out = order_major(out)

    fdr_cols = {
        "binary_age": "model_age_fdr_bh",
        "continuous_age": "model_age_years_fdr_bh",
        "agegroup4_overall": "overall_agegroup4_fdr_bh",
        "oldest_vs_youngest": "oldest_vs_youngest_fdr_bh",
        "extreme_50_77_vs_19_32": "model_extreme_age_fdr_bh",
        "age_x_sex_interaction": "interaction_fdr_bh",
    }

    best_lens = []
    best_fdr = []
    for _, row in out.iterrows():
        pairs = []
        for label, col in fdr_cols.items():
            val = pd.to_numeric(row.get(col), errors="coerce")
            if pd.notna(val):
                pairs.append((label, float(val)))
        if not pairs:
            best_lens.append("NA")
            best_fdr.append(np.nan)
        else:
            label, value = sorted(pairs, key=lambda x: x[1])[0]
            best_lens.append(label)
            best_fdr.append(value)

    out["best_supported_age_lens"] = best_lens
    out["best_supported_fdr"] = best_fdr
    out["overall_rank_by_best_fdr"] = pd.to_numeric(out["best_supported_fdr"], errors="coerce").rank(method="dense", ascending=True)

    def concise_summary(row: pd.Series) -> str:
        concord = row.get("direction_concordance_across_age_lenses", "NA")
        best = row.get("best_supported_age_lens", "NA")
        fdr = row.get("best_supported_fdr", np.nan)
        if pd.isna(fdr):
            return f"no_estimable_signal; concordance={concord}"
        return f"best_lens={best}; best_fdr={fdr:.3g}; concordance={concord}"

    out["summary_interpretation"] = out.apply(concise_summary, axis=1)
    return out


def build_s6a_interaction(interaction: pd.DataFrame) -> pd.DataFrame:
    keep = [
        "major_cell_type_refined",
        "n_donors",
        "n_sexes",
        "sex_levels",
        "interaction_coef",
        "interaction_pvalue",
        "interaction_fdr_bh",
        "interaction_direction",
        "model_r2",
        "model_status",
    ]
    out = interaction[keep].copy()
    out = order_major(out)
    out["summary_interpretation"] = [age_signal_label(e, f) for e, f in zip(out["interaction_coef"], out["interaction_fdr_bh"])]
    out = add_rank_by_column(out, "interaction_fdr_bh", "rank_by_interaction_fdr")
    return out


def build_s6bc_stratified_sex(strat_sex: pd.DataFrame, cohort: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = strat_sex.copy()
    if "strata_value" in base.columns:
        base["strata_value"] = base["strata_value"].astype(str)

    sex_age_meta = (
        cohort.groupby("sex", dropna=False)
        .agg(
            age_min=("age_years", "min"),
            age_max=("age_years", "max"),
        )
        .reset_index()
        .rename(columns={"sex": "strata_value"})
    )

    keep = [
        "major_cell_type_refined",
        "strata_value",
        "n_donors",
        "spearman_r",
        "spearman_pvalue",
        "spearman_fdr_bh",
        "age_years_coef",
        "age_years_pvalue",
        "model_age_years_fdr_bh",
        "model_r2",
        "direction_continuous_age",
        "model_status",
    ]

    out = base[keep].merge(sex_age_meta, on="strata_value", how="left")
    out["age_range"] = out.apply(lambda r: fmt_range(r["age_min"], r["age_max"]), axis=1)
    out["summary_interpretation"] = [age_signal_label(e, f) for e, f in zip(out["age_years_coef"], out["model_age_years_fdr_bh"])]

    female = out[out["strata_value"] == "female"].copy()
    male = out[out["strata_value"] == "male"].copy()
    female = order_major(female)
    male = order_major(male)
    female = add_rank_by_column(female, "model_age_years_fdr_bh", "rank_within_female_by_fdr")
    male = add_rank_by_column(male, "model_age_years_fdr_bh", "rank_within_male_by_fdr")
    return female, male


def build_s7_stratified_ethnicity(strat_eth: pd.DataFrame, cohort: pd.DataFrame) -> pd.DataFrame:
    base = strat_eth.copy()
    base["strata_value"] = base["strata_value"].astype(str)

    meta = (
        cohort.groupby("self_reported_ethnicity", dropna=False)
        .agg(
            n_donors_ethnicity=("donor_id", "nunique"),
            age_min=("age_years", "min"),
            age_max=("age_years", "max"),
            n_young_under50=("age_group2", lambda x: (x.astype(str) == "young_under50").sum()),
            n_old_50plus=("age_group2", lambda x: (x.astype(str) == "old_50plus").sum()),
        )
        .reset_index()
        .rename(columns={"self_reported_ethnicity": "strata_value"})
    )

    keep = [
        "major_cell_type_refined",
        "strata_value",
        "n_donors",
        "spearman_r",
        "spearman_pvalue",
        "spearman_fdr_bh",
        "age_years_coef",
        "age_years_pvalue",
        "model_age_years_fdr_bh",
        "model_r2",
        "direction_continuous_age",
        "model_status",
    ]

    out = base[keep].merge(meta, on="strata_value", how="left")
    out["age_range"] = out.apply(lambda r: fmt_range(r["age_min"], r["age_max"]), axis=1)

    def note(row: pd.Series) -> str:
        n_old = pd.to_numeric(row.get("n_old_50plus"), errors="coerce")
        if pd.isna(n_old):
            return "NA"
        if n_old == 0:
            return "no_older_donors_in_stratum"
        if n_old < 5:
            return "interpret_cautiously_very_few_older_donors"
        if n_old < 10:
            return "interpret_cautiously_limited_older_donor_count"
        return "age_range_adequate_for_within_ethnicity_summary"

    out["interpretation_note"] = out.apply(note, axis=1)
    out["summary_interpretation"] = [age_signal_label(e, f) for e, f in zip(out["age_years_coef"], out["model_age_years_fdr_bh"])]
    out = out.sort_values(["strata_value", "major_cell_type_refined"]).reset_index(drop=True)
    out["rank_within_ethnicity_by_fdr"] = out.groupby("strata_value")["model_age_years_fdr_bh"].rank(method="dense", ascending=True)
    return out


def build_manifest(output_dir: Path) -> pd.DataFrame:
    rows = [
        {"supplementary_table": "S1", "filename": "Supplementary_Table_S1_cohort_characteristics.csv", "purpose": "Cohort structure and donor demographics used in the age analysis."},
        {"supplementary_table": "S2", "filename": "Supplementary_Table_S2_binary_age_group_comparison.csv", "purpose": "Young-vs-old donor-level major-cell comparison."},
        {"supplementary_table": "S3", "filename": "Supplementary_Table_S3_continuous_age_regression.csv", "purpose": "Continuous-age donor-level major-cell regression results."},
        {"supplementary_table": "S4A", "filename": "Supplementary_Table_S4A_agegroup4_overall_model.csv", "purpose": "Four-bin age-group overall model and contrasts."},
        {"supplementary_table": "S4B", "filename": "Supplementary_Table_S4B_oldest_vs_youngest_contrast.csv", "purpose": "Extreme-bin 50-77 vs 19-32 comparison."},
        {"supplementary_table": "S5", "filename": "Supplementary_Table_S5_cross_model_evidence_synthesis.csv", "purpose": "Cross-model ranking and concordance of age signals."},
        {"supplementary_table": "S6A", "filename": "Supplementary_Table_S6A_age_sex_interaction.csv", "purpose": "Age-by-sex interaction tests."},
        {"supplementary_table": "S6B", "filename": "Supplementary_Table_S6B_female_only_continuous_age.csv", "purpose": "Female-only continuous-age slopes."},
        {"supplementary_table": "S6C", "filename": "Supplementary_Table_S6C_male_only_continuous_age.csv", "purpose": "Male-only continuous-age slopes."},
        {"supplementary_table": "S7", "filename": "Supplementary_Table_S7_ethnicity_stratified_continuous_age.csv", "purpose": "Ethnicity-stratified continuous-age slopes with age-range notes."},
    ]
    return pd.DataFrame(rows)


def write_readme(output_dir: Path) -> None:
    text = f"""Supplementary tables for the deep age analysis
================================================

Directory
---------
{output_dir}

This directory contains CSV supplementary tables generated from the deep age
analysis outputs.

Table mapping
-------------
S1   Cohort characteristics and donor structure
S2   Binary age-group comparison (young_under50 vs old_50plus)
S3   Continuous-age regression results
S4A  Four-bin age-group overall model and coefficients vs 19_32
S4B  Extreme-bin contrast (50_77 vs 19_32)
S5   Cross-model evidence synthesis and ranking
S6A  Age-by-sex interaction model
S6B  Female-only continuous-age models
S6C  Male-only continuous-age models
S7   Ethnicity-stratified continuous-age models

Example
-------
If pDC is the strongest aging signal, you should see it rank near the top of:
- Supplementary_Table_S2_binary_age_group_comparison.csv
- Supplementary_Table_S3_continuous_age_regression.csv
- Supplementary_Table_S4B_oldest_vs_youngest_contrast.csv
- Supplementary_Table_S5_cross_model_evidence_synthesis.csv
"""
    (output_dir / "README_supplementary_tables.txt").write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = read_json(input_dir / "age_deep_summary.json")
    cohort = load_table(input_dir / "age_deep_cohort_used")
    age2 = load_table(input_dir / "age_deep_stats_agegroup2_primary_all_cells")
    cont = load_table(input_dir / "age_deep_stats_continuous_primary_all_cells")
    age4 = load_table(input_dir / "age_deep_stats_agegroup4_primary_all_cells")
    extreme = load_table(input_dir / "age_deep_stats_extreme_19_32_vs_50_77_primary_all_cells")
    evidence = load_table(input_dir / "age_deep_evidence_summary_primary_all_cells")
    interaction = load_table(input_dir / "age_deep_stats_age_sex_interaction_primary_all_cells")
    strat_sex = load_table(input_dir / "age_deep_stats_stratified_by_sex_primary_all_cells")
    strat_eth = load_table(input_dir / "age_deep_stats_stratified_by_ethnicity_primary_all_cells")

    # Build tables
    s1 = build_s1_cohort_characteristics(cohort, summary)
    s2 = build_s2_binary_age(age2)
    s3 = build_s3_continuous_age(cont)
    s4a = build_s4a_agegroup4(age4)
    s4b = build_s4b_extreme(extreme)
    s5 = build_s5_evidence(evidence)
    s6a = build_s6a_interaction(interaction)
    s6b, s6c = build_s6bc_stratified_sex(strat_sex, cohort)
    s7 = build_s7_stratified_ethnicity(strat_eth, cohort)
    manifest = build_manifest(output_dir)

    # Save tables
    save_csv(s1, output_dir / "Supplementary_Table_S1_cohort_characteristics.csv")
    save_csv(s2, output_dir / "Supplementary_Table_S2_binary_age_group_comparison.csv")
    save_csv(s3, output_dir / "Supplementary_Table_S3_continuous_age_regression.csv")
    save_csv(s4a, output_dir / "Supplementary_Table_S4A_agegroup4_overall_model.csv")
    save_csv(s4b, output_dir / "Supplementary_Table_S4B_oldest_vs_youngest_contrast.csv")
    save_csv(s5, output_dir / "Supplementary_Table_S5_cross_model_evidence_synthesis.csv")
    save_csv(s6a, output_dir / "Supplementary_Table_S6A_age_sex_interaction.csv")
    save_csv(s6b, output_dir / "Supplementary_Table_S6B_female_only_continuous_age.csv")
    save_csv(s6c, output_dir / "Supplementary_Table_S6C_male_only_continuous_age.csv")
    save_csv(s7, output_dir / "Supplementary_Table_S7_ethnicity_stratified_continuous_age.csv")
    save_csv(manifest, output_dir / "Supplementary_Table_manifest.csv")
    write_readme(output_dir)

    print("Done. Supplementary tables written to:")
    print(output_dir)
    print("\nFiles created:")
    for row in manifest.to_dict(orient="records"):
        print(f"- {row['filename']}")
    print("- README_supplementary_tables.txt")
    print("- Supplementary_Table_manifest.csv")


if __name__ == "__main__":
    main()