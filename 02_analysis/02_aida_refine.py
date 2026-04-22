import json
import logging
import re
from pathlib import Path
from typing import Any

import pandas as pd

PHASE0_DIR = Path('/mnt/18T/chibao/atlas/data/00_phase0')
OUT_DIR = Path('/mnt/18T/chibao/atlas/data/00_phase0_5')

MIN_TOTAL_CELLS_STEP1_PAPER = 800
MIN_B_CELLS_STEP2 = 100
EXCLUDE_LIKELY_CONTROLS_BY_DEFAULT = True
FORCE_CONTROL_DONORS: set[str] = set()
FORCE_KEEP_DONORS: set[str] = set()
KNOWN_CONTROL_LOT_IDS = {
    '3038099', '3038016', '3038097', '3038306', '3030004'
}
MIN_CELLS_TO_ESCALATE_UNRESOLVED = 100
MAJOR_CELL_ORDER = [
    'B_cell',
    'HSPC',
    'Myeloid',
    'NK_cell',
    'Plasma',
    'pDC',
    'Platelet',
    'T_cell',
    'Other_or_review',
]
EXACT_FINE_TO_MAJOR = {
    'naive_B': 'B_cell',
    'memory_B_IGHMhi': 'B_cell',
    'memory_B_IGHMlo': 'B_cell',
    'memory_B_unknown': 'B_cell',
    'atypical_B': 'B_cell',
    'B_unknown': 'B_cell',

    'Platelet': 'Platelet',
    'CD34_HSPC': 'HSPC',
    'CD16+_NK': 'NK_cell',
    'MAIT': 'T_cell',
    'gdT_GZMKhi': 'T_cell',
    'dnT': 'T_cell',
    'T_unknown': 'T_cell',
    'cDC1': 'Myeloid',
    'cDC2': 'Myeloid',
    'DC_SIGLEC6hi': 'pDC',
}


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    )


def first_non_null(x: pd.Series) -> Any:
    x = x.dropna()
    return x.iloc[0] if not x.empty else pd.NA


def save_table(df: pd.DataFrame, path_no_suffix: Path) -> Path:
    path_no_suffix.parent.mkdir(parents=True, exist_ok=True)
    try:
        out = path_no_suffix.with_suffix('.parquet')
        df.to_parquet(out, index=False)
        return out
    except Exception:
        out = path_no_suffix.with_suffix('.csv.gz')
        df.to_csv(out, index=False, compression='gzip')
        return out


def load_table(path_no_suffix: Path) -> pd.DataFrame:
    pq = path_no_suffix.with_suffix('.parquet')
    csv = path_no_suffix.with_suffix('.csv.gz')
    if pq.exists():
        return pd.read_parquet(pq)
    if csv.exists():
        return pd.read_csv(csv)
    raise FileNotFoundError(f'Could not find {pq} or {csv}')


def normalize_string_series(s: pd.Series) -> pd.Series:
    return s.astype('string').str.strip()


def refine_major_cell_type(label: Any) -> str:
    if pd.isna(label):
        return 'Other_or_review'
    raw = str(label).strip()
    if raw in EXACT_FINE_TO_MAJOR:
        return EXACT_FINE_TO_MAJOR[raw]
    s = raw.lower()
    if re.search(r'(?:^|[_\-])b(?:$|[_\-])|\bb cell\b|naive_b|memory_b|atypical_b|^b_unknown$', s):
        return 'B_cell'
    if re.search(r'plasma|plasmablast|asma_cell', s):
        return 'Plasma'
    if re.search(r'platelet|megakary|itga2b|pf4|ppbp|tubb1', s):
        return 'Platelet'
    if re.search(r'cd34|hspc|stem|progenitor|^hsc$', s):
        return 'HSPC'
    if re.search(r'\bpdc\b|plasmacytoid|siglec6|asdc|axl\+?siglec6', s):
        return 'pDC'
    if re.search(r'cdc1|cdc2|dendritic|monocyte|macrophage|myeloid|neutrophil|mast', s):
        return 'Myeloid'
    if re.search(r'\bnk\b|natural killer|\bilc\b|^gzmbhi$', s):
        return 'NK_cell'
    if re.search(r'\bmait\b|\bdnt\b|\bgdt\b|gamma.?delta|\btreg\b|\btfh\b|\bcd4\b|\bcd8\b|naive_t|memory_t|cytotoxic_t|^t$|t_unknown', s):
        return 'T_cell'
    if 't_' in s or '_t' in s or '+_t' in s:
        return 'T_cell'
    return 'Other_or_review'


def add_control_flags(donor_df: pd.DataFrame) -> pd.DataFrame:
    df = donor_df.copy()
    donor_str = df['donor_id'].astype('string').fillna('')
    ethnicity = df.get('self_reported_ethnicity', pd.Series(pd.NA, index=df.index)).astype('string').str.strip()
    country = df.get('Country', pd.Series(pd.NA, index=df.index)).astype('string').str.strip()
    df['control_by_force_list'] = donor_str.isin(FORCE_CONTROL_DONORS)
    df['keep_by_force_list'] = donor_str.isin(FORCE_KEEP_DONORS)
    df['control_by_lonza_prefix'] = donor_str.str.contains(r'lonza', case=False, na=False)
    df['control_by_known_lot'] = donor_str.str.extract(r'(\d{7})', expand=False).isin(KNOWN_CONTROL_LOT_IDS)
    df['control_by_european_ethnicity'] = ethnicity.str.fullmatch(r'european', case=False, na=False)
    df['control_by_missing_country_and_european'] = country.isna() & df['control_by_european_ethnicity']
    df['likely_control'] = (
        df['control_by_force_list']
        | df['control_by_lonza_prefix']
        | df['control_by_known_lot']
        | df['control_by_european_ethnicity']
        | df['control_by_missing_country_and_european']
    )
    df.loc[df['keep_by_force_list'], 'likely_control'] = False
    reason_cols = [
        'control_by_force_list',
        'control_by_lonza_prefix',
        'control_by_known_lot',
        'control_by_european_ethnicity',
        'control_by_missing_country_and_european',
        'keep_by_force_list',
    ]
    df['control_flag_reason'] = df[reason_cols].apply(
        lambda row: ';'.join(col for col, val in row.items() if bool(val)) if row.any() else '',
        axis=1,
    )
    return df


def build_fine_mapping_table(meta: pd.DataFrame) -> pd.DataFrame:
    fine = (
        meta.groupby('author_cell_type', observed=False, dropna=False)
        .agg(
            n_cells=('cell_id', 'size'),
            n_donors=('donor_id', 'nunique'),
            major_cell_type_phase0=('major_cell_type', first_non_null),
            major_cell_type_refined=('major_cell_type_refined', first_non_null),
        )
        .reset_index()
        .sort_values(['n_cells', 'author_cell_type'], ascending=[False, True])
        .reset_index(drop=True)
    )
    fine['changed_from_phase0'] = fine['major_cell_type_phase0'] != fine['major_cell_type_refined']
    fine['needs_manual_review'] = fine['major_cell_type_refined'].eq('Other_or_review')
    return fine


def build_donor_major_counts(meta: pd.DataFrame, major_col: str) -> pd.DataFrame:
    counts = (
        meta.groupby(['donor_id', major_col], observed=False, dropna=False)
        .size()
        .rename('n_cells')
        .reset_index()
        .pivot(index='donor_id', columns=major_col, values='n_cells')
        .fillna(0)
        .astype(int)
        .reset_index()
    )
    for col in MAJOR_CELL_ORDER:
        if col not in counts.columns:
            counts[col] = 0
    counts = counts[['donor_id'] + MAJOR_CELL_ORDER]
    return counts


def main() -> None:
    setup_logging()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    logging.info('Loading Phase 0 outputs from %s', PHASE0_DIR)
    meta = load_table(PHASE0_DIR / 'phase0_cell_metadata_enriched')
    donor_master_prev = load_table(PHASE0_DIR / 'phase0_donor_master_table')
    donor_consistency = load_table(PHASE0_DIR / 'phase0_donor_consistency_report')

    # Basic normalization.
    meta = meta.copy()
    for col in ['cell_id', 'donor_id', 'author_cell_type', 'major_cell_type', 'sex', 'self_reported_ethnicity', 'Country', 'age_group2', 'age_group4', 'development_stage']:
        if col in meta.columns:
            meta[col] = normalize_string_series(meta[col])

    # Refine major cell types.
    logging.info('Refining major cell type mapping from author_cell_type labels')
    meta['major_cell_type_refined'] = meta['author_cell_type'].map(refine_major_cell_type)

    fine_map = build_fine_mapping_table(meta)
    unresolved = fine_map[fine_map['needs_manual_review']].copy()
    unresolved_high = unresolved[unresolved['n_cells'] >= MIN_CELLS_TO_ESCALATE_UNRESOLVED].copy()

    donor_major_refined = build_donor_major_counts(meta, 'major_cell_type_refined')

    # Donor-level metadata and QC flags.
    donor_meta = (
        meta.groupby('donor_id', observed=False, dropna=False)
        .agg(
            development_stage=('development_stage', first_non_null),
            age_years=('age_years', first_non_null),
            age_group2=('age_group2', first_non_null),
            age_group4=('age_group4', first_non_null),
            sex=('sex', first_non_null),
            self_reported_ethnicity=('self_reported_ethnicity', first_non_null),
            Country=('Country', first_non_null) if 'Country' in meta.columns else ('donor_id', lambda _: pd.NA),
            total_cells_all=('cell_id', 'size'),
        )
        .reset_index()
    )

    donor_master = donor_meta.merge(donor_consistency, on='donor_id', how='left')
    donor_master = donor_master.merge(donor_major_refined, on='donor_id', how='left')

    # Keep the Phase 0 readiness columns if available for traceability.
    prev_cols_keep = [
        c for c in donor_master_prev.columns
        if c in {
            'step1_ready', 'step2_ready', 'step3_ready',
            'has_bcr_metadata', 'n_bcr_cells', 'n_b_cells',
            'metadata_complete', 'has_metadata_inconsistency'
        }
    ]
    if prev_cols_keep:
        donor_master = donor_master.merge(
            donor_master_prev[['donor_id'] + prev_cols_keep].drop_duplicates('donor_id'),
            on='donor_id',
            how='left',
            suffixes=('', '_phase0')
        )

    # Harmonize B-cell counts from refined mapping.
    donor_master['n_b_cells_refined'] = donor_master['B_cell'].fillna(0).astype(int)
    donor_master['n_platelet_cells_refined'] = donor_master['Platelet'].fillna(0).astype(int)
    donor_master['total_cells_no_platelet'] = donor_master['total_cells_all'] - donor_master['n_platelet_cells_refined']

    # Metadata completeness for Phase 1.
    required_meta_cols = ['development_stage', 'age_years', 'age_group2', 'age_group4', 'sex', 'self_reported_ethnicity']
    donor_master['metadata_complete_phase0_5'] = donor_master[required_meta_cols].notna().all(axis=1)

    inconsistency_cols = [c for c in donor_master.columns if c.startswith('n_') and c not in {'n_b_cells_refined', 'n_platelet_cells_refined'}]
    if 'has_metadata_inconsistency' not in donor_master.columns:
        donor_master['has_metadata_inconsistency'] = donor_master[[
            c for c in ['n_development_stage', 'n_age_years', 'n_age_group2', 'n_age_group4', 'n_sex', 'n_ethnicity', 'n_country']
            if c in donor_master.columns
        ]].gt(1).any(axis=1)

    donor_master = add_control_flags(donor_master)

    donor_master['paper_like_step1_ready_all_cells'] = (
        donor_master['metadata_complete_phase0_5']
        & ~donor_master['has_metadata_inconsistency'].fillna(False)
        & (donor_master['total_cells_all'] >= MIN_TOTAL_CELLS_STEP1_PAPER)
    )
    donor_master['paper_like_step1_ready_no_platelet'] = (
        donor_master['metadata_complete_phase0_5']
        & ~donor_master['has_metadata_inconsistency'].fillna(False)
        & (donor_master['total_cells_no_platelet'] >= MIN_TOTAL_CELLS_STEP1_PAPER)
    )
    donor_master['paper_like_step2_ready_bcells'] = (
        donor_master['paper_like_step1_ready_no_platelet']
        & (donor_master['n_b_cells_refined'] >= MIN_B_CELLS_STEP2)
    )

    donor_master['phase1_include_default'] = donor_master['paper_like_step1_ready_no_platelet']
    donor_master['phase2_include_default'] = donor_master['paper_like_step2_ready_bcells']
    if EXCLUDE_LIKELY_CONTROLS_BY_DEFAULT:
        donor_master['phase1_include_default'] &= ~donor_master['likely_control']
        donor_master['phase2_include_default'] &= ~donor_master['likely_control']

    # Default analysis cohort table.
    analysis_cohort_default = donor_master.loc[
        donor_master['phase1_include_default']
    ].copy().sort_values(['self_reported_ethnicity', 'Country', 'age_years', 'donor_id'])

    # Save cell-level metadata with refined major labels.
    meta_out_cols = [
        c for c in [
            'cell_id', 'donor_id', 'development_stage', 'age_years', 'age_group2', 'age_group4',
            'sex', 'self_reported_ethnicity', 'Country', 'author_cell_type',
            'major_cell_type', 'major_cell_type_refined', 'is_b_cell', 'has_bcr_metadata'
        ] if c in meta.columns
    ]
    saved_paths: dict[str, str] = {}
    saved_paths['cell_metadata_refined'] = str(save_table(meta[meta_out_cols].copy(), OUT_DIR / 'phase0_5_cell_metadata_refined'))
    saved_paths['fine_to_major_mapping'] = str(save_table(fine_map, OUT_DIR / 'phase0_5_fine_to_major_mapping'))
    saved_paths['unresolved_fine_celltypes'] = str(save_table(unresolved, OUT_DIR / 'phase0_5_unresolved_fine_celltypes'))
    saved_paths['unresolved_fine_celltypes_high_priority'] = str(save_table(unresolved_high, OUT_DIR / 'phase0_5_unresolved_fine_celltypes_high_priority'))
    saved_paths['donor_major_cell_counts_refined'] = str(save_table(donor_major_refined, OUT_DIR / 'phase0_5_donor_major_cell_counts_refined'))
    saved_paths['donor_master_refined'] = str(save_table(donor_master, OUT_DIR / 'phase0_5_donor_master_refined'))
    saved_paths['control_donor_flags'] = str(save_table(
        donor_master[[
            'donor_id', 'self_reported_ethnicity', 'Country', 'likely_control', 'control_flag_reason',
            'control_by_force_list', 'keep_by_force_list', 'control_by_lonza_prefix',
            'control_by_known_lot', 'control_by_european_ethnicity', 'control_by_missing_country_and_european'
        ]].copy(),
        OUT_DIR / 'phase0_5_control_donor_flags'
    ))
    saved_paths['analysis_cohort_default'] = str(save_table(analysis_cohort_default, OUT_DIR / 'phase0_5_analysis_cohort_default'))

    summary = {
        'input_phase0_dir': str(PHASE0_DIR),
        'n_cells': int(len(meta)),
        'n_donors_total': int(donor_master['donor_id'].nunique()),
        'major_cell_type_counts_phase0': (
            meta['major_cell_type'].value_counts(dropna=False).to_dict() if 'major_cell_type' in meta.columns else {}
        ),
        'major_cell_type_counts_refined': meta['major_cell_type_refined'].value_counts(dropna=False).to_dict(),
        'n_unresolved_fine_celltypes': int(len(unresolved)),
        'n_unresolved_fine_celltypes_high_priority': int(len(unresolved_high)),
        'n_cells_unresolved_total': int(unresolved['n_cells'].sum()) if not unresolved.empty else 0,
        'n_likely_controls': int(donor_master['likely_control'].sum()),
        'likely_control_donors': donor_master.loc[donor_master['likely_control'], 'donor_id'].astype(str).tolist(),
        'n_phase1_default_donors': int(donor_master['phase1_include_default'].sum()),
        'n_phase2_default_donors': int(donor_master['phase2_include_default'].sum()),
        'n_paper_like_step1_ready_all_cells': int(donor_master['paper_like_step1_ready_all_cells'].sum()),
        'n_paper_like_step1_ready_no_platelet': int(donor_master['paper_like_step1_ready_no_platelet'].sum()),
        'n_paper_like_step2_ready_bcells': int(donor_master['paper_like_step2_ready_bcells'].sum()),
        'thresholds': {
            'MIN_TOTAL_CELLS_STEP1_PAPER': MIN_TOTAL_CELLS_STEP1_PAPER,
            'MIN_B_CELLS_STEP2': MIN_B_CELLS_STEP2,
            'MIN_CELLS_TO_ESCALATE_UNRESOLVED': MIN_CELLS_TO_ESCALATE_UNRESOLVED,
            'EXCLUDE_LIKELY_CONTROLS_BY_DEFAULT': EXCLUDE_LIKELY_CONTROLS_BY_DEFAULT,
        },
        'saved_paths': saved_paths,
    }

    summary_path = OUT_DIR / 'phase0_5_summary.json'
    summary_path.write_text(json.dumps(summary, indent=2))
    saved_paths['summary_json'] = str(summary_path)

    logging.info('Phase 0.5 complete.')
    logging.info('Total donors: %d', donor_master['donor_id'].nunique())
    logging.info('Likely controls flagged: %d', donor_master['likely_control'].sum())
    logging.info('Default Phase 1 donors: %d', donor_master['phase1_include_default'].sum())
    logging.info('Default Phase 2 donors: %d', donor_master['phase2_include_default'].sum())
    logging.info('Unresolved high-priority fine cell types: %d', len(unresolved_high))
    logging.info('Key output: %s', saved_paths['donor_master_refined'])
    logging.info('Key output: %s', saved_paths['analysis_cohort_default'])
    logging.info('Key output: %s', saved_paths['summary_json'])


if __name__ == '__main__':
    main()