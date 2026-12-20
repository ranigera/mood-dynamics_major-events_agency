"""Prepare the event intervals and lagged predictors for H3 and its validation checks."""

import numpy as np
import pandas as pd

from mood_recovery_helpers.recovery_support import bool_column

EVENTS = ("small_loss", "small_win", "big_loss", "big_win")
STUDY_SIZES = (103, 500)
K = 15


def load_mood_reports(data_dir, sample, expected_n):
    """Use the saved exclusions and sum outcomes between successive mood reports."""
    source = data_dir / f'main_data_df_sample{sample}.csv'
    inclusion = data_dir / f'subject_exclusion_summary_sample{sample}.csv'
    ex = pd.read_csv(inclusion)
    if ex['sub'].duplicated().any():
        raise ValueError('Duplicate participant in inclusion file')
    valid = bool_column(ex['valid_subject'])
    if not (valid == ~bool_column(ex['task_level_excluded'])).all():
        raise ValueError('Inclusion flags disagree; resolve upstream before H3')
    included = set(ex.loc[valid, 'sub'])
    if len(included) != expected_n:
        raise ValueError(f'Study {sample}: expected {expected_n} participants, found {len(included)}')
    cols = ['sub', 'phase', 'trial', 'blockType', 'mood_type', 'mood_rating',
            'net_gold_change', 'lastWheelType']
    d = pd.read_csv(source, usecols=cols, float_precision='round_trip')
    if not included.issubset(set(d['sub'])):
        raise ValueError('Included participants absent from input')
    d = d.loc[d['sub'].isin(included)].copy()
    if d['sub'].ne(d['sub'].shift()).sum() != expected_n:
        raise ValueError('Input must contain a contiguous chronological block per participant')
    for _, g in d.groupby('sub', sort=False):
        order = pd.MultiIndex.from_frame(g[['phase', 'trial']])
        if not order.is_monotonic_increasing:
            raise ValueError('Source phase/trial ordering is not chronological')
    intervals = np.full(len(d), np.nan)
    last_sub, accumulator = None, np.nan
    for i, row in enumerate(d.itertuples(index=False)):
        if row.sub != last_sub:
            last_sub, accumulator = row.sub, np.nan
        if row.blockType == 'mood_report':
            intervals[i], accumulator = accumulator, 0.
        else:
            if np.isnan(accumulator):
                accumulator = 0.
            if pd.notna(row.net_gold_change):
                accumulator += row.net_gold_change
    d['amount'] = intervals
    reports = d.loc[d.blockType.eq('mood_report')].copy()
    reports = reports.sort_values(['sub', 'phase', 'trial'], kind='stable').reset_index(drop=True)
    # Preserve the two genuine opening ratings where they share a task trial.
    reports['occasion'] = reports.groupby('sub', sort=False).cumcount()
    # Treat both opening labels as the pre-event context.
    reports['context'] = reports.lastWheelType.replace({'baseline': 'before_wheel'})
    if not reports['context'].isin(['before_wheel', 'win', 'loss']).all():
        raise ValueError('Unknown wheel context')
    previous = reports.groupby('sub', sort=False)['context'].shift()
    reports['big'] = previous.notna() & reports.context.ne(previous)
    if not reports['big'].equals(reports.mood_type.eq('post_wheel')):
        raise ValueError('Context transitions disagree with wheel-report labels')
    counts = reports.groupby('sub').size()
    if not counts.eq(111).all():
        raise ValueError('Expected 111 reports per participant; investigate missing reports')
    if not reports.loc[reports.big].groupby('sub')['occasion'].agg(list).map(lambda x: x == [37, 74]).all():
        raise ValueError('Wheel events must occupy reports 37 and 74')
    if not np.isfinite(reports.mood_rating).all():
        raise ValueError('Missing/nonfinite mood: do not compress report lags')
    if not reports.mood_rating.between(0, 100).all():
        raise ValueError('Mood outside its recorded 0–100 scale')
    if not reports.loc[reports.occasion.eq(0), 'amount'].isna().all():
        raise ValueError('Opening baseline unexpectedly has a monetary interval')
    if not np.isfinite(reports.loc[reports.occasion.gt(0), 'amount']).all():
        raise ValueError('Missing/nonfinite interior monetary interval')
    # Segment boundaries reset the lagged effects at each wheel event.
    reports['segment'] = reports.groupby('sub', sort=False)['big'].cumsum()
    rounded = reports.amount.round(4)
    # Zero-net intervals have zero event inputs.
    for event in EVENTS:
        size, valence = event.split('_')
        if size == 'big':
            anchor = reports.big & reports.context.eq(valence)
        else:
            anchor = ~reports.big & (rounded.lt(0) if valence == 'loss' else rounded.gt(0))
        reports[f'anchor_{event}'] = anchor.astype(int)
        reports[f'amount_{event}'] = np.where(anchor, reports.amount, 0.)
    anchors = reports.groupby('sub')[[f'anchor_{e}' for e in EVENTS]].sum()
    if not anchors[['anchor_big_loss', 'anchor_big_win']].eq(1).all().all():
        raise ValueError('Each participant must have one wheel gain and one wheel loss')
    if not ((reports.loc[reports.anchor_big_loss.eq(1), 'amount'] < 0).all() and (reports.loc[reports.anchor_big_win.eq(1), 'amount'] > 0).all()):
        raise ValueError('Wheel amount sign inconsistent with event label')
    return reports


def build_lag_design(reports, model):
    """Create the 64 predictors, with lag effects reset at each wheel event."""
    prefix, source_prefix = {"amount": ("amt", "amount"), "binary": ("bin", "anchor")}[model]
    by_type = {}
    design = reports[["sub", "mood_rating"]].copy()
    grouped = reports.groupby("sub", sort=False)
    for event in EVENTS:
        by_type[event] = []
        for lag in range(K + 1):
            column = f"{event}_{prefix}_lag{lag}"
            values = grouped[f"{source_prefix}_{event}"].shift(lag).fillna(0.)
            same_segment = grouped["segment"].shift(lag).eq(reports["segment"])
            design[column] = np.where(same_segment, values, 0.)
            by_type[event].append(column)
    design = design.loc[reports["occasion"].gt(0)].copy()
    predictors = [column for columns in by_type.values() for column in columns]
    if not np.isfinite(design[predictors].to_numpy()).all():
        raise ValueError(f"Nonfinite {model}-model predictors")
    return design, by_type
