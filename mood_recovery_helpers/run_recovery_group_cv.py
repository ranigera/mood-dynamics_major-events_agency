"""Validate the recovery profiles from 03-mood_recovery.py across participant groups.

The held-out group has its own independently fitted 64-term FIR model. Candidate
curves are fitted only to training profiles, then scored against held-out lags
1-15. Held-out curves are never fitted. No participant bootstrap is run.
"""
from pathlib import Path
import os
import sys
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd

# Make the repo imports available when running this file directly.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mood_recovery_helpers import run_recovery_participant_cv as cv

OUT = cv.RUN/'group_profile_ten_fold_cv'
BACKEND = Path(__file__).resolve().with_name('recovery_group_cv_backend.R')
FAMILIES, EVENTS = cv.FAMILIES, cv.EVENTS


def make_memberships(subjects, study, repetitions=10, seed=1, folds=10):
    """Balanced groups, independent reproducible shuffles by study/repetition."""
    subjects = np.asarray(sorted(map(str,subjects)))
    if not 2 <= folds <= len(subjects)//2:
        raise ValueError('Each test group must contain at least two participants')
    rows=[]
    for repetition in range(1,repetitions+1):
        rng=np.random.default_rng(np.random.SeedSequence([seed,study,repetition]))
        for fold,group in enumerate(np.array_split(rng.permutation(subjects),folds),1):
            rows.extend(dict(sub=sub,repetition=repetition,fold=fold) for sub in group)
    return pd.DataFrame(rows)


def profile_predictions(training_beta):
    """No test data accepted: all five curves depend only on training beta."""
    beta=np.asarray(training_beta,float)
    if not np.isfinite(beta).all() or beta[0]==0:
        raise ValueError('Invalid training normalization denominator/profile')
    ratio=beta/beta[0]
    results={}
    for family in FAMILIES:
        try:
            prediction,_ = cv.fit_decay_family(family,np.arange(1.,16.),ratio[1:],np.arange(1.,16.))
            if not np.isfinite(prediction).all():
                raise ValueError('Nonfinite curve predictions')
            results[family]=dict(prediction=prediction, status='ok', error='')
        except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as error:
            results[family]=dict(status='failed',error=str(error))
    return results


def summarize(scores, expected_profiles, weak_counts):
    keys = ['study', 'repetition', 'fold', 'event_type']
    success = scores.loc[scores.status.eq('ok')].groupby(keys).family.nunique()
    complete = success.loc[success.eq(len(FAMILIES))].index
    # Average RMSE over the same test profiles for each fitted curve family.
    valid = scores.set_index(keys).loc[complete].reset_index()
    summary = valid.groupby(['study', 'family']).agg(
        n_profiles=('rmse', 'size'), mean_profile_rmse=('rmse', 'mean')
    ).reset_index().sort_values(['study', 'mean_profile_rmse'])
    print(f'Complete test profiles: {len(complete):,}/{expected_profiles:,}')
    print(summary.to_string(index=False))
    print(f'Weak lag-0 coefficients by study (training or test): {weak_counts}')


def main():
    global OUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repetitions',type=int,default=10)
    parser.add_argument('--seed',type=int,default=1)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--folds',type=int,choices=(5,10),default=10)
    parser.add_argument('--rscript', default='Rscript')
    parser.add_argument('--run-dir', type=Path, default=cv.RUN)
    parser.add_argument('--data-dir', type=Path)
    args=parser.parse_args()
    cv.RUN = args.run_dir.resolve()
    OUT=cv.RUN/('group_profile_ten_fold_cv' if args.folds==10 else 'group_profile_five_fold_cv')
    if args.repetitions<2 or args.workers<1:
        raise ValueError('Use at least two repetitions and one worker')
    OUT.mkdir(parents=True, exist_ok=True)
    study_fits = {}
    with TemporaryDirectory(prefix='h3-group-cv-') as scratch:
        inputs, hashes = cv.prepare_validation_inputs(cv.RUN, scratch, args.data_dir)
        configuration = dict(folds=args.folds, repetitions=args.repetitions, seed=args.seed,
                             inputs=hashes, backend_sha256=cv.digest(BACKEND))
        manifest = OUT / 'configuration.json'
        if manifest.exists():
            previous = json.loads(manifest.read_text())
            if any(previous.get(key) != value for key, value in configuration.items()):
                raise ValueError('Group-CV inputs or splits changed; use a new output folder')
        cv.atomic_json(manifest, configuration)
        batches = []
        for study, model_input in inputs.items():
            frame = pd.read_csv(model_input, dtype={'sub': str}, usecols=['sub'])
            membership = make_memberships(frame['sub'].unique(), study, args.repetitions, args.seed, args.folds)
            membership_path = Path(scratch) / f'study{study}_memberships.csv'
            membership.to_csv(membership_path, index=False)
            jobs = pd.DataFrame([
                dict(fit_id=f'r{repetition:02d}_f{fold}_{role}', repetition=repetition, fold=fold, role=role)
                for repetition in range(1, args.repetitions + 1)
                for fold in range(1, args.folds + 1)
                for role in ('train', 'test')
            ])
            fold_dir = OUT / f'study{study}/fir_fits'
            path = fold_dir.with_suffix('.csv')
            cached = cv.read_saved_folds(path, 'fit_id')
            missing = jobs.loc[~jobs.fit_id.isin(cached.index)]
            study_fits[study] = (path, cached, [fold_dir / f'{key}.csv' for key in missing.fit_id])
            if missing.empty:
                continue
            for worker, indices in enumerate(np.array_split(np.arange(len(missing)), min(len(missing), args.workers))):
                schedule = Path(scratch) / f'study{study}_worker{worker}.csv'
                missing.iloc[indices].to_csv(schedule, index=False)
                batches.append([args.rscript, str(BACKEND), str(model_input), str(membership_path),
                                str(schedule), str(fold_dir)])

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for i, future in enumerate(as_completed([pool.submit(cv.run_cv_refits, batch) for batch in batches]), 1):
                future.result()
                print(f'Finished independent-group FIR worker {i}/{len(batches)}', flush=True)

    cv.load_decay_fitter()
    rows = []
    weak_counts = {1: 0, 2: 0}
    for study in (1, 2):
        path, cached, files = study_fits[study]
        fits = cv.save_fold_fits(path, 'fit_id', cached, files)
        for repetition in range(1, args.repetitions + 1):
            for fold in range(1, args.folds + 1):
                fitted = [fits.loc[f'r{repetition:02d}_f{fold}_{role}'] for role in ('train', 'test')]
                for event in EVENTS:
                    common = dict(study=study, repetition=repetition, fold=fold, event_type=event)
                    columns = [f'{event}_amt_lag{lag}' for lag in range(cv.K + 1)]
                    train, test = (row[columns].to_numpy(float) for row in fitted)
                    weak = any(abs(row[columns[0]]) <= 1.96 * row[f'se_{columns[0]}'] for row in fitted)
                    weak_counts[study] += int(weak)
                    eligible = all(bool(row.ok) and bool(row.converged) for row in fitted)
                    eligible = eligible and np.isfinite(train).all() and np.isfinite(test).all()
                    if not eligible or train[0] == 0 or test[0] == 0:
                        rows.extend(dict(**common, family=family, status='invalid_fir_or_normalization', rmse=np.nan)
                                    for family in FAMILIES)
                        continue

                    target = test[1:] / test[0]
                    for family, result in profile_predictions(train).items():
                        if result['status'] == 'ok':
                            residual = result['prediction'] - target
                            rmse = float(np.sqrt(np.mean(residual**2)))
                        else:
                            rmse = np.nan
                            print(f'{common}, {family}: {result["error"]}', flush=True)
                        rows.append(dict(**common, family=family, status=result['status'], rmse=rmse))
            print(f'Scored Study {study}, repetition {repetition}/{args.repetitions}', flush=True)
    summarize(pd.DataFrame(rows), 2 * args.repetitions * args.folds * len(EVENTS), weak_counts)


if __name__=='__main__':
    main()
