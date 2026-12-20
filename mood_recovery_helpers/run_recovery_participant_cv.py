"""Run leave-one-participant-out validation of the amount model from 03-mood_recovery.py.

R refits the 64-term random-intercept FIR model on N-1 participants. Python fits
each recovery family to those training coefficients, restores event amplitudes,
and predicts raw held-out mood. Neither held-out outcomes nor full-sample fits
enter estimation. Existing fold checkpoints are reused automatically.
"""
from pathlib import Path
import os
import sys
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import json
import subprocess
from tempfile import TemporaryDirectory
import warnings
import numpy as np
import pandas as pd
from scipy.interpolate import BSpline
from scipy.optimize import curve_fit, OptimizeWarning

# Make the repo imports available when running this file directly.
ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))
from mood_recovery_helpers.recovery_support import CACHE_FOLDER, digest
from load_and_preprocess.mood_recovery_data import EVENTS, K, STUDY_SIZES, build_lag_design, load_mood_reports

RUN = ROOT / CACHE_FOLDER
OUT = RUN/'participant_leave_one_out_cv'
SOURCE = ROOT/'03-mood_recovery.py'
BACKEND = Path(__file__).resolve().with_name('recovery_participant_cv_backend.R')
CURVE_BOUNDS = ((.1,.1),(100.,5.))
ALTERNATIVE_SCALE_BOUNDS = (.001,10000.)
FAMILIES = ('Stretched exponential','Ordinary exponential','Two-exponential mixture',
            'Shifted power law','Cubic spline')
PREDICTORS = [f'{event}_amt_lag{j}' for event in EVENTS for j in range(K+1)]


def atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def load_decay_fitter():
    """Reuse the two curve functions from script 03 without running its bootstrap."""
    nodes = ast.parse(SOURCE.read_text()).body
    names = {'stretched','fit_decay_family'}
    selected = [node for node in nodes if isinstance(node,ast.FunctionDef) and node.name in names]
    assert len(selected)==len(names)
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(SOURCE),'exec'),globals())


def prepare_validation_inputs(run_dir, scratch, data_dir=None):
    """Rebuild the amount-model inputs for R from the same task data as H3."""
    manifest = run_dir / 'run_configuration.json'
    configuration = json.loads(manifest.read_text()) if manifest.exists() else {}
    if data_dir is None:
        data_dir = ROOT / configuration.get('data_dir', 'parsed_data')
        if not data_dir.is_dir():
            data_dir = ROOT / 'parsed_data'
    inputs, hashes = {}, {}
    for study, expected_n in enumerate(configuration.get('expected_n', STUDY_SIZES), 1):
        design, _ = build_lag_design(load_mood_reports(data_dir, study, expected_n), 'amount')
        path = Path(scratch) / f'study{study}_input.csv'
        design.to_csv(path, index=False)
        inputs[study] = path
        hashes[str(study)] = digest(path)
        specification = run_dir / f'study{study}/amount/model_specification.json'
        if specification.exists() and json.loads(specification.read_text())['model_input_sha256'] != hashes[str(study)]:
            raise ValueError(f'Study {study}: validation input differs from the saved H3 fits')
    return inputs, hashes


def load_inputs(inputs, output):
    """Read the fixed inputs and load the paper's curve fitter once per worker."""
    global DATA, FITS
    load_decay_fitter()
    DATA = {}
    FITS = {}
    for study, path in inputs.items():
        frame = pd.read_csv(path, float_precision='round_trip', dtype={'sub': str})
        FITS[study] = read_saved_folds(output / f'study{study}/fir_folds.csv', 'heldout_sub')
        x = frame[PREDICTORS].to_numpy(float)
        y = frame.mood_rating.to_numpy(float)
        subjects = frame['sub'].to_numpy()
        DATA[study] = dict(x=x,y=y,subjects=subjects,x_sum=x.sum(axis=0),y_sum=y.sum(),
                           blocks={sub:np.flatnonzero(subjects==sub) for sub in np.unique(subjects)})


def score_fold(task):
    study, subject = task
    fit = FITS[study].loc[subject]
    data = DATA[study]
    held = data['blocks'][subject]
    x, y = data['x'][held], data['y'][held]
    n_train = len(data['y']) - len(held)
    assert int(fit.n_test_rows) == len(held) and int(fit.n_train_rows) == n_train
    assert int(fit.n_train_subjects) == len(data['blocks']) - 1 and fit.heldout_sub == subject
    if not bool(fit.ok) or not bool(fit.converged):
        print(f'Study {study}, {subject}: FIR fit failed: {fit.error} {fit.warnings}', flush=True)
        return []

    train_mean = float((data['y_sum'] - y.sum()) / n_train)
    train_x_mean = (data['x_sum'] - x.sum(axis=0)) / n_train
    beta = fit[PREDICTORS].to_numpy(float)
    assert np.isfinite(beta).all()
    rows = []
    for family in FAMILIES:
        row = dict(study=study, heldout_sub=subject, family=family, n_test=len(y))
        try:
            smooth_beta = np.empty_like(beta)
            for i, event in enumerate(EVENTS):
                event_lags = slice(i * (K + 1), (i + 1) * (K + 1))
                block = beta[event_lags]
                if block[0] == 0:
                    raise ValueError(f'Zero training lag-0 coefficient for {event}')
                ratio = block / block[0]
                shape, _ = fit_decay_family(family, np.arange(1., K + 1), ratio[1:], np.arange(K + 1.))
                assert np.isfinite(shape).all() and np.isclose(shape[0], 1.)
                smooth_beta[event_lags] = block[0] * shape
            # Equal-length training blocks give this population intercept for
            # the smoothed coefficients. Held-out random intercepts are zero.
            intercept = float(train_mean - train_x_mean @ smooth_beta)
            residual = y - (intercept + x @ smooth_beta)
            if not np.isfinite(residual).all():
                raise ValueError('Nonfinite held-out predictions')
            row.update(sse=float(residual @ residual), status='ok')
        except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as error:
            print(f'Study {study}, {subject}, {family}: {error}', flush=True)
            row.update(sse=np.nan, status='failed')
        rows.append(row)
    return rows


def summarize(rows, expected_folds):
    frame = pd.DataFrame(rows, columns=['study', 'heldout_sub', 'family', 'n_test', 'sse', 'status'])
    good = frame.loc[frame.status.eq('ok')].groupby(['study', 'heldout_sub']).family.nunique()
    common = good.loc[good.eq(len(FAMILIES))].index
    # Compare the recovery curves on the same set of held-out participants.
    matched = frame.set_index(['study', 'heldout_sub']).loc[common].reset_index()
    summary = matched.groupby(['study', 'family']).agg(
        n_participants=('heldout_sub', 'size'), n_ratings=('n_test', 'sum'), sse=('sse', 'sum')
    ).reset_index()
    summary['pooled_rmse'] = np.sqrt(summary.pop('sse') / summary.n_ratings)
    print(f'Complete participant folds: {len(common):,}/{expected_folds:,}')
    print(summary.sort_values(['study', 'pooled_rmse']).to_string(index=False))


def run_cv_refits(command):
    result = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(result.stdout)


def read_saved_folds(path, key):
    if path.exists():
        folds = pd.read_csv(path, dtype={key: str}, float_precision='round_trip')
        return folds.set_index(key, drop=False, verify_integrity=True)
    return pd.DataFrame()


def save_fold_fits(path, key, cached, files):
    if not files:
        return cached
    fits = pd.concat([cached, *[pd.read_csv(file, dtype={key: str}).set_index(key, drop=False)
                                for file in files]], verify_integrity=True)
    temporary = path.with_suffix('.tmp')
    fits.to_csv(temporary, index=False)
    temporary.replace(path)
    for file in files:
        file.unlink()
    if not any(files[0].parent.iterdir()):
        files[0].parent.rmdir()
    return fits


def main():
    global RUN, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--rscript', default='Rscript')
    parser.add_argument('--run-dir', type=Path, default=RUN)
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--pilot',action='store_true',help='One held-out participant per study only')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be at least 1')
    RUN = args.run_dir.resolve()
    OUT = RUN/'participant_leave_one_out_cv'
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='h3-participant-cv-') as scratch:
        inputs, hashes = prepare_validation_inputs(RUN, scratch, args.data_dir)
        config = dict(design='Exact leave one participant out; amount model; independent studies',
                      inputs=hashes, r_backend_sha256=digest(BACKEND), REML=True, optimizer='bobyqa')
        manifest = OUT / 'fir_configuration.json'
        if manifest.exists() and json.loads(manifest.read_text()) != config:
            raise ValueError('FIR inputs/backend changed; use a new CV directory before reusing folds')
        atomic_json(manifest, config)
        expected, study_fits = [], []
        batches = []
        for study, model_input in inputs.items():
            frame = pd.read_csv(model_input, usecols=['sub'], dtype={'sub': str})
            assert frame.groupby('sub').size().eq(110).all(), 'Intercept formula assumes equal block lengths'
            subjects = sorted(frame['sub'].unique())
            if args.pilot:
                subjects = subjects[:1]
            expected.extend((study, sub) for sub in subjects)
            fold_dir = OUT / f'study{study}/fir_folds'
            path = fold_dir.with_suffix('.csv')
            cached = read_saved_folds(path, 'heldout_sub')
            missing = [subject for subject in subjects if subject not in cached.index]
            study_fits.append((path, cached, [fold_dir / f'sub_{subject}.csv' for subject in missing]))
            if not missing:
                continue
            for worker, chunk in enumerate(np.array_split(missing, min(args.workers, len(missing)))):
                schedule = Path(scratch) / f'study{study}_worker{worker}.csv'
                pd.DataFrame({'sub': chunk}).to_csv(schedule, index=False)
                batches.append([args.rscript, str(BACKEND), str(model_input), str(schedule), str(fold_dir)])
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for i, future in enumerate(as_completed([pool.submit(run_cv_refits, batch) for batch in batches]), 1):
                future.result()
                print(f'Finished FIR worker {i}/{len(batches)}', flush=True)

        for path, cached, files in study_fits:
            save_fold_fits(path, 'heldout_sub', cached, files)

        rows = []
        with ProcessPoolExecutor(max_workers=args.workers, initializer=load_inputs,
                                 initargs=(inputs, OUT)) as pool:
            for i, future in enumerate(as_completed([pool.submit(score_fold, task) for task in expected]), 1):
                rows.extend(future.result())
                if i % 20 == 0 or i == len(expected):
                    print(f'Scored {i}/{len(expected)} folds', flush=True)
    summarize(rows, len(expected))


if __name__=='__main__':
    main()
