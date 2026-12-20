"""Run the R models and manage saved fits for 03-mood_recovery.py."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

CACHE_FOLDER = 'mood_recovery_cache'
FIR_BACKEND = Path(__file__).resolve().with_name('recovery_fir_backend.R')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def bool_column(values):
    mapped = values.astype(str).str.lower().map({'true': True, 'false': False})
    if not mapped.notna().all():
        raise ValueError(f'Invalid boolean in {values.name}')
    return mapped.astype(bool)


def run_backend(rscript, backend, model_input, output, schedule, scratch=None):
    env = os.environ.copy()
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[key] = '1'
    seeds_path = output.with_suffix('.seeds.csv')
    if scratch is not None:
        seeds_path = scratch / seeds_path.name
    schedule.to_csv(seeds_path, index=False)
    command = [rscript, str(backend), str(model_input), str(output), str(seeds_path)]
    if scratch is None:
        with output.with_suffix('.log').open('w') as log:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT, env=env)
    else:
        try:
            result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, env=env)
            if result.returncode:
                raise RuntimeError(f'R fit failed for {output.name}:\n{result.stdout}')
        finally:
            seeds_path.unlink(missing_ok=True)


def setup_run(source_path, *, data_dir, output, samples, expected_n, bootstrap,
              workers, seed, run_binary, show_figures, results_from=None, compact=False):
    """Keep optional command-line plumbing out of the analysis cells."""
    parser = argparse.ArgumentParser(description='H3 amount model, then binary robustness check')
    parser.add_argument('--data-dir', type=Path, default=data_dir)
    parser.add_argument('--output', type=Path, default=output)
    parser.add_argument('--samples', type=int, nargs='+', choices=[1, 2], default=samples)
    parser.add_argument('--expected-n', type=int, nargs=2, default=expected_n)
    parser.add_argument('--models', nargs='+', choices=['amount', 'binary'],
                        default=['amount', 'binary'] if run_binary else ['amount'])
    parser.add_argument('--bootstrap', type=int, default=bootstrap)
    parser.add_argument('--workers', type=int, default=workers)
    parser.add_argument('--seed', type=int, default=seed)
    parser.add_argument('--rscript', default=shutil.which('Rscript'))
    parser.add_argument('--results-from', type=Path, default=results_from,
                        help='Rebuild tables and figures from saved bootstrap fits')
    script_run = Path(sys.argv[0]).name == Path(source_path).name
    args = parser.parse_args(None if script_run else [])
    if args.bootstrap < 0 or args.workers < 1 or args.seed < 0:
        raise ValueError('Invalid run settings')
    if not args.rscript:
        raise ValueError('Rscript not found; install R/lme4 or set --rscript')
    if len(set(args.samples)) != len(args.samples) or len(set(args.models)) != len(args.models):
        raise ValueError('Select each study/model at most once')
    args.data_dir, args.output = args.data_dir.resolve(), args.output.resolve()
    args.results_from = args.results_from.resolve() if args.results_from else None
    if args.results_from == args.output:
        raise ValueError('--results-from and --output must be different directories')
    args.show_figures = show_figures
    if not compact:
        args.output.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault('MPLCONFIGDIR', str(args.output / '.matplotlib'))
        os.environ.setdefault('XDG_CACHE_HOME', str(args.output / '.cache'))
    import matplotlib
    if not show_figures:
        matplotlib.use('Agg')
    return args


def record_run(args, root, source_path, *, compact=False):
    """Resume matching runs; route changed configurations to separate folders."""
    import scipy
    import matplotlib
    import seaborn
    r_version = subprocess.run(
        [args.rscript, '-e', 'cat(R.version.string, as.character(packageVersion("lme4")))'],
        check=True, capture_output=True, text=True).stdout
    config = {
        'python_source_sha256': digest(source_path),
        'support_source_sha256': digest(Path(__file__)),
        'r_source_sha256': digest(FIR_BACKEND),
        'seed': args.seed, 'bootstrap': args.bootstrap, 'R': r_version,
        'python': sys.version, 'numpy': np.__version__, 'pandas': pd.__version__,
        'scipy': scipy.__version__, 'matplotlib': matplotlib.__version__,
        'seaborn': seaborn.__version__, 'samples': args.samples, 'models': args.models,
        'expected_n': args.expected_n,
        # The bundled data move with the repo. Each regenerated design is still verified by hash.
        'data_dir': 'parsed_data' if args.data_dir == (root / 'parsed_data').resolve() else str(args.data_dir),
        'results_from': str(args.results_from) if args.results_from else None,
    }
    if args.results_from:
        config['saved_run_configuration_sha256'] = digest(args.results_from / 'run_configuration.json')
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / 'run_configuration.json'
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        changed = [key for key in sorted(previous.keys() | config.keys())
                   if previous.get(key) != config.get(key)]
        fit_settings = {'r_source_sha256', 'R', 'seed', 'bootstrap', 'samples',
                        'models', 'expected_n', 'data_dir', 'results_from',
                        'saved_run_configuration_sha256'}
        incompatible = [key for key in changed if key in fit_settings]
        if changed and not incompatible and not compact:
            # Python code/plot/recovery changes do not invalidate an R fit.
            # The fitter still verifies the regenerated design and every seed.
            history = args.output / 'run_configuration_history'
            history.mkdir(exist_ok=True)
            previous_id = hashlib.sha256(json.dumps(previous, sort_keys=True).encode()).hexdigest()[:12]
            (history / f'{previous_id}.json').write_text(json.dumps(previous, indent=2) + '\n')
            print('Analysis code/runtime updated; matching saved model fits will be validated and reused.', flush=True)
        if incompatible:
            original_output = args.output
            # A stable configuration suffix makes repeated IDE runs return to
            # the same new folder, without overwriting the previous results.
            fingerprint = hashlib.sha256(
                json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
            args.output = original_output.with_name(original_output.name + '__' + fingerprint)
            args.output.mkdir(parents=True, exist_ok=True)
            manifest = args.output / 'run_configuration.json'
            if manifest.exists() and json.loads(manifest.read_text()) != config:
                raise ValueError(f'Configuration conflict in {args.output}; existing results were left unchanged.')
            details = ', '.join(
                f'{key}: {previous.get(key)!r} -> {config.get(key)!r}'
                if key in ('seed', 'bootstrap', 'results_from') else key
                for key in changed)
            print(f'Run configuration changed ({details}).\n'
                  f'Previous results preserved in: {original_output}\n'
                  f'Outputs for this configuration: {args.output}', flush=True)
    # Preserve the provenance of existing compatible fits when only Python changed.
    if not (compact and manifest.exists()):
        manifest.write_text(json.dumps(config, indent=2) + '\n')
    if not compact:
        write_status(args.output, 'running')


def write_status(output, status, **details):
    record = {'status': status, 'updated_utc': datetime.now(timezone.utc).isoformat(), **details}
    (output / 'run_status.json').write_text(json.dumps(record, indent=2) + '\n')


def validate_bootstrap(fits, schedules, coefficients, *, require_seeds=True):
    """Validate saved attempts, including legitimate failed fits, before reuse."""
    ids = ['replicate', 'ok', 'converged']
    if require_seeds or 'seed' in fits:
        ids.append('seed')
    required = [*ids, *coefficients]
    if not set(required).issubset(fits.columns):
        raise ValueError('Saved bootstrap results have missing columns')
    if fits.replicate.duplicated().any():
        raise ValueError('Duplicate bootstrap checkpoints')
    if not fits[ids].notna().all().all():
        raise ValueError('Incomplete bootstrap checkpoint')
    if not fits.replicate.isin(schedules.replicate).all():
        raise ValueError('Saved replicate IDs disagree with the selected draw count')
    if 'seed' in ids:
        expected = schedules.set_index('replicate').seed.reindex(fits.replicate).to_numpy()
        if not np.array_equal(fits.seed.to_numpy(), expected):
            raise ValueError('Saved bootstrap seeds disagree with the selected schedule')
    good = bool_column(fits['ok'])
    bool_column(fits['converged'])
    if not np.isfinite(fits.loc[good, coefficients].to_numpy(dtype=float)).all():
        raise ValueError('Corrupt successful-fit checkpoint')
    if (~good).any() and ('error' not in fits or not fits.loc[~good, 'error'].notna().all()):
        raise ValueError('Failed checkpoint lacks error record')


def confirm_bootstrap_rerun(sample, model, draws):
    """Only an explicit yes authorizes replacing completed bootstrap results."""
    role = 'amount' if model == 'amount' else 'binary robustness'
    try:
        answer = input(f'Study {sample}, {role}: {draws:,} bootstrap fits already saved. '
                       'Re-run and overwrite bootstrap results? [y/N]: ')
    except (EOFError, OSError):
        return False
    return answer.strip().lower() in ('y', 'yes')


def fit_event_model(job, args, *, compact=False):
    """Reuse the same full-model R fit/checkpoint logic for both specifications."""
    dest = args.output / f"study{job['sample']}" / job['model']
    if compact:
        staging_dir = dest if args.bootstrap else None
        if staging_dir is not None:
            staging_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix='h3-', dir=staging_dir) as scratch:
            _fit_event_model(job, args, dest, Path(scratch))
    else:
        dest.mkdir(parents=True, exist_ok=True)
        _fit_event_model(job, args, dest, None)


def _fit_event_model(job, args, dest, scratch):
    sample, model = job['sample'], job['model']
    design, by_type = job['design'], job['by_type']
    input_path = dest / 'model_input.csv'
    candidate = (scratch or dest) / 'model_input.candidate.csv'
    design.to_csv(candidate, index=False)
    input_hash = digest(candidate)
    specification_path = dest / 'model_specification.json'
    if args.bootstrap or scratch is None:
        if (specification_path.exists() and
                json.loads(specification_path.read_text())['model_input_sha256'] != input_hash):
            raise ValueError('Cached model input differs from regenerated design; use new output directory')
        if input_path.exists() and digest(input_path) != input_hash:
            raise ValueError('Cached model input differs from regenerated design; use new output directory')
    if scratch is not None:
        input_path = candidate
        if args.bootstrap and not specification_path.exists():
            specification_path.write_text(json.dumps({'model_input_sha256': input_hash}) + '\n')
    elif not input_path.exists():
        candidate.replace(input_path)
    else:
        candidate.unlink()
    if scratch is None:
        specification = {
            'formula': 'mood_rating ~ ' + ' + '.join(c for cols in by_type.values() for c in cols) + ' + (1 | sub)',
            'model_input_sha256': input_hash, 'model': model,
            'role': 'registered specification' if model == 'amount' else 'additional sensitivity',
            'REML': True, 'optimizer': 'bobyqa', 'maxfun': 400000,
        }
        specification_path.write_text(json.dumps(specification, indent=2) + '\n')
        job.update(folder=dest, model_input=input_path)
    backend = FIR_BACKEND
    source = (args.results_from / f'study{sample}' / model if args.results_from
              else scratch if scratch is not None else dest)
    if args.results_from:
        configuration = json.loads((args.results_from / 'run_configuration.json').read_text())
        if configuration['r_source_sha256'] != digest(backend):
            raise ValueError('Saved fits used a different R model implementation')
        if configuration['seed'] != args.seed:
            raise ValueError('Saved fit seed differs from the selected seed')
        if (source / 'model_input.csv').exists():
            saved_design = pd.read_csv(source / 'model_input.csv', float_precision='round_trip')
            pd.testing.assert_frame_equal(design.reset_index(drop=True), saved_design,
                                          check_exact=True, check_dtype=False)
        else:
            saved_spec = json.loads((source / 'model_specification.json').read_text())
            if input_hash != saved_spec['model_input_sha256']:
                raise ValueError('Saved model input differs from regenerated design')

    point_path = source / 'point_fit.csv'
    if not point_path.exists():
        point_path = (scratch or dest) / 'point_fit.csv'
        run_backend(args.rscript, backend, input_path, point_path,
                    pd.DataFrame({'replicate': [-1], 'seed': [args.seed]}), scratch)
    point = pd.read_csv(point_path)
    if len(point) != 1 or not bool_column(point['ok']).all() or not bool_column(point['converged']).all():
        raise ValueError(f'Study {sample}, {model}: original-data fit failed or did not converge.\n'
                         + point[['error', 'warnings']].to_string(index=False))

    # The seed in the run settings recreates the schedule. Keep seed values
    # with incoming checkpoints until they have been validated.
    seeds = np.random.SeedSequence([args.seed, sample]).generate_state(args.bootstrap, dtype=np.uint32)
    schedules = pd.DataFrame({'replicate': np.arange(args.bootstrap),
                              'seed': seeds.astype(np.int64) % (2**31 - 1)})
    coefficients = [term for columns in by_type.values() for term in columns]
    if args.results_from:
        boot_path = source / 'bootstrap_fits.csv'
        boot = pd.DataFrame()
        if args.bootstrap:
            # A requested subset must include every draw from 0 through bootstrap - 1.
            if not boot_path.is_file():
                raise FileNotFoundError(f'Missing saved bootstrap fits: {boot_path}')
            boot = pd.read_csv(boot_path, low_memory=False)
            boot = boot.loc[boot.replicate.lt(args.bootstrap)].sort_values('replicate').copy()
            if boot.replicate.tolist() != list(range(args.bootstrap)):
                raise ValueError(f'{boot_path}: expected all {args.bootstrap} consecutive bootstrap IDs '
                                 'starting at 0. Check the cache or request a smaller --bootstrap count.')
            validate_bootstrap(boot, schedules, coefficients, require_seeds=False)
            save_bootstrap(boot, dest / 'bootstrap_fits.csv', [], scratch)
        if scratch is None:
            point.to_csv(dest / 'point_fit.csv', index=False)
            provenance = {'source': str(source), 'point_fit_sha256': digest(point_path),
                          'bootstrap_fit_sha256': digest(boot_path) if len(boot) else None,
                          'draws_used': len(boot), 'design_verified_exactly': True}
            (dest / 'saved_fit_provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
        job.update(point_fits=point, boot_fits=boot)
        print(f'Study {sample}, {model}: reused {len(boot)} saved bootstrap draws', flush=True)
        return
    if args.bootstrap == 0:
        job.update(point_fits=point, boot_fits=pd.DataFrame())
        return
    boot_dir = dest / 'bootstrap_checkpoints'
    # Fixed schedules are shared by amount/binary within study and independent
    # across studies. Worker count never changes participant resampling.
    merged_path = dest / 'bootstrap_fits.csv'
    previous = (pd.read_csv(merged_path, low_memory=False) if merged_path.exists()
                else pd.DataFrame(columns=['replicate']))
    if len(previous):
        validate_bootstrap(previous, schedules, coefficients, require_seeds=scratch is None)

    # Prefer the complete combined file; no need to read hundreds of batch files.
    checkpoint_files = []
    if len(previous) != args.bootstrap:
        checkpoint_files = [path for path in sorted(boot_dir.glob('batch_*.csv'))
                            if '.seeds.' not in path.name]
        parts = [pd.read_csv(path) for path in checkpoint_files]
        checkpoints = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=['replicate'])
        if len(checkpoints):
            validate_bootstrap(checkpoints, schedules, coefficients)
            # A combined file may be an earlier partial snapshot. Checkpoints
            # take precedence for shared IDs; retain snapshot-only saved draws.
            earlier = previous.loc[~previous.replicate.isin(checkpoints.replicate)]
            if scratch is not None:
                checkpoints = checkpoints.drop(columns='seed')
                earlier = earlier.drop(columns='seed', errors='ignore')
            previous = pd.concat([checkpoints, earlier], ignore_index=True) if len(earlier) else checkpoints
            validate_bootstrap(previous, schedules, coefficients, require_seeds=scratch is None)

    if len(previous) == args.bootstrap:
        rerun = scratch is None and confirm_bootstrap_rerun(sample, model, args.bootstrap)
        if not rerun:
            boot = previous.sort_values('replicate').reset_index(drop=True)
            if not merged_path.exists() or checkpoint_files:
                save_bootstrap(boot, merged_path, checkpoint_files, scratch)
            job.update(point_fits=point, boot_fits=boot)
            print(f'Study {sample}, {model}: loaded {len(boot)} saved bootstrap fits.', flush=True)
            return
        # Reached ONLY after an explicit yes. Remove the old bootstrap schedule
        # so R cannot silently resume it, plus derived tables now out of date.
        write_status(args.output, 'running', stage=f'study{sample}/{model}: explicitly requested bootstrap rerun')
        for path in [*boot_dir.glob('batch_*.csv'), *boot_dir.glob('batch_*.log')]:
            path.unlink()
        for name in ('bootstrap_fits.csv', 'bootstrap_recovery_measures.csv',
                     'fit_diagnostics_summary.json', 'planned_comparisons.csv',
                     'event_measure_intervals.csv', 'lag_profile_intervals.csv',
                     'normalization_curve_diagnostics.csv'):
            (dest / name).unlink(missing_ok=True)
        previous = pd.DataFrame(columns=['replicate'])
        print(f'Study {sample}, {model}: explicitly requested a fresh bootstrap.', flush=True)

    if scratch is None:
        write_status(args.output, 'running', stage=f'study{sample}/{model}: bootstrap fitting')
    boot_dir.mkdir(exist_ok=True)
    missing = schedules.loc[~schedules.replicate.isin(previous.replicate)]
    tasks = []
    for start in range(0, len(missing), 25):
        block = missing.iloc[start:start + 25]
        first, last = int(block.replicate.iloc[0]), int(block.replicate.iloc[-1])
        out = boot_dir / f'batch_{first:06d}_{last:06d}.csv'
        if out.exists():
            out = boot_dir / f'batch_resume_{first:06d}_{len(checkpoint_files):06d}.csv'
        tasks.append((out, block))
    completed = [previous] if len(previous) else []
    done = len(previous)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_backend, args.rscript, backend, input_path, out, schedule, scratch): out
                   for out, schedule in tasks}
        for future in as_completed(futures):
            future.result()
            part = pd.read_csv(futures[future])
            if scratch is not None:
                validate_bootstrap(part, schedules, coefficients)
                part = part.drop(columns='seed')
            completed.append(part)
            done += len(part)
            print(f'  Study {sample}, {model}: {done}/{args.bootstrap} bootstrap fits saved', flush=True)
    boot = pd.concat(completed, ignore_index=True).sort_values('replicate').reset_index(drop=True)
    if scratch is not None:
        boot = boot.drop(columns='seed', errors='ignore')
    validate_bootstrap(boot, schedules, coefficients, require_seeds=scratch is None)
    if len(boot) != args.bootstrap:
        raise ValueError('Incomplete bootstrap schedule')
    save_bootstrap(boot, merged_path, checkpoint_files + [path for path, _ in tasks], scratch)
    job.update(point_fits=point, boot_fits=boot)


def save_bootstrap(fits, path, batches, scratch):
    """Consolidate a complete run before discarding redundant paper-run batches."""
    if scratch is None:
        fits.to_csv(path, index=False)
        return
    temporary = scratch / path.name
    fits.drop(columns='seed', errors='ignore').to_csv(temporary, index=False)
    temporary.replace(path)
    for batch in batches:
        batch.unlink()
    checkpoint_dir = path.parent / 'bootstrap_checkpoints'
    if checkpoint_dir.exists() and not any(checkpoint_dir.iterdir()):
        checkpoint_dir.rmdir()
