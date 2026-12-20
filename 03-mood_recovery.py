# %% [markdown]
# # Recovery following different event types
# H3 analyses for both studies. Reproduces Fig. 4, Figs. S2–S3, Tables S3–S4,
# and the checks reported in the Supplement.
# To reuse the supplied bootstrap fits, run this command from the repository root.
# `python 03-mood_recovery.py --results-from mood_recovery_cache --output mood_recovery_cache__replay`
# With no options the script fits missing draws and resumes compatible checkpoints.

# %% Imports and settings
import json
import os
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.interpolate import BSpline
from scipy.optimize import OptimizeWarning, curve_fit, least_squares

from mood_recovery_helpers.recovery_support import CACHE_FOLDER, bool_column, fit_event_model, record_run, setup_run
from load_and_preprocess.mood_recovery_data import EVENTS, K, STUDY_SIZES, build_lag_design, load_mood_reports

ROOT = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
SOURCE_PATH = ROOT / "03-mood_recovery.py"
args = setup_run(
    SOURCE_PATH,
    data_dir=ROOT / "parsed_data",
    output=ROOT / CACHE_FOLDER,
    samples=[1, 2],
    expected_n=list(STUDY_SIZES),
    bootstrap=10000,
    workers=min(4, max(1, (os.cpu_count() or 2) - 1)),
    seed=1,
    run_binary=True,
    show_figures=True,
    compact=True,
)
if args.bootstrap:
    record_run(args, ROOT, SOURCE_PATH, compact=True)

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, HPacker, TextArea, VPacker
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle
from matplotlib.text import Text
from matplotlib.ticker import LogFormatterSciNotation, LogLocator, MaxNLocator, ScalarFormatter
import seaborn as sns

sns.set_theme(style="white", context="notebook", font_scale=1.05)
plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans",
    "axes.spines.top": False, "axes.spines.right": False,
})

H3_STUDY_NAMES = {1: "Discovery study", 2: "Replication study"}
LABELS = {"small_loss": "Small loss", "small_win": "Small gain",
          "big_loss": "Major loss", "big_win": "Major gain"}
COLORS = {"small_loss": "#e67e22", "small_win": "#56B4E9",
          "big_loss": "red", "big_win": "blue"}
CONTRASTS = (("big_loss", "big_win"), ("big_loss", "small_loss"),
             ("big_win", "small_win"), ("small_loss", "small_win"))
METRICS = ("initial_drop", "auc_lingering", "tau")
METRIC_LABELS = {"initial_drop": "Initial recovery", "auc_lingering": "Lingering-effect AUC",
                 "tau": "Recovery timescale"}
CURVE_START = (5., 1.)
CURVE_BOUNDS = ((.1, .1), (100., 5.))
EXPANDED_CURVE_BOUNDS = ((.001, .01), (10000., 20.))
SENSITIVITY_LOWER_BOUNDS = (.00001, .00001)
ALTERNATIVE_SCALE_BOUNDS = (.001, 10000.)
MIN_INFERENCE_DRAWS = 1000
MIN_VALID_FRACTION = .95

# %% Task data and event intervals
# Sum monetary outcomes in event order between successive mood reports.
# Use the saved participant inclusion decisions for each study.

reports_by_study = {}
for sample in args.samples:
    expected_n = args.expected_n[sample - 1]
    reports = load_mood_reports(args.data_dir, sample, expected_n)
    reports_by_study[sample] = reports
    print(f'{H3_STUDY_NAMES[sample]}: N={expected_n}, '
          f'{reports.occasion.gt(0).sum():,} modeled mood reports', flush=True)


# %% Distributed-lag mixed models and participant bootstraps
# Each model has four event types at lags 0–15 and a participant random intercept.
# Build the lags before dropping the baseline outcome. Wheel events start new lag segments.
jobs_by_model = {"amount": [], "binary": []}
for model in args.models:
    for sample, reports in reports_by_study.items():
        design, by_type = build_lag_design(reports, model)
        job = dict(sample=sample, model=model, design=design,
                   by_type=by_type, N=args.expected_n[sample - 1])
        fit_event_model(job, args, compact=True)
        jobs_by_model[model].append(job)

primary_jobs = jobs_by_model["amount"]
binary_jobs = jobs_by_model["binary"]
analysis_jobs = primary_jobs + binary_jobs

# %% Recovery measures and planned comparisons
# Normalize each event profile by its lag-0 coefficient.
# Initial recovery is 1 minus the lag-1 ratio. Lingering AUC integrates the signed
# ratios over lags 1–15. Fit the stretched exponential to estimate timescale.

def stretched(j, tau, shape):
    return np.exp(-(np.asarray(j) / tau) ** shape)


def recovery_from_betas(betas):
    beta = np.asarray(betas, float)
    ratio = np.full(K + 1, np.nan)
    result = {'lag0_beta': beta[0], 'initial_drop': np.nan, 'auc_lingering': np.nan,
              'tau': np.nan, 'shape_A': np.nan, 'curve_r2': np.nan,
              'curve_bound_hit': False, 'tau_below_one': False,
              'tau_beyond_window': False, 'curve_warning': '', 'curve_error': ''}
    if not np.isfinite(beta).all() or beta[0] == 0:
        result['curve_error'] = 'Nonfinite coefficients or zero lag-0 denominator'
        return result, ratio
    # Signed losses stay signed in the model. Dividing beta_j by beta_0 gives a
    # comparable fraction remaining for gains and losses; never clip the ratios.
    ratio = beta / beta[0]
    result.update(initial_drop=float(1 - ratio[1]), auc_lingering=float(trapezoid(ratio[1:], x=np.arange(1, K + 1))))
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', OptimizeWarning)
            (tau, shape), _ = curve_fit(stretched, np.arange(K + 1), ratio,
                                       p0=CURVE_START, bounds=CURVE_BOUNDS, x_scale='jac', maxfev=10000)
        fitted = stretched(np.arange(K + 1), tau, shape)
        total_ss = np.sum((ratio - ratio.mean()) ** 2)
        hit = np.isclose([tau, shape], CURVE_BOUNDS[0], rtol=1e-4).any() or np.isclose([tau, shape], CURVE_BOUNDS[1], rtol=1e-4).any()
        result.update(tau=float(tau), shape_A=float(shape),
                      curve_r2=float(1 - np.sum((ratio - fitted) ** 2) / total_ss) if total_ss > 0 else np.nan,
                      curve_bound_hit=bool(hit), tau_below_one=bool(tau < 1),
                      tau_beyond_window=bool(tau > K), curve_warning='; '.join(str(w.message) for w in caught))
    except (RuntimeError, ValueError, FloatingPointError) as error:
        # Nonlinear-fit failure must not erase valid initial-drop or AUC values.
        result['curve_error'] = str(error)
    return result, ratio


def extract_measures(fits, by_type):
    measures, profiles = [], []
    for _, row in fits.iterrows():
        eligible = str(row['ok']).lower() == 'true' and str(row['converged']).lower() == 'true'
        for event in EVENTS:
            values = row[by_type[event]].to_numpy(dtype=float) if eligible else np.full(K + 1, np.nan)
            metrics, ratios = recovery_from_betas(values)
            common = {'replicate': int(row.replicate), 'event_type': event, 'fit_eligible': eligible}
            measures.append({**common, **metrics})
            profiles.extend({**common, 'lag': lag, 'beta': values[lag], 'ratio': ratios[lag]}
                            for lag in range(K + 1))
    return pd.DataFrame(measures), pd.DataFrame(profiles)


def interval(values, attempted):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    n = len(values)
    status = ('ready' if attempted >= MIN_INFERENCE_DRAWS and
              n >= MIN_INFERENCE_DRAWS and n / attempted >= MIN_VALID_FRACTION
              else 'insufficient_bootstrap')
    # Short runs validate execution, not significance. Leave uncertainty blank
    # until >=1,000 finite converged draws and >=95% retention are available.
    low, high = np.quantile(values, [.025, .975]) if status == 'ready' else (np.nan, np.nan)
    return n, float(low), float(high), status


# Pair event contrasts within each bootstrap draw.
def summarize_recovery(job):
    point, boot = job['point'], job['boot']
    point_profiles, boot_profiles = job['profiles'], job['boot_profiles']
    attempted = len(job['boot_fits'])
    contrasts, summaries, diagnostics, profile_rows = [], [], [], []
    for event in EVENTS:
        p = point.loc[point.event_type.eq(event)].iloc[0]
        b = boot.loc[boot.event_type.eq(event)] if len(boot) else pd.DataFrame()
        for metric in (*METRICS, 'shape_A', 'lag0_beta'):
            vals = b[metric].to_numpy() if len(b) else []
            n, low, high, status = interval(vals, attempted)
            if not np.isfinite(p[metric]):
                low, high, status = np.nan, np.nan, 'point_estimate_unavailable'
            finite_values = np.asarray(vals, dtype=float)
            finite_values = finite_values[np.isfinite(finite_values)]
            bootstrap_se = float(np.std(finite_values, ddof=1)) if status == 'ready' else np.nan
            summaries.append({'event_type': event, 'metric': metric, 'estimate': p[metric],
                              'ci_low': low, 'ci_high': high,
                              'bootstrap_se': bootstrap_se, 'n_valid': n, 'n_attempted': attempted,
                              'inference_status': status,
                              'role': 'registered_recovery_measure' if metric in METRICS else 'descriptive_parameter'})
        denom = b.lag0_beta.dropna().to_numpy() if len(b) else np.array([])
        # Smallest fraction of the original lag-0 magnitude retained across bootstrap draws.
        min_abs_ratio = np.nan
        if len(denom) and np.isfinite(p.lag0_beta) and p.lag0_beta != 0:
            min_abs_ratio = float(np.min(np.abs(denom)) / abs(p.lag0_beta))
        # Relative near-zero flag is a diagnostic, never a data exclusion rule.
        diagnostics.append({'event_type': event, 'n_valid_fits': len(denom),
                            'lag0_sign_crossing_fraction': float(np.mean(denom * p.lag0_beta <= 0)) if len(denom) else np.nan,
                            'lag0_min_abs_ratio': min_abs_ratio,
                            'lag0_near_zero_fraction': float(np.mean(np.abs(denom) < .01 * abs(p.lag0_beta))) if len(denom) else np.nan,
                            'n_ineligible_mixed_fits': int((~b.fit_eligible).sum()) if len(b) else 0,
                            'curve_failures': int((b.fit_eligible & b.tau.isna()).sum()) if len(b) else 0,
                            'curve_bound_hits': int(b.curve_bound_hit.sum()) if len(b) else 0,
                            'tau_lower_bound_hits': int(np.isclose(b.tau, CURVE_BOUNDS[0][0], rtol=1e-4).sum()) if len(b) else 0,
                            'tau_upper_bound_hits': int(np.isclose(b.tau, CURVE_BOUNDS[1][0], rtol=1e-4).sum()) if len(b) else 0,
                            'A_lower_bound_hits': int(np.isclose(b.shape_A, CURVE_BOUNDS[0][1], rtol=1e-4).sum()) if len(b) else 0,
                            'A_upper_bound_hits': int(np.isclose(b.shape_A, CURVE_BOUNDS[1][1], rtol=1e-4).sum()) if len(b) else 0})
        if job['model'] == 'amount':
            # Fig. 4 uses the normalized lag estimates and one bootstrap SE.
            point_ratios = point_profiles.loc[point_profiles.event_type.eq(event)]
            for lag, estimate in zip(point_ratios.lag, point_ratios.ratio):
                vals = (boot_profiles.loc[boot_profiles.event_type.eq(event) &
                                          boot_profiles.lag.eq(lag), 'ratio'].to_numpy()
                        if len(boot_profiles) else np.array([]))
                finite = vals[np.isfinite(vals)]
                ready = (len(finite) >= MIN_INFERENCE_DRAWS and
                         len(finite) >= MIN_VALID_FRACTION * attempted and np.isfinite(estimate))
                profile_rows.append(dict(event_type=event, lag=lag, estimate=estimate,
                                         bootstrap_se=float(np.std(finite, ddof=1)) if ready else np.nan))
    for metric in METRICS:
        wide = boot.pivot(index='replicate', columns='event_type', values=metric) if len(boot) else None
        point_by_event = point.set_index('event_type')[metric]
        for a, b in CONTRASTS:
            diff = (wide[a] - wide[b]).to_numpy() if wide is not None else np.array([])
            diff = diff[np.isfinite(diff)]
            n, low, high, status = interval(diff, attempted)
            if not np.isfinite(point_by_event[a] - point_by_event[b]):
                low, high, status = np.nan, np.nan, 'point_estimate_unavailable'
            # Count paired differences crossing/equaling ZERO, not crossing the
            # observed difference. Both inclusive tails count exact zero ties.
            # Raw empirical tails, without add-one smoothing. Zero means no
            # observed crossings; it does not establish a population p of zero.
            n_le_zero, n_ge_zero = int(np.sum(diff <= 0)), int(np.sum(diff >= 0))
            p_tail = min(1., 2 * min(n_le_zero, n_ge_zero) / n) if status == 'ready' else np.nan
            contrasts.append({'metric': metric, 'type_a': a, 'type_b': b,
                              'estimate_a_minus_b': point_by_event[a] - point_by_event[b],
                              'ci_low': low, 'ci_high': high, 'p_bootstrap_approx': p_tail,
                              'n_diff_le_zero': n_le_zero, 'n_diff_ge_zero': n_ge_zero,
                              'n_diff_eq_zero': int(np.sum(diff == 0)),
                              'bootstrap_se': float(np.std(diff, ddof=1)) if status == 'ready' else np.nan,
                              'n_valid': n, 'n_attempted': attempted, 'inference_status': status})
    contrasts = pd.DataFrame(contrasts)
    job.update(contrasts=contrasts, summaries=pd.DataFrame(summaries),
               diagnostics=pd.DataFrame(diagnostics), plot_profiles=pd.DataFrame(profile_rows))


# %% Tables S3–S4 and bootstrap diagnostics
for job in analysis_jobs:
    job["point"], job["profiles"] = extract_measures(job["point_fits"], job["by_type"])
    job["boot"], job["boot_profiles"] = (
        extract_measures(job["boot_fits"], job["by_type"])
        if len(job["boot_fits"]) else (pd.DataFrame(), pd.DataFrame())
    )
    summarize_recovery(job)

    model = job["model"]
    number = "S3" if model == "amount" else "S4"
    print(f"\nTable {number} · {H3_STUDY_NAMES[job['sample']]} · {model} model")
    fits = job["boot_fits"]
    if len(fits):
        eligible = bool_column(fits.ok) & bool_column(fits.converged)
        singular = bool_column(fits.singular.fillna(False))
        print(f"Bootstrap fits retained {eligible.sum():,}/{len(fits):,} · "
              f"retained singular fits {(eligible & singular).sum():,}")
    print(job["point"][["event_type", *METRICS, "shape_A"]].to_string(index=False))
    published = job["contrasts"].assign(
        measure=lambda table: table["metric"].map(METRIC_LABELS),
        first_event=lambda table: table["type_a"].map(LABELS),
        second_event=lambda table: table["type_b"].map(LABELS),
        p=lambda table: table["p_bootstrap_approx"].map(
            lambda value: "<.001" if value < .001 else f"{value:.3f}", na_action="ignore"
        ),
    )
    print(published[["measure", "first_event", "second_event", "estimate_a_minus_b",
           "ci_low", "ci_high", "p", "n_valid", "n_attempted"]].to_string(index=False))
    print(job["diagnostics"].to_string(index=False))

# %% Recovery asymmetry by event magnitude
# Compare the loss–gain difference for major events with the same difference
# for ordinary events. Pair all four measures within each bootstrap draw.

def summarize_recovery_asymmetry(job):
    """Direct paired-bootstrap difference of differences; retain signed results."""
    if job['model'] != 'amount':
        raise ValueError('Exploratory recovery asymmetry uses the primary amount model')
    event_order = ['big_loss', 'big_win', 'small_loss', 'small_win']
    point = job['point'].set_index('event_type', verify_integrity=True)
    if not set(event_order).issubset(point.index):
        raise ValueError('All four original-data event estimates are required')
    boot = job['boot']
    attempted = len(job['boot_fits'])
    rows = []
    for metric in METRICS:
        major_gap = point.loc['big_loss', metric] - point.loc['big_win', metric]
        small_gap = point.loc['small_loss', metric] - point.loc['small_win', metric]
        estimate = major_gap - small_gap
        if len(boot):
            wide = boot.pivot(index='replicate', columns='event_type', values=metric)
            if not set(event_order).issubset(wide.columns):
                raise ValueError('All four bootstrap event types are required')
            four = wide[event_order].to_numpy(dtype=float)
            four = four[np.isfinite(four).all(axis=1)]
            differences = (four[:, 0] - four[:, 1]) - (four[:, 2] - four[:, 3])
            differences = differences[np.isfinite(differences)]
        else:
            differences = np.array([], dtype=float)
        n, low, high, status = interval(differences, attempted)
        if not np.isfinite(estimate):
            low, high, status = np.nan, np.nan, 'point_estimate_unavailable'
        n_le = int(np.sum(differences <= 0))
        n_ge = int(np.sum(differences >= 0))
        p_tail = min(1., 2 * min(n_le, n_ge) / n) if status == 'ready' else np.nan
        rows.append({
            'study': job['sample'], 'model': job['model'], 'role': 'exploratory',
            'metric': metric,
            'contrast': '(big_loss - big_win) - (small_loss - small_win)',
            'major_loss_minus_gain': major_gap, 'small_loss_minus_gain': small_gap,
            'estimate_difference_of_differences': estimate,
            'ci_low': low, 'ci_high': high, 'p_bootstrap_approx': p_tail,
            'n_diff_le_zero': n_le, 'n_diff_ge_zero': n_ge,
            'n_diff_eq_zero': int(np.sum(differences == 0)),
            'bootstrap_se': float(np.std(differences, ddof=1)) if status == 'ready' else np.nan,
            'n_valid': n, 'n_attempted': attempted, 'inference_status': status,
        })
    return pd.DataFrame(rows)


recovery_asymmetry_tables = []
for job in primary_jobs:
    table = summarize_recovery_asymmetry(job)
    recovery_asymmetry_tables.append(table)


if recovery_asymmetry_tables:
    recovery_asymmetry = pd.concat(recovery_asymmetry_tables, ignore_index=True)
    print("\nLoss–gain recovery differences for major versus ordinary events")
    print(recovery_asymmetry[["study", "metric", "estimate_difference_of_differences",
          "ci_low", "ci_high", "p_bootstrap_approx", "n_valid"]].to_string(index=False))


# %% Figure 4 — Mood recovery following different event types
# The top panels plot normalized coefficients and SE bands. The bottom panels
# compare signed AUC, initial recovery and recovery timescale between event types.
# Skip the paper figures when the run is too short to estimate uncertainty.
plot_recovery = bool(primary_jobs) and all(
    job['contrasts'].inference_status.eq('ready').all() for job in primary_jobs
)
if primary_jobs and not plot_recovery:
    print('Skipping Figs. 4, S2 and S3 because bootstrap inference is incomplete.')
SHOW_PROFILE_SE = True
profile_colors = {'small_loss': '#e67e22', 'small_win': '#56B4E9',
                  'big_loss': 'red', 'big_win': 'blue'}
profile_labels = {'small_loss': 'Small loss', 'small_win': 'Small win',
                  'big_loss': 'Major loss', 'big_win': 'Major win'}
if plot_recovery:
    fig4 = plt.figure(figsize=(15, 19.5))
    panel_A, panel_B = fig4.subfigures(
        2, 1, height_ratios=[12, 7.5], hspace=0)
    panel_A.text(-.005, .990, 'A', fontsize=46, fontweight='bold', va='top')
    panel_B.text(-.005, .990, 'B', fontsize=46, fontweight='bold', va='top')
    with sns.axes_style('whitegrid'), sns.plotting_context('notebook', font_scale=1.4):
        fig_h3_amount_combined_recovery = panel_A
        axes_h3_amount_combined_recovery = panel_A.subplots(
            2, len(primary_jobs),
            sharex=True, sharey=True, squeeze=False)
        for column, job in enumerate(primary_jobs):
            ax = axes_h3_amount_combined_recovery[0, column]
            table = job['plot_profiles']
            for event in EVENTS:
                q = table.loc[table.event_type.eq(event)].sort_values('lag')
                x = q.lag.to_numpy()
                if SHOW_PROFILE_SE:
                    ready = np.isfinite(q.bootstrap_se)
                    if ready.any():
                        ax.fill_between(
                            x, q.estimate.to_numpy() - q.bootstrap_se.to_numpy(),
                            q.estimate.to_numpy() + q.bootstrap_se.to_numpy(),
                            where=ready.to_numpy(), color=profile_colors[event], alpha=.10,
                            linewidth=0, zorder=1)
                # Lag 0 is shared by all events; draw one neutral marker below.
                point_lags = q.lag.ne(0).to_numpy()
                ax.scatter(x[point_lags], q.estimate.to_numpy()[point_lags], color=profile_colors[event], s=48,
                           edgecolors='white', linewidths=.5, label=profile_labels[event], zorder=3)
                estimate = job['point'].loc[job['point'].event_type.eq(event)].iloc[0]
                if np.isfinite(estimate.tau) and np.isfinite(estimate.shape_A):
                    fine = np.linspace(0, 15, 400)
                    ax.plot(fine, stretched(fine, estimate.tau, estimate.shape_A),
                            color=profile_colors[event], linewidth=2.5, alpha=.60, zorder=2)
            # All normalized profiles equal one at lag 0. The white rim
            # separates this shared point from the colored lines and arrows.
            if np.isfinite(table.loc[table.lag.eq(0), 'estimate']).any():
                ax.scatter([0], [1], s=85, facecolor='#666666', edgecolor='white',
                           linewidth=1.5, zorder=6)
            ax.axhline(0, color='gray', linestyle='--', linewidth=1.5, alpha=.5)
            ax.set_xlim(-.75, 15.75)
            ax.set_xticks(np.arange(0, 16))
            ax.set_xlabel('Lag (mood reports since event)', fontsize=22, labelpad=10)
            ax.tick_params(axis='x', labelbottom=True)
            ax.set_ylabel('Fraction of immediate (lag 0)\neffect remaining' if column == 0 else '',
                          fontsize=22, labelpad=0)
            ax.set_title(H3_STUDY_NAMES[job['sample']], fontsize=28, pad=14)
            ax.tick_params(axis='both', labelsize=18)
            ax.set_axisbelow(True)
            ax.grid(True, axis='both', color='#cccccc', linewidth=.9, alpha=.5)
            # Per-study point-fit parameters; retain the paper's event order.
            handles, labels = ax.get_legend_handles_labels()
            legend_handles = dict(zip(labels, handles))
            legend_events = ['big_loss', 'big_win', 'small_loss', 'small_win']
            fit_parameters = job['point'].set_index('event_type')
            legend_labels = []
            for event in legend_events:
                tau_value = fit_parameters.loc[event, 'tau']
                a_value = fit_parameters.loc[event, 'shape_A']
                parameter_text = (rf'$\tau={tau_value:.2f}$ ($A={a_value:.2f}$)'
                                  if np.isfinite(tau_value) and np.isfinite(a_value)
                                  else 'fit unavailable')
                legend_labels.append(f'{profile_labels[event]}   {parameter_text}')
            # Match the visible dots over the fitted lines in each event key.
            from matplotlib.colors import to_rgba
            ordered_handles = [Line2D(
                [], [], color=to_rgba(profile_colors[event], .60), linewidth=2.5,
                marker='o', markersize=6, markerfacecolor=profile_colors[event],
                markeredgecolor='white', markeredgewidth=.5) for event in legend_events]
            if column == 0:
                # Continue the event legend with the visual meaning of lines/dots.
                from matplotlib.lines import Line2D
                ordered_handles.extend([
                    Line2D([], [], color='#555555', marker='o', linestyle='None', markersize=6),
                    Line2D([], [], color='#555555', linewidth=2.5, alpha=.60)])
                legend_labels.extend([r'Remaining effect ($\beta_j/\beta_0$)', 'Fitted recovery curve'])
            ax.legend(ordered_handles, legend_labels,
                      loc='upper right', fontsize=13.5, frameon=True,
                      handletextpad=.4, handlelength=1.5, borderpad=.6,
                      framealpha=.9, facecolor='white', edgecolor='#cccccc')
        for column, job in enumerate(primary_jobs):
            ax = axes_h3_amount_combined_recovery[1, column]
            table = job['plot_profiles']
            legend_values = {}
            for event in EVENTS:
                q = table.loc[table.event_type.eq(event)].sort_values('lag')
                x = q.lag.to_numpy()
                estimate = job['point'].loc[job['point'].event_type.eq(event)].iloc[0]
                auc_rows = q.loc[q.lag.between(1, K)]
                auc_x = auc_rows.lag.to_numpy(dtype=float)
                auc_y = auc_rows.estimate.to_numpy(dtype=float)
                auc_value = np.nan
                if np.array_equal(auc_x, np.arange(1, K + 1)) and np.isfinite(auc_y).all():
                    auc_value = float(trapezoid(auc_y, x=auc_x))
                    if not np.isclose(auc_value, estimate.auc_lingering, rtol=1e-10, atol=1e-10):
                        raise ValueError('Shaded AUC differs from the reported recovery AUC')
                    ax.fill_between(auc_x, auc_y, 0, color=profile_colors[event],
                                    alpha=.13, linewidth=0, zorder=1)
                    ax.plot(auc_x, auc_y, linestyle=':', color=profile_colors[event],
                            linewidth=1, alpha=.7, zorder=2)
                # Lag 0 is shared by all events; draw one neutral marker below.
                point_lags = q.lag.ne(0).to_numpy()
                ax.scatter(x[point_lags], q.estimate.to_numpy()[point_lags], color=profile_colors[event], s=48,
                           edgecolors='white', linewidths=.5, zorder=3)
                initial = q.loc[q.lag.isin([0, 1])].sort_values('lag')
                initial_drop = np.nan
                if np.array_equal(initial.lag.to_numpy(), [0, 1]) and np.isfinite(initial.estimate).all():
                    initial_drop = float(1 - initial.estimate.iloc[1])
                    # Gentle leftward curves separate event arrows; endpoints stay unchanged.
                    # One filled path with no stroke avoids dark overlapping head edges.
                    arrow_curvature = {'big_loss': .10, 'small_loss': .07,
                                       'small_win': .15, 'big_win': .21}.get(event, 0)
                    ax.annotate('', xy=(1, initial.estimate.iloc[1]),
                                xytext=(0, initial.estimate.iloc[0]),
                                arrowprops=dict(arrowstyle='simple,tail_width=.16,head_width=.55,head_length=.6',
                                                facecolor=profile_colors[event], edgecolor='none',
                                                connectionstyle=f'arc3,rad={arrow_curvature}',
                                                lw=0, mutation_scale=25, alpha=.50,
                                                shrinkA=0, shrinkB=0), zorder=4)
                legend_values[event] = (auc_value, initial_drop)
            # All normalized profiles equal one at lag 0. The white rim
            # separates this shared point from the colored lines and arrows.
            if np.isfinite(table.loc[table.lag.eq(0), 'estimate']).any():
                ax.scatter([0], [1], s=85, facecolor='#666666', edgecolor='white',
                           linewidth=1.5, zorder=6)
            ax.axhline(0, color='gray', linestyle='--', linewidth=1.5, alpha=.5)
            ax.set_xlim(-.75, 15.75)
            ax.set_xticks(np.arange(0, 16))
            ax.set_xlabel('Lag (mood reports since event)', fontsize=22, labelpad=10)
            ax.set_ylabel('Fraction of immediate (lag 0)\neffect remaining' if column == 0 else '',
                          fontsize=22, labelpad=0)
            ax.tick_params(axis='both', labelsize=18)
            ax.set_axisbelow(True)
            ax.grid(True, axis='both', color='#cccccc', linewidth=.9, alpha=.5)
            # Editable visual legend: event, signed AUC, initial attenuation.
            # The AUC swatch uses exactly the plotted area's color and alpha.
            legend_rows = []
            for event in ['big_loss', 'big_win', 'small_loss', 'small_win']:
                color = profile_colors[event]
                auc_value, initial_drop = legend_values[event]
                dot = DrawingArea(16, 28, 0, 0)
                dot.add_artist(Line2D([8], [14], marker='o', markersize=8,
                                      color=color, linestyle='None'))
                name = DrawingArea(86, 28, 0, 0)
                name.add_artist(Text(0, 14, profile_labels[event], fontsize=14,
                                     va='center', ha='left'))
                area = DrawingArea(92, 28, 0, 0)
                area.add_artist(Rectangle((0, 3), 92, 22, facecolor=color,
                                          alpha=.13, edgecolor='none'))
                auc_text = f'AUC: {auc_value:.2f}' if np.isfinite(auc_value) else 'AUC: NA'
                area.add_artist(Text(46, 14, auc_text, fontsize=13.5,
                                     va='center', ha='center'))
                arrow = DrawingArea(26, 28, 0, 0)
                arrow.add_artist(FancyArrowPatch((3, 23), (23, 5), arrowstyle='simple,tail_width=.16,head_width=.55,head_length=.6',
                                                facecolor=color, edgecolor='none', linewidth=0,
                                                mutation_scale=15, alpha=.50))
                # Drop = 1 - r1, the vertical reduction shown by the lag-0→1 arrow.
                drop_text = f'Drop: {initial_drop:.2f}' if np.isfinite(initial_drop) else 'Drop: NA'
                reduction = TextArea(drop_text, textprops={'fontsize': 13.5})
                # Extra gap between the AUC swatch and arrow.
                auc_arrow_gap = DrawingArea(10, 28, 0, 0)
                legend_rows.append(HPacker(children=[dot, name, area, auc_arrow_gap, arrow, reduction],
                                           align='center', pad=0, sep=6))
            legend_box = AnchoredOffsetbox(
                loc='upper right', child=VPacker(children=legend_rows, align='left', pad=0, sep=3),
                # Vertical anchor: 1.00 = original; 1.01 raises the box slightly.
                bbox_to_anchor=(1.005, 1.005), bbox_transform=ax.transAxes,
                pad=.4, borderpad=.3, frameon=True)
            legend_box.patch.set(facecolor='white', edgecolor='#cccccc', alpha=.9)
            ax.add_artist(legend_box)
            # Headroom keeps the enlarged legend clear of the lag estimates.
            ax.set_ylim(top=max(1.10, ax.get_ylim()[1]))
        fig_h3_amount_combined_recovery.subplots_adjust(
            left=.085, right=.985, top=.93, bottom=.08, wspace=.025, hspace=.25)
        # Boxed equation at the top of the left panel, beside the legend.
        from matplotlib.offsetbox import AnchoredOffsetbox, TextArea, VPacker
        left_panel_bounds = axes_h3_amount_combined_recovery[0, 0].get_position()
        formula_x = (left_panel_bounds.x0 + left_panel_bounds.x1) / 2
        formula_key = VPacker(children=[
            TextArea('Recovery function fit', textprops={'fontsize': 14, 'fontweight': 'bold'}),
            TextArea(r'$f(j)=\exp\!\left[-\left(\frac{j}{\tau}\right)^{\,{}^{A}}\right]$',
                     textprops={'fontsize': 21, 'math_fontfamily': 'stix'}),
            TextArea(r'$\tau$ — recovery timescale',
                     textprops={'fontsize': 12, 'math_fontfamily': 'stix'}),
            TextArea(r'$A$ — stretching exponent',
                     textprops={'fontsize': 12, 'math_fontfamily': 'stix'})],
            align='center', pad=0, sep=5)
        formula_box = AnchoredOffsetbox(
            loc='upper center', child=formula_key, pad=.6, borderpad=0,
            bbox_to_anchor=(.29, .98), bbox_transform=axes_h3_amount_combined_recovery[0, 0].transAxes,
            frameon=True)
        formula_box.patch.set(facecolor='white', edgecolor='#b0b0b0', linewidth=1)
        fig_h3_amount_combined_recovery.add_artist(formula_box)
        # One continuous study divider spans both rows, matching 02's layout.
        for column in range(1, axes_h3_amount_combined_recovery.shape[1]):
            for row in range(2):
                axes_h3_amount_combined_recovery[row, column - 1].spines['right'].set_visible(False)
                axes_h3_amount_combined_recovery[row, column].spines['left'].set_visible(False)
            separator_x = axes_h3_amount_combined_recovery[0, column].get_position().x0
            fig_h3_amount_combined_recovery.add_artist(Line2D(
                [separator_x, separator_x],
                [axes_h3_amount_combined_recovery[1, column].get_position().y0,
                 axes_h3_amount_combined_recovery[0, column].get_position().y1],
                transform=fig_h3_amount_combined_recovery.transSubfigure, color='black', linewidth=1.4,
                solid_capstyle='butt', clip_on=False))

# Panel B — Between-event contrasts
contrast_metric_order = ['auc_lingering', 'initial_drop', 'tau']
contrast_display_order = [('big_loss', 'big_win'), ('big_loss', 'small_loss'),
                          ('big_win', 'small_win'), ('small_loss', 'small_win')]
contrast_display_labels = {'big_loss': 'Major loss', 'big_win': 'Major win',
                           'small_loss': 'Small loss', 'small_win': 'Small win'}
contrast_display_colors = ['#8E62B5', '#D85757', '#4E8FC4', '#D49A32']
contrast_metric_labels = {'auc_lingering': 'Lingering effect (AUC)',
                          'initial_drop': 'Initial recovery (drop)',
                          'tau': r'Recovery timescale ($\tau$)'}
if plot_recovery:
    with sns.axes_style('whitegrid'):
        fig_h3_amount_contrasts = panel_B
        axes_h3_amount_contrasts = panel_B.subplots(
            1, 3, sharey=True, squeeze=False)
        for column, metric in enumerate(contrast_metric_order):
            ax = axes_h3_amount_contrasts[0, column]
            if metric == 'tau':
                ax.set_xscale('symlog', linthresh=1., linscale=1.)
            all_limits = [0.]
            for pair_index, (a, b) in enumerate(contrast_display_order):
                baseline = len(contrast_display_order) - 1 - pair_index
                color = contrast_display_colors[pair_index]
                if pair_index % 2 == 0:
                    ax.axhspan(baseline - .5, baseline + .5, color='#f7f7f7', zorder=0)
                for study_index, job in enumerate(primary_jobs):
                    q = job['contrasts'].loc[job['contrasts'].metric.eq(metric)].set_index(['type_a', 'type_b'])
                    direction = 1. if (a, b) in q.index else -1.
                    source_pair = (a, b) if direction == 1 else (b, a)
                    old = q.loc[source_pair]
                    point = direction * old.estimate_a_minus_b
                    low, high = ((old.ci_low, old.ci_high) if direction == 1
                                 else (-old.ci_high, -old.ci_low))
                    # Small vertical offsets separate the studies within each comparison.
                    y = baseline + .23 - .46 * study_index
                    discovery = job['sample'] == 1
                    if old.inference_status == 'ready':
                        ax.plot([low, high], [y, y], color=color, linewidth=2.2,
                                linestyle='-', zorder=3)
                        ax.vlines([low, high], y - .085, y + .085,
                                  color=color, linewidth=1.6, zorder=3)
                        all_limits.extend([low, high])
                        p_value = old.p_bootstrap_approx
                        significance = ('***' if p_value < .001 else '**' if p_value < .01
                                        else '*' if p_value < .05 else 'n.s.')
                        if np.isfinite(p_value) and np.isfinite(point):
                            ax.annotate(significance, xy=(point, y), xytext=(0, 2 if significance != 'n.s.' else 5.5),
                                        textcoords='offset points', ha='center', va='bottom',
                                        fontsize=18.5, fontweight='bold', color=color, zorder=5)
                        # The thick bar spans one bootstrap SE on either side of the estimate.
                        se = old.bootstrap_se
                        if np.isfinite(point) and np.isfinite(se):
                            ax.plot([point - se, point + se], [y, y], color=color,
                                    linewidth=5.5, solid_capstyle='butt',
                                    linestyle='-', zorder=3.2)
                            all_limits.extend([point - se, point + se])
                    if np.isfinite(point):
                        ax.scatter(point, y, s=84,
                                   facecolor='black' if discovery else 'white',
                                   edgecolor='black',
                                   linewidth=1.4, zorder=4)
                        all_limits.append(point)
            ax.axvline(0, color='#788391', ls='--', lw=1.1, zorder=1)
            support = np.asarray(all_limits, dtype=float)
            support = support[np.isfinite(support)]
            transform = ax.xaxis.get_transform()
            extent = transform.transform(support)
            span = max(float(extent.max() - extent.min()), .1)
            ax.set_xlim(transform.inverted().transform([extent.min() - .12 * span,
                                                       extent.max() + .12 * span]))
            if metric == 'tau':
                ticks = np.array([-100, -10, -1, 0, 1, 10, 100])
                low_x, high_x = ax.get_xlim()
                ax.set_xticks(ticks[(ticks >= low_x) & (ticks <= high_x)])
                ax.xaxis.set_major_formatter(ScalarFormatter())
            else:
                ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.set_yticks(range(len(contrast_display_order)),
                [f'{contrast_display_labels[a]}\nminus\n{contrast_display_labels[b]}'
                 for a, b in reversed(contrast_display_order)])
            ax.set_ylim(-.5, len(contrast_display_order) - .5)
            ax.tick_params(axis='x', labelsize=15)
            ax.tick_params(axis='y', labelsize=18.5)
            for comparison_label in ax.get_yticklabels():
                comparison_label.set_multialignment('center')
            ax.set_title(contrast_metric_labels[metric], fontsize=22, pad=15)
            ax.set_xlabel('Difference (symlog)' if metric == 'tau' else 'Difference',
                          fontsize=18.5, labelpad=11)
            ax.set_axisbelow(True)
            ax.grid(axis='y', visible=False)
            ax.grid(axis='x', color='#cccccc', linewidth=.8, alpha=.5)
        # Significance: * p<.05, ** p<.01, *** p<.001; n.s. otherwise.
        # One shared legend: study style and the exact meaning of points/whiskers.
        # Invisible errorbar proxy gives the legend real whisker caps.
        ci_legend_handle = ax.errorbar(
            [np.nan], [np.nan], xerr=[1.], fmt='none', ecolor='#555555',
            elinewidth=1.6, capsize=5, capthick=1.6, label='95% bootstrap CI')
        fig_h3_amount_contrasts.legend(handles=[
            Line2D([], [], color='#555555', linestyle='-', marker='o', markersize=7.5,
                   markerfacecolor='black', markeredgecolor='black', label='Discovery study'),
            Line2D([], [], color='#555555', linestyle='-', marker='o', markersize=7.5,
                   markerfacecolor='white', markeredgecolor='black', label='Replication study'),
            Line2D([], [], color='#555555', marker='o', linestyle='None', markersize=7.5,
                   label='Original-data difference'),
            Line2D([], [], color='#555555', linewidth=5.5, solid_capstyle='butt',
                   label='±1 bootstrap SE'),
            ci_legend_handle],
            loc='lower center', bbox_to_anchor=(.53, .02), ncol=5,
            columnspacing=1.2, handletextpad=.6,
            frameon=False, fontsize=16.5)
        fig_h3_amount_contrasts.subplots_adjust(
            left=.085, right=.985, top=.90, bottom=.20, wspace=.065)
        plt.show()


# %% Figure S2 — Mood recovery measures across event types
# Whiskers show bootstrap percentiles 2.5 and 97.5. Dots show point estimates.
SHOW_BOOTSTRAP_OUTLIERS = False
measure_order = ['auc_lingering', 'initial_drop', 'tau']
measure_event_order = ['big_loss', 'big_win', 'small_loss', 'small_win']
measure_labels = {'auc_lingering': 'Lingering-effect AUC',
                  'initial_drop': 'Initial recovery',
                  'tau': r'Recovery timescale ($\tau$)'}
measure_event_labels = {'big_loss': 'Major loss', 'big_win': 'Major gain',
                        'small_loss': 'Small loss', 'small_win': 'Small gain'}
if plot_recovery:
    tau_support = []
    for job in primary_jobs:
        q_tau = job['summaries'].loc[job['summaries'].metric.eq('tau')]
        tau_support.extend(q_tau.estimate.to_numpy())
        ready_tau = q_tau.loc[q_tau.inference_status.eq('ready')]
        for column in ['ci_low', 'ci_high']:
            tau_support.extend(ready_tau[column].to_numpy())
    tau_support = np.asarray(tau_support, dtype=float)
    tau_positive = tau_support[np.isfinite(tau_support) & (tau_support > 0)]
    tau_floor = float(tau_positive.min() * .7) if len(tau_positive) else .05
    tau_ceiling = float(tau_positive.max() * 1.35) if len(tau_positive) else 100.
    with sns.axes_style('whitegrid'):
        fig_s2, axes_h3_amount_measures_boxplots = plt.subplots(
            3, len(primary_jobs), figsize=(3.9 * len(primary_jobs), 12.5),
            sharey='row', squeeze=False)
        for row_index, metric in enumerate(measure_order):
            for column, job in enumerate(primary_jobs):
                ax = axes_h3_amount_measures_boxplots[row_index, column]
                if metric == 'tau':
                    ax.set_yscale('log')
                    ax.set_ylim(tau_floor, tau_ceiling)
                    ax.yaxis.set_major_locator(LogLocator(base=10))
                    ax.yaxis.set_major_formatter(LogFormatterSciNotation(base=10))
                q = job['summaries'].loc[job['summaries'].metric.eq(metric)].set_index('event_type')
                for x, event in enumerate(measure_event_order):
                    estimate = q.loc[event]
                    values = (job['boot'].loc[job['boot'].event_type.eq(event), metric].to_numpy(dtype=float)
                              if len(job['boot']) else np.array([]))
                    values = values[np.isfinite(values)]
                    if len(values):
                        low, q1, median, q3, high = np.quantile(values, [.025, .25, .5, .75, .975])
                        if estimate.inference_status == 'ready':
                            np.testing.assert_allclose([low, high], [estimate.ci_low, estimate.ci_high],
                                                       rtol=1e-9, atol=1e-10)
                        stats = dict(q1=q1, med=median, q3=q3, whislo=low, whishi=high,
                                     fliers=values[(values < low) | (values > high)])
                        ax.bxp([stats], positions=[x], widths=.58, patch_artist=True,
                               showfliers=SHOW_BOOTSTRAP_OUTLIERS, manage_ticks=False,
                               boxprops=dict(facecolor=to_rgba(COLORS[event], .16),
                                             edgecolor=to_rgba(COLORS[event], .65), linewidth=1.5),
                               medianprops=dict(color=COLORS[event], linewidth=2.2),
                               whiskerprops=dict(color=COLORS[event], linewidth=1.3),
                               capprops=dict(color=COLORS[event], linewidth=1.3),
                               flierprops=dict(marker='.', markersize=2,
                                   markerfacecolor=COLORS[event], markeredgecolor='none', alpha=.2),
                               zorder=3)
                    ax.scatter(x, estimate.estimate, color=COLORS[event], s=55,
                               edgecolor='white', linewidth=.8, zorder=5)
                if metric != 'tau':
                    ax.axhline(0, color='#87909B', lw=.8, zorder=1)
                    ax.margins(y=.15)
                ax.set_xticks(range(len(measure_event_order)),
                    [measure_event_labels[event].replace(' ', '\n', 1) for event in measure_event_order])
                ax.tick_params(axis='both', labelsize=14)
                ax.set_xlim(-.6, 3.6)
                ax.set_axisbelow(True)
                ax.grid(axis='x', visible=False)
                ax.grid(axis='y', color='#cccccc', linewidth=.8, alpha=.5)
                if row_index == 0:
                    ax.set_title(H3_STUDY_NAMES[job['sample']], fontsize=23, pad=18)
                if column == 0:
                    ax.set_ylabel(measure_labels[metric], fontsize=18, labelpad=5, linespacing=.95)
        # Separate the original-data point from the bootstrap median.
        legend_handles = [
            Line2D([], [], marker='o', linestyle='None', color='#555555', markersize=8,
                   markeredgecolor='white', label='Original-data estimate'),
            Patch(facecolor=to_rgba('#555555', .16), edgecolor='#777777',
                  label='Bootstrap 25th–75th\npercentiles'),
            Line2D([], [], color='#555555', linewidth=2.2, label='Bootstrap median')]
        whisker_handle = axes_h3_amount_measures_boxplots[0, 0].errorbar(
            [np.nan], [np.nan], yerr=[1.], fmt='none', ecolor='#555555', elinewidth=1.3, capsize=4,
            label='Bootstrap 2.5th–97.5th\npercentiles')
        legend_handles.append(whisker_handle)
        axes_h3_amount_measures_boxplots[0, -1].legend(handles=legend_handles, loc='upper right',
            fontsize=11.5, frameon=True, framealpha=.95, edgecolor='#cccccc')
        fig_s2.subplots_adjust(
            left=.13, right=.985, top=.94, bottom=.06, hspace=.23, wspace=.025)
        # Align all row titles despite different tick-label widths (including log tau).
        fig_s2.align_ylabels(axes_h3_amount_measures_boxplots[:, 0])
        # Continuous black study divider, as in the other paper figures.
        for column in range(1, len(primary_jobs)):
            for row in range(3):
                axes_h3_amount_measures_boxplots[row, column - 1].spines['right'].set_visible(False)
                axes_h3_amount_measures_boxplots[row, column].spines['left'].set_visible(False)
            separator_x = axes_h3_amount_measures_boxplots[0, column].get_position().x0
            fig_s2.add_artist(Line2D(
                [separator_x, separator_x],
                [axes_h3_amount_measures_boxplots[2, column].get_position().y0,
                 axes_h3_amount_measures_boxplots[0, column].get_position().y1],
                transform=fig_s2.transFigure, color='black', linewidth=1.4,
                solid_capstyle='butt', clip_on=False))
        plt.show()


# %% Figure S3 — Bootstrap distributions of between-event differences
# Darker shading marks the smaller bootstrap tail. The timescale axis is
# symmetric logarithmic with a linear region from −1 to +1.
if plot_recovery:
    # Repeat the same study colors for every comparison and metric.
    distribution_study_colors = {1: '#4E79A7', 2: '#D99038'}
    distribution_tail_colors = {1: '#174A75', 2: '#934B0C'}
    distribution_contrasts = [('big_loss', 'big_win'), ('big_loss', 'small_loss'),
                              ('big_win', 'small_win'), ('small_loss', 'small_win')]
    distribution_labels = {'big_loss': 'Major loss', 'big_win': 'Major win',
                           'small_loss': 'Small loss', 'small_win': 'Small win'}
    # Compact row geometry; equal comparison bands each contain both studies.
    distribution_row_step = 1.25
    distribution_peak_height = .65
    difference_plot_rows, difference_plot_values = [], {}
    # Verify each distribution against the corresponding Table S3 contrast.
    for job in primary_jobs:
        for metric in METRICS:
            wide = (job['boot'].pivot(index='replicate', columns='event_type', values=metric)
                    if len(job['boot']) else pd.DataFrame(columns=EVENTS))
            for pair_index, (a, b) in enumerate(distribution_contrasts):
                diff = (wide[a] - wide[b]).to_numpy(dtype=float)
                diff = diff[np.isfinite(diff)]
                contrasts = job['contrasts'].loc[job['contrasts'].metric.eq(metric)].set_index(['type_a', 'type_b'])
                forward = (a, b) in contrasts.index
                old = contrasts.loc[(a, b) if forward else (b, a)]
                estimate = old.estimate_a_minus_b if forward else -old.estimate_a_minus_b
                ci_low, ci_high = ((old.ci_low, old.ci_high) if forward
                                   else (-old.ci_high, -old.ci_low))
                n_le, n_ge = int(np.sum(diff <= 0)), int(np.sum(diff >= 0))
                n = len(diff)
                smaller_side = 'le_zero' if n_le <= n_ge else 'ge_zero'
                p = min(1., 2 * min(n_le, n_ge) / n) if n and old.inference_status == 'ready' else np.nan
                if old.inference_status == 'ready':
                    if n != old.n_valid or not np.isclose(p, old.p_bootstrap_approx, atol=1e-14):
                        raise ValueError('Distribution counts differ from saved bootstrap inference')
                    np.testing.assert_allclose(np.quantile(diff, [.025, .975]),
                                               [ci_low, ci_high], rtol=1e-9, atol=1e-10)
                difference_plot_values[(job['sample'], metric, a, b)] = diff
                difference_plot_rows.append(dict(study=job['sample'], model=job['model'],
                    metric=metric, type_a=a, type_b=b,
                    estimate=estimate, ci_low=ci_low, ci_high=ci_high,
                    n_valid=n, n_attempted=len(job['boot_fits']), n_le_zero=n_le, n_ge_zero=n_ge,
                    n_equal_zero=int(np.sum(diff == 0)), smaller_tail=smaller_side,
                    p_bootstrap_approx=p, inference_status=old.inference_status))
    difference_plot_summary = pd.DataFrame(difference_plot_rows)
    # Pair each Discovery distribution with its Replication counterpart.
    distribution_order = [(pair_index, job, a, b)
                          for pair_index, (a, b) in enumerate(distribution_contrasts) for job in primary_jobs]
    metric_order = ['auc_lingering', 'initial_drop', 'tau']
    metric_titles = {'auc_lingering': 'Lingering effect (AUC)',
                     'initial_drop': 'Initial recovery (drop)',
                     'tau': r'Recovery timescale ($\tau$)'}
    metric_axis_labels = {'auc_lingering': 'Difference',
                          'initial_drop': 'Difference',
                          'tau': 'Difference (symlog)'}
    with sns.axes_style('whitegrid'):
        fig_s3, axes_h3_amount_bootstrap_distributions = plt.subplots(
            1, 3, figsize=(19, 1.15 * len(distribution_order) + 2.3),
            sharey=True, squeeze=False)
        for column, metric in enumerate(metric_order):
            ax = axes_h3_amount_bootstrap_distributions[0, column]
            if metric == 'tau':
                ax.set_xscale('symlog', linthresh=1., linscale=1.)
            metric_arrays = [v for key, v in difference_plot_values.items() if key[1] == metric and len(v)]
            pooled = np.concatenate(metric_arrays) if metric_arrays else np.array([0.])
            coordinate_transform = ax.xaxis.get_transform()
            transformed = coordinate_transform.transform(pooled)
            transformed_edges = np.histogram_bin_edges(transformed, bins=85)
            transformed_edges = np.unique(np.r_[transformed_edges, 0.])
            edges = coordinate_transform.inverted().transform(transformed_edges)
            # Put text on the side with more space, away from the zero reference.
            annotation_on_left = (0. - transformed_edges[0]) > (transformed_edges[-1] - 0.)
            annotation_x = .02 if annotation_on_left else .98
            annotation_alignment = 'left' if annotation_on_left else 'right'
            # Exact half-row boundaries give gray and white comparison groups
            # identical heights, with no overlap or gaps (including edge groups).
            rows_per_pair = len(primary_jobs)
            for pair_index in range(len(distribution_contrasts)):
                if pair_index % 2 == 0:
                    first = pair_index * rows_per_pair
                    last = first + rows_per_pair - 1
                    ax.axhspan(distribution_row_step * (len(distribution_order) - 1 - last) - distribution_row_step / 2,
                               distribution_row_step * (len(distribution_order) - 1 - first) + distribution_row_step / 2,
                               color='#f5f5f5', zorder=0)
            for row_index, (pair_index, job, a, b) in enumerate(distribution_order):
                row_center = distribution_row_step * (len(distribution_order) - 1 - row_index)
                y = row_center - .30
                result = difference_plot_summary.loc[(difference_plot_summary.study == job['sample']) &
                    (difference_plot_summary.metric == metric) &
                    (difference_plot_summary.type_a == a) & (difference_plot_summary.type_b == b)].iloc[0]
                diff = difference_plot_values[(job['sample'], metric, a, b)]
                color = distribution_study_colors[job['sample']]
                is_discovery = job['sample'] == 1
                if len(diff):
                    counts, _ = np.histogram(diff, bins=edges)
                    density = counts / (len(diff) * np.diff(transformed_edges))
                    height_scale = distribution_peak_height / density.max() if density.max() else 0.
                    heights = np.r_[density, density[-1]] * height_scale
                    ax.fill_between(edges, y, y + heights, step='post', color=color,
                                    alpha=.30, linewidth=0, zorder=2)
                    ax.step(edges, y + heights, where='post', color=color,
                            linestyle='-', linewidth=1.5, zorder=3)
                    tail_values = diff[diff <= 0] if result.smaller_tail == 'le_zero' else diff[diff >= 0]
                    tail_counts, _ = np.histogram(tail_values, bins=edges)
                    tail_density = tail_counts / (len(diff) * np.diff(transformed_edges))
                    # Opaque darker shade matches this study's distribution color.
                    tail_color = distribution_tail_colors[job['sample']]
                    tail_heights = np.r_[tail_density, tail_density[-1]] * height_scale
                    ax.fill_between(edges, y, y + tail_heights,
                                    step='post', color=tail_color, alpha=1., linewidth=0, zorder=4)
                    # Keep both tail boundaries visible when one study overlays the other.
                    tail_outline = np.where(np.r_[tail_counts, tail_counts[-1]] > 0,
                                            y + tail_heights, np.nan)
                    ax.step(edges, tail_outline, where='post', color=tail_color,
                            linestyle='-', linewidth=1.6, zorder=7)
                if result.inference_status == 'ready':
                    ax.plot([result.ci_low, result.ci_high], [y - .09, y - .09],
                            color='#343434', linewidth=1.6, solid_capstyle='butt', zorder=5)
                    ax.vlines([result.ci_low, result.ci_high], y - .14, y - .04,
                              color='#343434', linewidth=1.3, zorder=5)
                if np.isfinite(result.estimate):
                    ax.scatter(result.estimate, y - .09, s=52,
                               facecolor='black' if is_discovery else 'white',
                               edgecolor='black', linewidth=1., zorder=6)
                side = '≤0' if result.smaller_tail == 'le_zero' else '≥0'
                tail_n = min(result.n_le_zero, result.n_ge_zero)
                if np.isfinite(result.p_bootstrap_approx):
                    p_text = 'p < .001' if result.p_bootstrap_approx < .001 else f'p = {result.p_bootstrap_approx:.3f}'
                    annotation = f'{p_text}   |   {side}: {tail_n:,}/{result.n_valid:,}'
                else:
                    annotation = f'Inference unavailable   |   {side}: {tail_n:,}/{result.n_valid:,}'
                # Annotations sit above each ridge, on the spacious side of zero.
                ax.text(annotation_x, row_center + .50, annotation, transform=ax.get_yaxis_transform(),
                        fontsize=12, fontweight='bold', color='#343434', va='center', ha=annotation_alignment,
                        bbox=dict(facecolor='white', edgecolor='none', alpha=.9, pad=1.5), zorder=8)
            ax.axvline(0, color='#444444', linestyle='--', linewidth=1.2, zorder=1)
            edge_span = transformed_edges[-1] - transformed_edges[0]
            ax.set_xlim(coordinate_transform.inverted().transform(
                [transformed_edges[0] - .035 * edge_span, transformed_edges[-1] + .035 * edge_span]))
            ax.set_ylim(-distribution_row_step / 2,
                        distribution_row_step * (len(distribution_order) - .5))
            # One centered, three-line comparison label per two-study group.
            comparison_centers = [distribution_row_step * (
                len(distribution_order) - 1 - pair_index * rows_per_pair - (rows_per_pair - 1) / 2)
                for pair_index in range(len(distribution_contrasts))]
            ax.set_yticks(comparison_centers,
                [f'{distribution_labels[a]}\nminus\n{distribution_labels[b]}'
                 for a, b in distribution_contrasts])
            for comparison_label in ax.get_yticklabels():
                comparison_label.set_multialignment('center')
            if metric == 'tau':
                tick_candidates = np.array([-100, -10, -1, 0, 1, 10, 100], dtype=float)
                low, high = ax.get_xlim()
                ax.set_xticks(tick_candidates[(tick_candidates >= low) & (tick_candidates <= high)])
                ax.xaxis.set_major_formatter(ScalarFormatter())
            else:
                ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
            ax.tick_params(axis='x', labelsize=18)
            ax.tick_params(axis='y', labelsize=22)
            ax.grid(axis='x', color='#cccccc', alpha=.5, linewidth=.8)
            ax.grid(axis='y', visible=False)
            ax.set_title(metric_titles[metric], fontsize=25, pad=20)
            ax.set_xlabel(metric_axis_labels[metric], fontsize=22, labelpad=14)
        distribution_ci_key = ax.errorbar(
            [np.nan], [np.nan], xerr=[1.], fmt='o', color='#343434',
            markersize=8, capsize=6, elinewidth=2, capthick=1.8,
            label='Estimate and 95% bootstrap CI')
        fig_s3.legend(handles=[
            Patch(facecolor=to_rgba(distribution_study_colors[1], .30),
                  edgecolor=distribution_study_colors[1], label='Discovery study'),
            Patch(facecolor=to_rgba(distribution_study_colors[2], .30),
                  edgecolor=distribution_study_colors[2], label='Replication study'),
            distribution_ci_key],
            loc='lower center', bbox_to_anchor=(.56, .025), ncol=3,
            columnspacing=1.5, handletextpad=.7, handlelength=2.4, handleheight=1.2,
            frameon=False, fontsize=19)
        fig_s3.subplots_adjust(
            left=.13, right=.985, top=.93, bottom=.16, wspace=.065)
        plt.show()


# %% Alternative recovery curves and omitted-lag checks
# Fit all five families by equal-weight least squares on lags 1–15.
# Compare fit and prediction errors for omitted lags and three-lag blocks.

CURVE_FAMILIES = ('Stretched exponential', 'Ordinary exponential',
                  'Two-exponential mixture', 'Shifted power law',
                  'Cubic spline')


def fit_decay_family(family, x, y, predict_at):
    """Fit on supplied training lags only; return predictions and audit details."""
    x, y, grid = np.asarray(x, float), np.asarray(y, float), np.asarray(predict_at, float)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError('Nonfinite normalized profile')
    if family == 'Cubic spline':
        # Clamped cubic B-spline: at j=0 the first basis is 1 and all others 0.
        # Fix its coefficient to 1; estimate the remaining five by linear LS.
        knots = np.r_[np.zeros(4), 5., 10., np.full(4, K)]
        basis = BSpline(knots, np.eye(6), 3)
        train = basis(x)
        design, target = train[:, 1:], y - train[:, 0]
        free, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
        if rank != 5:
            raise ValueError('Spline design is rank deficient')
        params = np.r_[1., free]
        return basis(grid) @ params, {'n_parameters': 5,
                'parameters': json.dumps({'basis_coefficients': params.tolist(), 'knots': [5, 10]}),
                'bound_hit': False, 'optimizer_warning': ''}
    # Fit positive scales on their log scale, avoiding disparate parameter sizes.
    log_limits = tuple(np.log(ALTERNATIVE_SCALE_BOUNDS))
    if family == 'Stretched exponential':
        log_limits = (np.log(CURVE_BOUNDS[0][0]), np.log(CURVE_BOUNDS[1][0]))
        function = lambda j, log_tau, a: stretched(j, np.exp(log_tau), a)
        starts = [(np.log(t), a) for t, a in ((.3, .2), (5., 1.), (30., 2.))]
        bounds = ([log_limits[0], CURVE_BOUNDS[0][1]], [log_limits[1], CURVE_BOUNDS[1][1]])
        names = ('tau', 'A')
    elif family == 'Ordinary exponential':
        function = lambda j, log_tau: np.exp(-j / np.exp(log_tau))
        starts, bounds, names = [(np.log(5.),)], ([log_limits[0]], [log_limits[1]]), ('tau',)
    elif family == 'Two-exponential mixture':
        function = lambda j, log_t1, log_t2, w: w * np.exp(-j / np.exp(log_t1)) + (1-w) * np.exp(-j / np.exp(log_t2))
        starts = [(np.log(a), np.log(b), w) for a, b, w in ((.3, 10., .5), (2., 40., .7), (.1, 100., .3))]
        bounds, names = ([log_limits[0], log_limits[0], 0.], [log_limits[1], log_limits[1], 1.]), ('tau_fast', 'tau_slow', 'weight_fast')
    elif family == 'Shifted power law':
        function = lambda j, log_s, alpha: np.exp(-alpha * np.log1p(j / np.exp(log_s)))
        starts = [(np.log(s), a) for s, a in ((.1, .2), (5., 1.), (100., 10.))]
        bounds, names = ([log_limits[0], .001], [log_limits[1], 100.]), ('shift', 'alpha')
    else:
        raise ValueError(f'Unknown curve family: {family}')
    candidates, failures = [], []
    for start in starts:
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always', OptimizeWarning)
                params, _ = curve_fit(function, x, y, p0=start, bounds=bounds,
                                      x_scale='jac', maxfev=20000, absolute_sigma=True)
            residual = function(x, *params) - y
            sse = float(np.sum(residual**2))
            candidates.append((sse, params, '; '.join(str(w.message) for w in caught)))
        except (ValueError, RuntimeError, FloatingPointError) as error:
            failures.append(str(error))
    if not candidates:
        raise RuntimeError('; '.join(failures))
    _, params, warning = min(candidates, key=lambda item: item[0])
    hit = bool(np.isclose(params, bounds[0], rtol=1e-4, atol=1e-7).any() or
               np.isclose(params, bounds[1], rtol=1e-4, atol=1e-7).any())
    physical = params.copy()
    physical[0] = np.exp(params[0])
    if family == 'Two-exponential mixture':
        physical[1] = np.exp(params[1])
        if physical[0] > physical[1]:
            physical = np.array([physical[1], physical[0], 1-physical[2]])
    return function(grid, *params), {'n_parameters': len(params),
            'parameters': json.dumps(dict(zip(names, map(float, physical)))),
            'bound_hit': hit, 'optimizer_warning': warning}


curve_lags = np.arange(1., K + 1)
curve_comparison_rows, curve_bound_rows = [], []
for job in primary_jobs:
    sample = job["sample"]
    for event in EVENTS:
        profile = job["profiles"].loc[job["profiles"].event_type.eq(event)].sort_values("lag")
        ratio = profile["ratio"].to_numpy(dtype=float)
        if not np.isfinite(ratio).all():
            continue

        for label, bounds in (("current", CURVE_BOUNDS), ("expanded_sensitivity", EXPANDED_CURVE_BOUNDS)):
            params, _ = curve_fit(stretched, curve_lags, ratio[1:], p0=CURVE_START,
                                  bounds=bounds, x_scale="jac", maxfev=10000)
            curve_bound_rows.append(dict(study=sample, event_type=event, bounds=label,
                                         tau=params[0], shape_A=params[1]))

        total_ss = np.sum((ratio[1:] - ratio[1:].mean()) ** 2)
        for family in CURVE_FAMILIES:
            row = dict(study=sample, event_type=event, family=family, error="")
            try:
                fitted, details = fit_decay_family(family, curve_lags, ratio[1:], curve_lags)
                residual = fitted - ratio[1:]
                row.update(details, rmse=float(np.sqrt(np.mean(residual**2))),
                           r2=float(1 - np.sum(residual**2)/total_ss) if total_ss > 0 else np.nan)
                for score, blocks in (
                    ("lolo_rmse", np.array_split(np.arange(K), K)),
                    ("block3_rmse", np.array_split(np.arange(K), 5)),
                ):
                    residuals = []
                    for held in blocks:
                        keep = ~np.isin(np.arange(K), held)
                        prediction, _ = fit_decay_family(
                            family, curve_lags[keep], ratio[1:][keep], curve_lags[held]
                        )
                        residuals.extend(prediction - ratio[1:][held])
                    row[score] = float(np.sqrt(np.mean(np.square(residuals))))
            except (RuntimeError, ValueError, FloatingPointError) as error:
                row["error"] = str(error)
            curve_comparison_rows.append(row)

curve_comparisons = pd.DataFrame(curve_comparison_rows)
if len(curve_comparisons):
    curve_bound_sensitivity = pd.DataFrame(curve_bound_rows)
    fit_metrics = ["r2", "rmse", "lolo_rmse", "block3_rmse"]
    print("\nFull-profile fit and omitted-lag prediction")
    print(curve_comparisons[["study", "event_type", "family", *fit_metrics, "error"]].to_string(index=False))
    print("\nMean fit and prediction scores across event types")
    print(curve_comparisons.groupby(["study", "family"])[fit_metrics].mean().to_string())
    print("\nExpanded point-fit bounds")
    print(curve_bound_sensitivity.to_string(index=False))


# %% [markdown]
# The two cross-validation scripts in mood_recovery_helpers/ print the remaining
# prediction scores for Table S5.

# %% Recovery timescales without upper bounds
# Refit the amount-model profiles with positive lower bounds for tau and A.

def stretched_log_parameters(j, log_tau, log_shape, jacobian=False):
    """Stable stretched exponential and Jacobian in log(tau),log(A)."""
    j = np.asarray(j, float)
    positive = j > 0
    with np.errstate(over='ignore',under='ignore',invalid='ignore'):
        shape = np.exp(np.clip(log_shape,-745.,709.))
        q = shape*(np.log(j[positive])-log_tau)
        z = np.exp(np.clip(q,-745.,709.))
        remaining = np.exp(-z)
        values = np.ones_like(j)
        values[positive] = remaining
        if not jacobian:
            return values
        # For q>40 both the curve and its floating-point derivatives are zero.
        active = np.isfinite(q) & (q <= 40.) & (q >= -745.)
        derivatives = np.zeros((len(q),2))
        derivatives[active,0] = np.exp(np.clip(log_shape+q[active]-z[active],-745.,709.))
        derivatives[active,1] = -q[active]*np.exp(q[active]-z[active])
        jac = np.zeros((len(j),2))
        jac[positive] = derivatives
        return jac


def fit_uncapped_stretched(ratio, start_tau, start_shape):
    """Sensitivity: tau,A >= 0.00001 and neither has an upper bound."""
    observed = np.asarray(ratio,float)[1:]
    x = np.arange(1.,K+1)
    lower = np.log(SENSITIVITY_LOWER_BOUNDS)
    result = {'tau':np.nan,'shape_A':np.nan,'log_tau':np.nan,'log_shape_A':np.nan,
              'rmse':np.nan,'jacobian_condition':np.nan,'optimizer_success':False,
              'weak_identification':False,'tau_underflow':False,'tau_overflow':False,
              'tau_lower_hit':False,'A_lower_hit':False,'error':''}
    if not np.isfinite(observed).all():
        result['error'] = 'Nonfinite normalized profile'
        return result
    starts = [np.log(CURVE_START)]
    if np.isfinite([start_tau,start_shape]).all() and start_tau>0 and start_shape>0:
        starts.insert(0,np.maximum(np.log([start_tau,start_shape]),lower))
    candidates = []
    for start in starts:
        try:
            fit = least_squares(lambda p:stretched_log_parameters(x,*p)-observed,start,
                jac=lambda p:stretched_log_parameters(x,*p,jacobian=True),
                bounds=(lower,np.full(2,np.inf)),method='trf',x_scale='jac',
                ftol=1e-10,xtol=1e-10,gtol=1e-10,max_nfev=2000)
            if fit.success:
                candidates.append(fit)
        except (RuntimeError,ValueError,FloatingPointError) as error:
            result['error'] = str(error)
    if not candidates:
        result['error'] = result['error'] or 'No optimizer start converged'
        return result
    fit = min(candidates,key=lambda item:item.cost)
    with np.errstate(over='ignore',under='ignore'):
        tau,shape = np.exp(fit.x)
    condition = float(np.linalg.cond(fit.jac))
    result.update(tau=float(tau),shape_A=float(shape),log_tau=float(fit.x[0]),
        log_shape_A=float(fit.x[1]),rmse=float(np.sqrt(2*fit.cost/K)),
        jacobian_condition=condition,optimizer_success=True,
        weak_identification=bool(not np.isfinite(condition) or condition>1e8),
        tau_overflow=bool(np.isposinf(tau)),
        tau_lower_hit=bool(np.isclose(tau,SENSITIVITY_LOWER_BOUNDS[0],rtol=1e-4)),
        A_lower_hit=bool(np.isclose(shape,SENSITIVITY_LOWER_BOUNDS[1],rtol=1e-4)),error='')
    return result


if primary_jobs:
    unbounded_summary_rows, unbounded_contrast_rows = [], []
    for job in primary_jobs:
        unbounded_fit_rows = []
        for fit_kind, fits, measures in (('point',job['point_fits'],job['point']),
                                          ('bootstrap',job['boot_fits'],job['boot'])):
            if not len(fits):
                continue
            prior = measures.set_index(['replicate','event_type'])
            eligible = bool_column(fits.ok) & bool_column(fits.converged)
            for event in EVENTS:
                betas = fits[job['by_type'][event]].to_numpy(dtype=float)
                for i, replicate in enumerate(fits.replicate.to_numpy(dtype=int)):
                    previous = prior.loc[(replicate,event)]
                    valid = bool(eligible.iloc[i]) and np.isfinite(betas[i]).all() and betas[i,0] != 0
                    ratios = betas[i]/betas[i,0] if valid else np.full(K+1,np.nan)
                    result = fit_uncapped_stretched(ratios, previous.tau, previous.shape_A)
                    unbounded_fit_rows.append({'study':job['sample'],'model':'amount','fit_kind':fit_kind,
                        'replicate':replicate,'event_type':event, **result})
        fitted_table = pd.DataFrame(unbounded_fit_rows)
        point_free = fitted_table.loc[fitted_table.fit_kind.eq('point')].set_index('event_type')
        boot_free = fitted_table.loc[fitted_table.fit_kind.eq('bootstrap')]
        attempted = len(job['boot_fits'])
        for event in EVENTS:
            b = boot_free.loc[boot_free.event_type.eq(event)]
            for parameter in ('tau','shape_A'):
                old = job['summaries'].loc[job['summaries'].event_type.eq(event) &
                                            job['summaries'].metric.eq(parameter)].iloc[0]
                observed = point_free.loc[event,parameter]
                vals = b[parameter].to_numpy(dtype=float)
                n, low, high, status = interval(vals, attempted)
                if not np.isfinite(observed) or np.isinf(vals).any():
                    low, high, status = np.nan,np.nan,'nonfinite_parameter_no_summary'
                finite = vals[np.isfinite(vals)]
                # Scale before taking SD to avoid squaring huge finite taus.
                scale = float(np.max(np.abs(finite))) if n else 0.
                se = (float(scale*np.std(finite/scale,ddof=1)) if scale else 0.) if status == 'ready' else np.nan
                unbounded_summary_rows.append({'study':job['sample'],'model':'amount','event_type':event,
                    'parameter':parameter, 'estimate_current':old.estimate, 'estimate_unbounded':observed,
                    'bootstrap_se_current':old.bootstrap_se, 'bootstrap_se_unbounded':se,
                    'ci_low_current':old.ci_low, 'ci_high_current':old.ci_high,
                    'ci_low_unbounded':low, 'ci_high_unbounded':high,
                    'n_valid':n,'n_attempted':attempted,'inference_status':status,
                    'n_optimizer_failures':int((~b.optimizer_success).sum()),
                    'n_weak_identification':int(b.weak_identification.sum()),
                    'n_tau_underflow':int(b.tau_underflow.sum()),'n_tau_overflow':int(b.tau_overflow.sum()),
                    'n_tau_at_sensitivity_lower':int(b.tau_lower_hit.sum()),
                    'n_A_at_sensitivity_lower':int(b.A_lower_hit.sum()),
                    'n_A_above_current_upper':int(b.shape_A.gt(CURVE_BOUNDS[1][1]).sum()),
                    'n_A_below_current_lower':int(b.shape_A.lt(CURVE_BOUNDS[0][1]).sum()),
                    'interpretation':'Weakly identified draws retained; parameter moments may be unstable'
                                     if b.weak_identification.any() else 'Inspect full profile and diagnostics'})
        wide = boot_free.pivot(index='replicate',columns='event_type',values='tau')
        for a,b in CONTRASTS:
            difference = (wide[a]-wide[b]).to_numpy(dtype=float) if len(wide) else np.array([])
            n,low,high,status = interval(difference,attempted)
            observed = point_free.loc[a,'tau']-point_free.loc[b,'tau']
            overflow = bool(len(wide) and np.isinf(wide[[a,b]].to_numpy()).any())
            if overflow or not np.isfinite(observed):
                low,high,status = np.nan,np.nan,'nonfinite_parameter_no_summary'
            finite = difference[np.isfinite(difference)]
            scale = float(np.max(np.abs(finite))) if n else 0.
            se = (float(scale*np.std(finite/scale,ddof=1)) if scale else 0.) if status == 'ready' else np.nan
            le,ge = int(np.sum(finite<=0)),int(np.sum(finite>=0))
            probability = min(1.,2*min(le,ge)/n) if status == 'ready' else np.nan
            old = job['contrasts'].loc[job['contrasts'].metric.eq('tau') &
                      job['contrasts'].type_a.eq(a) & job['contrasts'].type_b.eq(b)].iloc[0]
            unbounded_contrast_rows.append({'study':job['sample'],'model':'amount','metric':'tau',
                'type_a':a,'type_b':b,'estimate_current':old.estimate_a_minus_b,'estimate_unbounded':observed,
                'bootstrap_se_current':old.bootstrap_se,'bootstrap_se_unbounded':se,
                'ci_low_current':old.ci_low,'ci_high_current':old.ci_high,
                'ci_low_unbounded':low,'ci_high_unbounded':high,
                'p_current':old.p_bootstrap_approx,'p_unbounded':probability,
                'n_diff_le_zero':le,'n_diff_ge_zero':ge,'n_valid':n,'n_attempted':attempted,
                'inference_status':status})

    unbounded_curve_summaries = pd.DataFrame(unbounded_summary_rows)
    unbounded_curve_contrasts = pd.DataFrame(unbounded_contrast_rows)

    print("\nRecovery timescales without upper bounds")
    print(unbounded_curve_summaries.to_string(index=False))
    print(unbounded_curve_contrasts.to_string(index=False))


# %% Positive-only lingering AUC
# Integrate positive portions of the signed profiles, interpolating zero crossings.

positive_auc_comparison_tables = []
for job in primary_jobs + binary_jobs:
    positive_auc_values = {}
    for source, profiles in [('point', job['profiles']), ('bootstrap', job['boot_profiles'])]:
        # Rows retain replicate IDs so differences pair the same resample.
        if profiles.empty:
            positive_auc_values[source] = pd.DataFrame(columns=EVENTS, dtype=float)
            continue
        wide = profiles.pivot(index=['replicate', 'event_type'], columns='lag', values='ratio')
        values = wide.reindex(columns=range(1, K + 1)).to_numpy(dtype=float)
        left, right = values[:, :-1], values[:, 1:]
        positive_segments = (np.maximum(left, 0) + np.maximum(right, 0)) / 2
        crosses_zero = ((left < 0) & (right > 0)) | ((left > 0) & (right < 0))
        # The above-zero part of a crossing segment is a triangle with a
        # proportionally shortened base; each full segment has width one.
        denominator = np.abs(left) + np.abs(right)
        triangle_area = np.divide(
            np.maximum(left, right)**2, 2 * denominator,
            out=np.zeros_like(left), where=denominator > 0)
        positive_segments = np.where(crosses_zero, triangle_area, positive_segments)
        areas = positive_segments.sum(axis=1)  # NaNs remain unavailable; never drop individual lags.
        positive_auc_values[source] = pd.Series(areas, index=wide.index).unstack('event_type')
    point_auc = positive_auc_values['point'].iloc[0]
    boot_auc = positive_auc_values['bootstrap']
    attempted = len(job['boot_fits'])
    comparison_rows = []
    for a, b in CONTRASTS:
        diff = (boot_auc[a] - boot_auc[b]).to_numpy() if len(boot_auc) else np.array([])
        diff = diff[np.isfinite(diff)]
        n, low, high, status = interval(diff, attempted)
        point_diff = point_auc[a] - point_auc[b]
        if not np.isfinite(point_diff):
            low, high, status = np.nan, np.nan, 'point_estimate_unavailable'
        n_le, n_ge = int(np.sum(diff <= 0)), int(np.sum(diff >= 0))
        p = min(1., 2 * min(n_le, n_ge) / n) if status == 'ready' else np.nan
        old = job['contrasts'].loc[(job['contrasts'].metric == 'auc_lingering') &
                                   (job['contrasts'].type_a == a) & (job['contrasts'].type_b == b)].iloc[0]
        comparable = status == 'ready' and old.inference_status == 'ready'
        comparison_rows.append(dict(study=job['sample'], model=job['model'], type_a=a, type_b=b,
            signed_difference=old.estimate_a_minus_b, positive_difference=point_diff,
            signed_p=old.p_bootstrap_approx, positive_p=p,
            signed_se=old.bootstrap_se, positive_se=float(np.std(diff, ddof=1)) if status == 'ready' else np.nan,
            signed_ci_low=old.ci_low, signed_ci_high=old.ci_high,
            positive_ci_low=low, positive_ci_high=high,
            same_significance_decision=bool((old.p_bootstrap_approx < .05) == (p < .05)) if comparable else pd.NA,
            same_direction=bool(np.sign(old.estimate_a_minus_b) == np.sign(point_diff))
                if np.isfinite(old.estimate_a_minus_b) and np.isfinite(point_diff) else pd.NA,
            n_diff_le_zero=n_le, n_diff_ge_zero=n_ge, n_valid=n, n_attempted=attempted,
            inference_status=status))
    positive_auc_comparison_tables.append(pd.DataFrame(comparison_rows))


positive_auc_comparisons = pd.concat(positive_auc_comparison_tables, ignore_index=True)
print("\nPositive-only versus signed lingering AUC")
print(positive_auc_comparisons.to_string(index=False))


print(f"Bootstrap cache: {args.output}" if args.bootstrap else "Completed H3 point estimates", flush=True)
