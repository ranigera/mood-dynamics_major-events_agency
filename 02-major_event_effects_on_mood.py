# %% [markdown]
# # Major-event effects on subsequent mood dynamics
# Figs. 2–3, Tables S1–S2, and Supplement robustness checks.

# %% Imports and settings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pingouin as pg
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch
from pymer4.bridge import R2pandas
from pymer4.models import Lmer
from rpy2 import robjects
from scipy import stats

from load_and_preprocess.major_event_data import load_major_event_data, trial_interval_variants

ROOT = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DATA_DIR = ROOT / "parsed_data"
STUDIES = {1: "Discovery study", 2: "Replication study"}
CONTEXTS = ["before_wheel", "win", "loss"]
MODEL_LEVELS = ["loss", "before_wheel", "win"]
CONTEXT_KEYS = ["sub", "phase", "wheel_type"]
OUTCOMES = {
    "Coupling": "pearson_z",
    "Sensitivity": "slope",
    "Inertia": "mood_inertia",
    "Volatility": "mood_volatility",
}
LMER_CONTROL = "optimizer='bobyqa', optCtrl=list(maxfun=2e5)"
sns.set_style("whitegrid")
sns.set_context("notebook", font_scale=1.2)

# %% [markdown]
# ## Load task data and apply exclusions
# Primary coupling and sensitivity include the 11 trial-free intervals at zero
# earnings. The final section repeats these analyses after excluding them.
# Inertia and volatility use adjacent ordinary mood ratings.

# %%
reports_by_study, intervals_by_study, pairs_by_study = load_major_event_data(
    DATA_DIR, CONTEXTS, CONTEXT_KEYS
)

# %% Figure 2 — Mood and accumulated money across the task
_task_palette = {'loss': '#1f77b4', 'win': '#ff7f0e'}
_outcome_labels = {'win': 'Major gain first', 'loss': 'Major loss first'}
fig2, axes = plt.subplots(
    2, 2, figsize=(14.4, 9), sharex=True, sharey="row",
    gridspec_kw={"hspace": 0.04, "wspace": 0.03},
)
for column, (study, sample_label) in enumerate(STUDIES.items()):
    _task_mood = reports_by_study[study]
    # Mood reports run from 0 to 110, with post-wheel ratings at 37 and 74.
    _report_ranges = _task_mood.groupby('sub')['mood_report_number'].agg(['min', 'max', 'count'])
    if not ((_report_ranges['min'] == 0) & (_report_ranges['max'] == 110)
            & (_report_ranges['count'] == 111)).all():
        raise ValueError(f'{sample_label}: unexpected mood-report numbering.')
    _wheel_report_numbers = sorted(
        _task_mood.loc[_task_mood['mood_type'] == 'post_wheel', 'mood_report_number'].unique())
    if _wheel_report_numbers != [37, 74]:
        raise ValueError(f'{sample_label}: unexpected post-wheel report positions.')
    EVENT_MARKERS = [
        (report_number - 0.5, label, side)
        for report_number, label, side in zip(
            _wheel_report_numbers, ['1st WoF', '2nd WoF'], ['left', 'right'])
    ]

    ax_mood, ax_gold = axes[:, column]
    sns.lineplot(data=_task_mood, x='mood_report_number', y='mood_rating', hue='first_wheel_type',
                 errorbar='se', marker='o', linewidth=2.5, palette=_task_palette,
                 legend=False, ax=ax_mood)
    sns.lineplot(data=_task_mood, x='mood_report_number', y='current_gold', hue='first_wheel_type',
                 errorbar='se', marker='o', linewidth=2.5, palette=_task_palette,
                 legend=(column == 0), ax=ax_gold)
    ax_mood.set_title(sample_label, fontsize=28, pad=12)
    ax_mood.set_xlabel('')
    ax_mood.set_ylabel('Mood Rating' if column == 0 else '', fontsize=22)
    ax_mood.set_ylim(bottom=0)
    ax_gold.set_xlabel('Mood Report #', fontsize=22)
    ax_gold.set_ylabel('Money Accumulated' if column == 0 else '', fontsize=22)
    for ax in (ax_mood, ax_gold):
        ax.tick_params(axis='both', labelsize=18)
        ax.grid(True, alpha=0.3)

    if column == 0:
        _legend_handles, _legend_labels = ax_gold.get_legend_handles_labels()
        _legend_order = sorted(
            range(len(_legend_labels)),
            key=lambda index: {'win': 0, 'loss': 1}.get(_legend_labels[index], 2))
        ax_gold.legend(
            [_legend_handles[index] for index in _legend_order],
            [_outcome_labels.get(_legend_labels[index], _legend_labels[index])
             for index in _legend_order],
            loc='upper left', bbox_to_anchor=(-0.015, 1),
            fontsize=15, title_fontsize=16.5)

    # Mark each wheel event across both panels.
    for event_report, event_label, label_side in EVENT_MARKERS:
        fig2.add_artist(ConnectionPatch(
            xyA=(event_report, 1), coordsA=ax_mood.get_xaxis_transform(),
            xyB=(event_report, 0), coordsB=ax_gold.get_xaxis_transform(),
            color='gray', linewidth=1.2, linestyle='--', alpha=0.8,
            clip_on=False, zorder=5))
        label_on_left = label_side == 'left'
        ax_gold.annotate(
            event_label, xy=(event_report, 0), xycoords=ax_gold.get_xaxis_transform(),
            xytext=(-18 if label_on_left else 18, 14), textcoords='offset points',
            ha='right' if label_on_left else 'left', va='bottom', color='dimgray', fontsize=18,
            bbox={'boxstyle': 'round,pad=0.3', 'facecolor': 'white', 'edgecolor': 'gray'},
            arrowprops={'arrowstyle': '-', 'color': 'gray', 'linewidth': 1.2,
                        'shrinkA': 0, 'shrinkB': 0},
            annotation_clip=False, zorder=6)

fig2.subplots_adjust(left=0.085, right=0.98, bottom=0.09, top=0.94)
plt.show()

# %% [markdown]
# ## Primary estimates and tests
# Estimate each measure per participant and context. Fit mixed models with
# participant random intercepts and use Fisher z for coupling.

# %%
def fisher_z(correlation):
    return np.arctanh(np.clip(correlation, -0.999999, 0.999999))


def summarize_outcome_responses(intervals, include_ranks=False):
    """Compute Pearson coupling, optional Spearman coupling, and the OLS sensitivity slope."""
    rows = []
    for (sub, phase, context), group in intervals.groupby(
        CONTEXT_KEYS, observed=True, sort=False
    ):
        if len(group) < 3:
            continue
        money = group["money_change"]
        mood = group["mood_change"]
        variable_money = money.nunique() > 1
        variable_mood = mood.nunique() > 1
        correlation = (
            stats.pearsonr(money, mood).statistic if variable_money and variable_mood else np.nan
        )
        slope = stats.linregress(money, mood).slope if variable_money else np.nan
        row = dict(sub=sub, phase=phase, wheel_type=context, pearson_r=correlation, slope=slope)
        if include_ranks:
            row["spearman_r"] = (
                stats.spearmanr(money, mood).statistic
                if variable_money and variable_mood else np.nan
            )
        rows.append(row)
    summaries = pd.DataFrame(rows)
    summaries["pearson_z"] = fisher_z(summaries["pearson_r"])
    if include_ranks:
        summaries["spearman_z"] = fisher_z(summaries["spearman_r"])
    return summaries


def summarize_rating_pairs(pairs, min_volatility_pairs=1, include_ranks=False):
    """Compute lag-1 inertia and mean absolute mood change."""
    rows = []
    for (sub, phase, context), group in pairs.groupby(CONTEXT_KEYS, observed=True, sort=False):
        previous = group["previous_mood"].to_numpy(dtype=float)
        current = group["mood_rating"].to_numpy(dtype=float)
        variable_ratings = np.unique(previous).size > 1 and np.unique(current).size > 1
        inertia = np.corrcoef(previous, current)[0, 1] if variable_ratings else np.nan
        volatility = (
            group["abs_mood_change"].mean() if len(group) >= min_volatility_pairs else np.nan
        )
        row = dict(
            sub=sub, phase=phase, wheel_type=context,
            mood_inertia=inertia, mood_volatility=volatility,
        )
        if include_ranks:
            row["mood_inertia_spearman"] = (
                stats.spearmanr(previous, current).statistic if variable_ratings else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_measures(intervals, pairs=None, include_ranks=False, min_volatility_pairs=1):
    """Omit rating-only measures when repeating the outcome-interval analyses."""
    responses = summarize_outcome_responses(intervals, include_ranks=include_ranks)
    summaries = {"Coupling": responses, "Sensitivity": responses}
    if pairs is not None:
        ratings = summarize_rating_pairs(pairs, min_volatility_pairs, include_ranks)
        summaries.update(Inertia=ratings, Volatility=ratings)
    return summaries


def fit_context_model(summaries, outcome, complete_contexts=False):
    """Fit the participant-intercept model to the eligible context estimates."""
    data = summaries.dropna(subset=[outcome]).copy()
    if complete_contexts:
        n_contexts = data.groupby("sub")["wheel_type"].transform("nunique")
        data = data.loc[n_contexts.eq(len(CONTEXTS))].copy()
    data["wheel_type"] = pd.Categorical(data["wheel_type"], categories=MODEL_LEVELS)
    model = Lmer(f"{outcome} ~ wheel_type + (1 | sub)", data=data)
    model.fit(control=LMER_CONTROL, summarize=False)
    return model, data


# %% Table S1 — All three context contrasts
pairwise_contexts = robjects.r("""
    function(model) {
        means <- emmeans::emmeans(model, specs = ~wheel_type, lmer.df = "satterthwaite")
        as.data.frame(summary(emmeans::contrast(means, method = "pairwise", adjust = "none"),
                              infer = c(TRUE, TRUE)))
    }
""")
s1_contrasts = [
    ("Loss minus pre-event", "loss - before_wheel", 1),
    ("Gain minus pre-event", "before_wheel - win", -1),
    ("Loss minus gain", "loss - win", 1),
]


def primary_models(study_intervals, study_pairs=None):
    """Run the same three contrasts for the primary and trial-restricted analyses."""
    summaries, model_data, pairwise = {}, {}, {}
    rows = []
    for study, intervals in study_intervals.items():
        pairs = study_pairs[study] if study_pairs is not None else None
        summaries[study] = summarize_measures(intervals, pairs, include_ranks=True)
        for measure, estimates in summaries[study].items():
            model, data = fit_context_model(
                estimates, OUTCOMES[measure], complete_contexts=measure in ("Coupling", "Sensitivity")
            )
            comparisons = R2pandas(pairwise_contexts(model.model_obj))
            model_data[study, measure] = data
            pairwise[study, measure] = comparisons
            by_contrast = comparisons.set_index("contrast")
            for contrast, term, sign in s1_contrasts:
                row = by_contrast.loc[term]
                interval = sign * row[["lower.CL", "upper.CL"]].to_numpy(dtype=float)
                rows.append(dict(
                    study=STUDIES[study], measure=measure, contrast=contrast,
                    participants=data["sub"].nunique(),
                    estimate=sign * row["estimate"], ci_low=min(interval), ci_high=max(interval),
                    df=row["df"], t=sign * row["t.ratio"], p=row["p.value"],
                ))
    return pd.DataFrame(rows), summaries, model_data, pairwise


table_s1, primary_summaries, primary_data, primary_pairwise = primary_models(
    intervals_by_study, pairs_by_study
)
print("\nTable S1. Major-event effects on subsequent mood dynamics")
print(table_s1.to_string(index=False, float_format=lambda value: f"{value:.8g}"))


# %% Figure 3 — Mood dynamics following major events
# Upper panels show full-context estimates and tests from Table S1. Lower panels
# show means ±1 SEM across participants using 10 outcome intervals for coupling
# and sensitivity or 10 adjacent rating pairs for inertia and volatility.
rolling_window_size = 10
rolling_summaries = {}
for study in STUDIES:
    for measure in OUTCOMES:
        rolling_rows = []
        outcome_based = measure in ("Coupling", "Sensitivity")
        source = intervals_by_study[study] if outcome_based else pairs_by_study[study]
        for (sub, phase, context), group in source.loc[
                source['wheel_type'].isin(['win', 'loss'])].groupby(
                ['sub', 'phase', 'wheel_type'], observed=True, sort=False):
            if measure in ["Coupling", "Sensitivity"]:
                group = group.sort_values('trial', kind='stable').reset_index(drop=True)
                money_window = group['money_change'].rolling(rolling_window_size, min_periods=rolling_window_size)
                variable_money = money_window.max().gt(money_window.min())
                if measure == "Coupling":
                    mood_window = group['mood_change'].rolling(rolling_window_size, min_periods=rolling_window_size)
                    variable_mood = mood_window.max().gt(mood_window.min())
                    estimate = money_window.corr(group['mood_change'])
                    estimate = estimate.where(variable_money & variable_mood & np.isfinite(estimate)).clip(-1, 1)
                else:
                    estimate = money_window.cov(group['mood_change']) / money_window.var()
                    estimate = estimate.where(variable_money & np.isfinite(estimate))
                interval_index = np.arange(1, len(group) + 1)
            else:
                group = group.sort_values('report_index', kind='stable').reset_index(drop=True)
                original_window = group['originally_adjacent'].rolling(rolling_window_size, min_periods=rolling_window_size).sum().eq(rolling_window_size)
                consecutive_window = group['report_index'].sub(group['report_index'].shift(rolling_window_size - 1)).eq(rolling_window_size - 1)
                if measure == "Volatility":
                    estimate = group['abs_mood_change'].rolling(rolling_window_size, min_periods=rolling_window_size).mean()
                    estimate = estimate.where(original_window & consecutive_window)
                else:
                    previous_window = group['previous_mood'].rolling(rolling_window_size, min_periods=rolling_window_size)
                    current_window = group['mood_rating'].rolling(rolling_window_size, min_periods=rolling_window_size)
                    variable_ratings = previous_window.max().gt(previous_window.min()) & current_window.max().gt(current_window.min())
                    estimate = previous_window.corr(group['mood_rating'])
                    estimate = estimate.where(original_window & consecutive_window & variable_ratings & np.isfinite(estimate)).clip(-1, 1)
                interval_index = group['report_index'] - group['previous_report_index'].iloc[0] + 1
            rolling_rows.append(pd.DataFrame({
                'sub': sub, 'phase': phase, 'wheel_type': context,
                'interval_index': interval_index, 'value': estimate}))
        rolling_data = pd.concat(rolling_rows, ignore_index=True)
        assert not rolling_data.duplicated(['sub', 'wheel_type', 'interval_index']).any()
        summary = rolling_data.dropna(subset=['value']).groupby(
            ['wheel_type', 'interval_index'], observed=True, as_index=False
        ).agg(mean_value=('value', 'mean'), sem_value=('value', 'sem'), n_participants=('sub', 'nunique'))
        rolling_summaries[study, measure] = summary

figure_panels = {
    "Coupling": ("A", "Outcome–Mood Coupling", "pearson_r"),
    "Sensitivity": ("B", "Outcome–Mood Sensitivity", "slope"),
    "Inertia": ("C", "Mood Inertia", "mood_inertia"),
    "Volatility": ("D", "Mood Volatility", "mood_volatility"),
}

fig3 = plt.figure(figsize=(18, 20))
figure_grid = fig3.add_gridspec(
    2, 2, left=0.065, right=0.99, bottom=0.045, top=0.935,
    wspace=0.16, hspace=0.16)
context_colors = {'before_wheel': '#E4BF59', 'win': 'blue', 'loss': 'red'}
context_labels = ['Before\nmajor events', 'After major\nwin', 'After major\nloss']
context_positions = np.arange(3) * 0.8

for block_index, (measure, (panel_label, ylabel, value_column)) in enumerate(figure_panels.items()):
    outer_row, outer_column = divmod(block_index, 2)
    block_grid = figure_grid[outer_row, outer_column].subgridspec(
        2, 2, height_ratios=[3, 1], wspace=0.025, hspace=0.20)
    block_axes = np.empty((2, 2), dtype=object)
    block_axes[0, 0] = fig3.add_subplot(block_grid[0, 0])
    block_axes[0, 1] = fig3.add_subplot(
        block_grid[0, 1], sharex=block_axes[0, 0], sharey=block_axes[0, 0])
    block_axes[1, 0] = fig3.add_subplot(block_grid[1, 0])
    block_axes[1, 1] = fig3.add_subplot(
        block_grid[1, 1], sharex=block_axes[1, 0], sharey=block_axes[1, 0])
    block_box_artists = []

    for study_index, (study, study_title) in enumerate(STUDIES.items()):
        ax = block_axes[0, study_index]
        data = primary_data[study, measure]
        if data.duplicated(['sub', 'wheel_type']).any():
            raise ValueError(f"{measure}: expected one summary per participant/context.")
        values = [data.loc[data['wheel_type'].eq(context), value_column].to_numpy()
                  for context in CONTEXTS]
        artists = ax.boxplot(
            values, positions=context_positions, widths=0.5, patch_artist=True,
            boxprops={'edgecolor': 'black', 'linewidth': 2, 'alpha': 0.6},
            medianprops={'color': 'black', 'linewidth': 2, 'alpha': 0.6},
            whiskerprops={'linewidth': 2}, capprops={'linewidth': 2}, showfliers=False)
        for patch, context in zip(artists['boxes'], CONTEXTS):
            patch.set_facecolor(context_colors[context])
        block_box_artists.append(artists)
        means = [np.mean(v) if len(v) else np.nan for v in values]
        sems = [stats.sem(v, ddof=1) if len(v) > 1 else np.nan for v in values]
        mean_error = ax.errorbar(
            context_positions, means, yerr=sems, fmt='o', color='darkred',
            markersize=4, markerfacecolor='white', markeredgecolor='darkred', markeredgewidth=0.8,
            elinewidth=2.5, capsize=6, capthick=2.5, zorder=10, label='Mean ±1 SEM')
        for cap in mean_error[1]:
            cap.set_markeredgewidth(2.5)
        ax.axhline(0, color='gray', linestyle='--', alpha=0.5, linewidth=2)
        ax.set_xticks(context_positions, context_labels)
        ax.tick_params(labelsize=13)
        ax.set_title(study_title, fontsize=17, pad=14)
        if study_index == 0:
            ax.set_ylabel(ylabel, fontsize=22, fontweight='bold')
            ax.legend(fontsize=12, loc='lower left')
        else:
            ax.tick_params(axis='y', labelleft=False)

    # Significance marks for the three context comparisons.
    y_min, y_max = block_axes[0, 0].get_ylim()
    y_span = y_max - y_min
    annotation_padding = 0.020 * y_span
    annotation_gap = 0.040 * y_span
    annotation_tops = []
    for ax, study, artists in zip(block_axes[0], STUDIES, block_box_artists):
        comparisons = primary_pairwise[study, measure]
        upper_whiskers = [float(np.max(artists['whiskers'][2 * index + 1].get_ydata()))
                          for index in range(3)]
        win_loss_y = max(upper_whiskers[1], upper_whiskers[2]) + annotation_padding
        before_win_y = max(upper_whiskers[0], upper_whiskers[1]) + annotation_padding
        if abs(before_win_y - win_loss_y) < annotation_gap:
            if before_win_y >= win_loss_y:
                before_win_y = win_loss_y + annotation_gap
            else:
                win_loss_y = before_win_y + annotation_gap
        before_loss_y = max(max(upper_whiskers) + annotation_padding,
                            max(win_loss_y, before_win_y) + annotation_gap)
        annotation_tops.append(before_loss_y)
        for left_context, right_context, line_y in [
                ('win', 'loss', win_loss_y),
                ('before_wheel', 'win', before_win_y),
                ('before_wheel', 'loss', before_loss_y)]:
            matches = comparisons.loc[comparisons['contrast'].isin([
                f'{left_context} - {right_context}', f'{right_context} - {left_context}'])]
            if len(matches) != 1:
                raise ValueError(f"{measure}: expected one comparison for {left_context}/{right_context}.")
            p_value = float(matches['p.value'].iloc[0])
            if not np.isfinite(p_value):
                raise ValueError(f"{measure}: non-finite pairwise p-value.")
            stars = '***' if p_value < 0.001 else '**' if p_value < 0.01 else '*' if p_value < 0.05 else 'n.s.'
            left_x = context_positions[CONTEXTS.index(left_context)]
            right_x = context_positions[CONTEXTS.index(right_context)]
            ax.plot([left_x, right_x], [line_y, line_y], color='black', linewidth=1.5, solid_capstyle='butt')
            ax.annotate(stars, xy=((left_x + right_x) / 2, line_y),
                        xytext=(0, 0.3 if stars == 'n.s.' else -6), textcoords='offset points',
                        ha='center', va='bottom', fontsize=14 if stars == 'n.s.' else 17, color='black')
    block_axes[0, 0].set_ylim(y_min, max(annotation_tops) + 0.045 * y_span)

    for study_index, study in enumerate(STUDIES):
        summary = rolling_summaries[study, measure]
        ax = block_axes[1, study_index]
        for context, context_label in [('win', 'After major win'), ('loss', 'After major loss')]:
            curve = summary.loc[summary['wheel_type'].eq(context)].sort_values('interval_index')
            x = curve['interval_index'].to_numpy(dtype=float)
            mean = curve['mean_value'].to_numpy(dtype=float)
            sem = curve['sem_value'].to_numpy(dtype=float)
            ax.plot(x, mean, color=context_colors[context], linewidth=2.5, label=context_label)
            ax.fill_between(x, mean - sem, mean + sem,
                            color=context_colors[context], alpha=0.18, linewidth=0)
        ax.set_xlabel('Within-phase mood-report interval', fontsize=13)
        ax.tick_params(labelsize=12)
        if study_index == 0:
            ax.set_ylabel(ylabel, fontsize=15)
        else:
            ax.tick_params(axis='y', labelleft=False)
            if measure == "Inertia":
                ax.legend(fontsize=12.5, loc='upper right', bbox_to_anchor=(1, 1.0),
                          ncol=2, columnspacing=0.9, handlelength=1.6, handletextpad=0.4)
            elif measure == "Volatility":
                ax.legend(fontsize=12.5, loc='lower right', bbox_to_anchor=(1, 0))
            else:
                ax.legend(fontsize=12.5, loc='upper right', bbox_to_anchor=(1, 1.0))

    # Study divider spanning both rows.
    for row in [0, 1]:
        block_axes[row, 0].spines['right'].set_visible(False)
        block_axes[row, 1].spines['left'].set_visible(False)
    separator_x = block_axes[0, 1].get_position().x0
    fig3.add_artist(Line2D(
        [separator_x, separator_x],
        [block_axes[1, 1].get_position().y0, block_axes[0, 1].get_position().y1],
        transform=fig3.transFigure, color='black', linewidth=1.4,
        solid_capstyle='butt', clip_on=False))
    fig3.align_ylabels(block_axes[:, 0])
    block_bounds = figure_grid[outer_row, outer_column].get_position(fig3)
    fig3.text(
        block_bounds.x0 - 0.045, block_bounds.y1 + 0.008, panel_label,
        fontsize=24, fontweight='bold', ha='left', va='bottom')

plt.show()

# %% [markdown]
# ## Supplementary robustness checks
# Compare post-loss with post-gain. Mixed-model tests and 95% t intervals use
# Satterthwaite degrees of freedom.

# %%
def loss_minus_gain(model, data, study, measure, check, term="wheel_typewin"):
    """Reverse the gain coefficient from the model with loss as reference."""
    row = model.coefs.loc[term]
    estimate = -row["Estimate"]
    half_width = stats.t.ppf(0.975, row["DF"]) * row["SE"]
    return dict(
        study=STUDIES[study], measure=measure, check=check,
        participants=data["sub"].nunique(), observations=len(data),
        estimate=estimate, ci_low=estimate - half_width, ci_high=estimate + half_width,
        df=row["DF"], t=-row["T-stat"], p=row["P-val"],
    )


# %% Earliest post-wheel observations and rating-scale restrictions
# For the 10–90 check, restrict the starting rating for outcome intervals and
# both ratings for adjacent pairs. Repeat with participants who have all contexts.
def restricted_summaries(intervals, pairs=None):
    first_interval = intervals["phase"].gt(1) & intervals["first_task_interval"]
    # Round only for this check so subtraction errors do not exclude ratings of 10 or 90.
    interior_intervals = intervals["starting_mood"].round(2).between(10, 90)
    later_pairs = interior_pairs = None
    if pairs is not None:
        first_pair = pairs["previous_report_index"].eq(
            pairs.groupby(CONTEXT_KEYS, observed=True)["previous_report_index"].transform("min")
        ) & pairs["wheel_type"].isin(["win", "loss"])
        later_pairs = pairs.loc[~first_pair]
        interior_pairs = pairs.loc[
            pairs["previous_mood"].between(10, 90) & pairs["mood_rating"].between(10, 90)
        ]
    return {
        "Omit earliest": summarize_measures(intervals.loc[~first_interval], later_pairs),
        "Mood 10–90": summarize_measures(
            intervals.loc[interior_intervals], interior_pairs, min_volatility_pairs=2
        ),
    }


# %% Adjustment for preceding mood
def partial_coupling(intervals):
    """Compute partial Pearson r within each participant and context."""
    rows = []
    for (sub, phase, context), group in intervals.groupby(CONTEXT_KEYS, observed=True, sort=False):
        result = pg.partial_corr(
            data=group, x="money_change", y="mood_change", covar="starting_mood",
            method="pearson",
        )
        correlation = float(result.loc["pearson", "r"])
        rows.append(dict(sub=sub, phase=phase, wheel_type=context, partial_z=fisher_z(correlation)))

    estimates = pd.DataFrame(rows)
    by_context = estimates.pivot(index="sub", columns="wheel_type", values="partial_z")
    if not np.isfinite(by_context.reindex(columns=CONTEXTS).to_numpy()).all():
        raise ValueError("Expected a valid partial correlation for each participant in all three contexts.")
    return estimates


def mood_adjusted_tests(study, intervals):
    model, data = fit_context_model(partial_coupling(intervals), "partial_z")
    coupling = loss_minus_gain(model, data, study, "Coupling", "Mood adjustment")

    # Center starting mood within study and allow it to moderate the outcome slope.
    data = intervals[["sub", "mood_change", "money_change", "wheel_type", "starting_mood"]].copy()
    data["starting_mood_c"] = data["starting_mood"] - data["starting_mood"].mean()
    data["wheel_type"] = pd.Categorical(data["wheel_type"], categories=MODEL_LEVELS)
    model = Lmer(
        "mood_change ~ money_change * wheel_type + money_change * starting_mood_c"
        " + (1 + money_change * wheel_type | sub)",
        data=data.drop(columns="starting_mood"),
    )
    model.fit(control=LMER_CONTROL, summarize=False)
    sensitivity = loss_minus_gain(
        model, data, study, "Sensitivity", "Mood adjustment", "money_change:wheel_typewin"
    )
    return coupling, sensitivity


# %% Spearman models and paired tests
# Match the primary scales by using Fisher z for Spearman coupling and raw rho for inertia.
# The paired tests use the original primary measures.
def paired_comparison(study, measure, summaries):
    paired = summaries.pivot(index="sub", columns="wheel_type", values=OUTCOMES[measure])
    paired = paired[["loss", "win"]].dropna()
    difference = paired["loss"] - paired["win"]
    paired_t = stats.ttest_rel(paired["loss"], paired["win"])
    signed_rank = stats.wilcoxon(difference) if not np.allclose(difference, 0) else None
    # The two-sided W is unsigned. For the direction check, use the same
    # nonzero differences and average ranks for ties as in the Wilcoxon test.
    nonzero = difference[difference.ne(0)].to_numpy()
    signed_rank_sum = np.sum(np.sign(nonzero) * stats.rankdata(np.abs(nonzero)))
    half_width = stats.t.ppf(0.975, len(difference) - 1) * difference.sem()
    return dict(
        study=STUDIES[study], measure=measure, participants=len(difference),
        estimate=difference.mean(), ci_low=difference.mean() - half_width,
        ci_high=difference.mean() + half_width, t=paired_t.statistic, df=len(difference) - 1,
        p_t=paired_t.pvalue, W=signed_rank.statistic if signed_rank is not None else 0.0,
        p_wilcoxon=signed_rank.pvalue if signed_rank is not None else 1.0,
        signed_rank_sum=signed_rank_sum,
    )


# %% Table S2 and supplementary results
def supplementary_models(study_intervals, primary, study_pairs=None):
    """Repeat each applicable loss-minus-gain check with the supplied outcome intervals."""
    core, extra, paired = [], [], []
    for study, intervals in study_intervals.items():
        pairs = study_pairs[study] if study_pairs is not None else None
        for check, summaries in restricted_summaries(intervals, pairs).items():
            for measure, estimates in summaries.items():
                model, data = fit_context_model(estimates, OUTCOMES[measure])
                core.append(loss_minus_gain(model, data, study, measure, check))
                if check == "Mood 10–90":
                    model, data = fit_context_model(estimates, OUTCOMES[measure], complete_contexts=True)
                    extra.append(loss_minus_gain(model, data, study, measure, "Mood 10–90, complete contexts"))

    for study, intervals in study_intervals.items():
        core.extend(mood_adjusted_tests(study, intervals))

    rank_outcomes = {"Coupling": "spearman_z", "Inertia": "mood_inertia_spearman"}
    for study, summaries in primary.items():
        for measure, estimates in summaries.items():
            if measure in rank_outcomes:
                model, data = fit_context_model(
                    estimates, rank_outcomes[measure], complete_contexts=measure == "Coupling"
                )
                extra.append(loss_minus_gain(model, data, study, measure, "Spearman"))
            paired.append(paired_comparison(study, measure, estimates))
    return pd.DataFrame(core), pd.DataFrame(extra), pd.DataFrame(paired)


table_s2, supplementary_checks, paired_results = supplementary_models(
    intervals_by_study, primary_summaries, pairs_by_study
)
paired_tests = paired_results.drop(columns="signed_rank_sum")

print("\nTable S2. Core robustness checks (loss minus gain)")
print(table_s2.to_string(index=False, float_format=lambda value: f"{value:.8g}"))
print("\nSupplement. Complete-context and rank-based checks (loss minus gain)")
print("Spearman checks use Fisher z for coupling and raw rho for inertia.")
print(supplementary_checks.to_string(index=False, float_format=lambda value: f"{value:.8g}"))
print("\nSupplement. Paired t-tests and Wilcoxon signed-rank tests (loss minus gain)")
print(paired_tests.to_string(index=False, float_format=lambda value: f"{value:.8g}"))


# %% Excluding intervals without intervening slot-machine trials
# When a pretrial rating immediately followed a wheel rating, use either one
# as the starting mood for the first trial. Leave the primary analyses above intact.
def outcome_comparisons(s1, s2, extra, paired):
    """Align signed estimates and two-sided p values for the two outcome measures."""
    results = pd.concat([
        s1.rename(columns={"contrast": "check"}), s2, extra,
        paired.assign(check="Paired t", p=paired["p_t"]),
        paired.assign(check="Wilcoxon", estimate=paired["signed_rank_sum"], p=paired["p_wilcoxon"]),
    ], ignore_index=True)
    results = results.loc[results["measure"].isin(["Coupling", "Sensitivity"])]
    return results.set_index(["study", "measure", "check"], verify_integrity=True)[["estimate", "p"]]


print("\nSupplement. Excluding intervals without intervening slot-machine trials")
trial_intervals = {}
for study, intervals in intervals_by_study.items():
    variants = trial_interval_variants(intervals)
    excluded = intervals.loc[intervals["machine_trials"].eq(0)]
    print(f"{STUDIES[study]}: excluded {len(excluded)} intervals from "
          f"{excluded['sub'].nunique()} participants, all with zero net earnings.")
    for start, eligible in variants.items():
        trial_intervals.setdefault(start, {})[study] = eligible

reference = outcome_comparisons(table_s1, table_s2, supplementary_checks, paired_results)
interval_checks = {}
for start, eligible_by_study in trial_intervals.items():
    s1, summaries, _, _ = primary_models(eligible_by_study)
    s2, extra, paired = supplementary_models(eligible_by_study, summaries)
    rerun = outcome_comparisons(s1, s2, extra, paired)
    comparison = reference.join(rerun, how="outer", lsuffix="_primary", rsuffix="_excluded")
    if not np.isfinite(comparison.to_numpy()).all():
        raise ValueError(f"Missing or nonfinite outcome comparison for {start} ratings.")
    comparison["same_direction"] = (
        np.sign(comparison["estimate_primary"]) == np.sign(comparison["estimate_excluded"])
    )
    comparison["same_significance"] = comparison["p_primary"].lt(0.05) == comparison["p_excluded"].lt(0.05)
    interval_checks[start] = comparison
    print(f"\n{start} starting rating. Contrasts are loss minus gain unless otherwise labeled.")
    print("Wilcoxon rows show the signed rank sum (positive ranks minus negative ranks).")
    print(comparison.to_string(float_format=lambda value: f"{value:.8g}"))
    preserved = comparison["same_direction"] & comparison["same_significance"]
    print(f"{preserved.sum()} of {len(comparison)} comparisons preserved direction "
          "and significance status at p < .05.")
