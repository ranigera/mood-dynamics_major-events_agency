# %% [markdown]
# # Agency effects on mood dynamics
# Figure 5, Figures S4–S6, Table S6, and supplementary checks.
# Agency benefit is active-trial mood change minus matched no-agency mood change.

# %% Imports and settings
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pingouin as pg
import seaborn as sns
import statsmodels.api as sm
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
from patsy import build_design_matrices, dmatrix
from pymer4.bridge import R2pandas
from pymer4.models import Lmer
from rpy2.robjects import FloatVector
from rpy2.robjects.packages import importr
from scipy import stats

from load_and_preprocess.agency_data import load_agency_pairs

ROOT = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DATA_DIR = ROOT / "parsed_data"
STUDY_NAMES = {1: "Discovery study", 2: "Replication study"}
CONDITION_ORDER = ["agency", "no_agency"]
CONDITION_LABELS = {"agency": "Agency", "no_agency": "No agency"}
CONDITION_COLORS = {"agency": "#4E79A7", "no_agency": "#D99038"}
OUTCOME_ORDER = ["win", "loss", "unchanged"]
OUTCOME_LABELS = {"win": "Net win", "loss": "Net loss", "unchanged": "Unchanged"}
OUTCOME_COLORS = {"win": "blue", "loss": "red", "unchanged": "#999999"}
CONTEXT_ORDER = ["before_wheel", "win", "loss"]
LMER_CONTROL = "optimizer='bobyqa', optCtrl=list(maxfun=2e5)"
lmer_test = importr("lmerTest")
lme4 = importr("lme4")
sns.set_theme(style="whitegrid", context="notebook", font_scale=1.2)
plt.rcParams.update({"axes.titlesize": 23, "axes.labelsize": 17, "xtick.labelsize": 13,
                     "ytick.labelsize": 13, "grid.alpha": .5})


# %% Matched trials
# Each participant contributes 36 pairs. The two trials share the same outcomes.
pairs_by_study = load_agency_pairs(DATA_DIR)
all_outcomes = pd.concat([pairs.net_outcome for pairs in pairs_by_study.values()])
for sample, pairs in pairs_by_study.items():
    print(f"\n{STUDY_NAMES[sample]} — {pairs['sub'].nunique()} participants, {len(pairs):,} pairs")
    print(pairs.net_outcome.abs().groupby(pairs.trial_outcome, observed=True).agg(
        pairs="size", mean_absolute_outcome="mean"
    ))


# %% Estimation and two-sided tests
def fit_model(formula, data):
    model = Lmer(formula, data=data)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "DataFrame.applymap has been deprecated", FutureWarning,
                                module="pymer4.models.Lmer")
        model.fit(REML=True, control=LMER_CONTROL, summarize=False)
    if lme4.isSingular(model.model_obj)[0]:
        print(f"Singular fit for {formula}")
    return model


def contrast(model, weights):
    """Test a named fixed-effect contrast with Satterthwaite degrees of freedom."""
    names = model.coefs.index
    if not set(weights).issubset(names):
        raise ValueError(f"Unknown coefficients: {set(weights).difference(names)}")
    vector = FloatVector([weights.get(name, 0.) for name in names])
    test = lmer_test.contest1D(model.model_obj, vector, confint=True, ddf="Satterthwaite")
    row = R2pandas(test).iloc[0]
    return dict(estimate=row["Estimate"], se=row["Std. Error"], df=row["df"],
                t=row["t value"], p=row["Pr(>|t|)"], ci_low=row["lower"], ci_high=row["upper"])


def mean_test(values, reference=None):
    """Test a participant mean against zero or a paired difference between conditions."""
    if reference is None:
        differences = values
        test = stats.ttest_1samp(values, 0.)
    else:
        differences = values - reference
        test = stats.ttest_rel(values, reference)
    ci = test.confidence_interval()
    return dict(estimate=differences.mean(), se=differences.sem(), df=test.df,
                t=test.statistic, p=test.pvalue, ci_low=ci.low, ci_high=ci.high)


def benefit_by_outcome(pairs, test_unchanged=True):
    """Use each reference intercept to test the agency benefit for that outcome."""
    results = {}
    references = OUTCOME_ORDER if test_unchanged else ["win", "loss"]
    for outcome in references:
        levels = [outcome] + [level for level in pairs.trial_outcome.cat.categories if level != outcome]
        data = pairs.assign(trial_outcome=pairs.trial_outcome.cat.reorder_categories(levels))
        model = fit_model("agency_benefit ~ trial_outcome + (1 | sub)", data)
        results[outcome] = contrast(model, {"(Intercept)": 1})
        if outcome == "loss":
            # With loss as the reference, the win coefficient is the gain–loss difference.
            difference = contrast(model, {"trial_outcomewin": 1})
    results["win_minus_loss"] = difference
    return results


def fisher_z(r):
    return np.arctanh(np.clip(r, -.999999, .999999))


def participant_responses(pairs, by_context=False, include_ranks=False):
    """Estimate coupling and sensitivity on identical trials in both conditions."""
    keys = ["sub", "wheel_context"] if by_context else ["sub"]
    rows = []
    for key, group in pairs.groupby(keys, sort=False, observed=True):
        money = group.net_outcome
        if len(group) < 3 or money.nunique() < 2:
            continue
        # Constant mood change permits a zero slope but makes correlation undefined.
        can_correlate = group.agency_mood_change.nunique() > 1 and group.replay_mood_change.nunique() > 1
        for condition, change in zip(CONDITION_ORDER, [group.agency_mood_change, group.replay_mood_change]):
            r = stats.pearsonr(money, change).statistic if can_correlate else np.nan
            row = dict(zip(keys, key))
            row.update(condition=condition, pearson_r=r, pearson_z=fisher_z(r),
                       slope=stats.linregress(money, change).slope)
            if include_ranks:
                rho = stats.spearmanr(money, change).statistic if can_correlate else np.nan
                row["spearman_z"] = fisher_z(rho)
            rows.append(row)
    return pd.DataFrame(rows)


def paired_values_by_condition(responses, measure):
    return responses.pivot(index="sub", columns="condition", values=measure)[CONDITION_ORDER].dropna()


# %% Agency benefit overall and by net outcome
# The overall test uses participant means. The outcome model uses individual pairs.
condition_means_by_study, overall_tests, outcome_tests = {}, {}, {}
for sample, pairs in pairs_by_study.items():
    means = pairs.groupby("sub")[["agency_benefit", "agency_mood_change", "replay_mood_change"]].mean()
    condition_means_by_study[sample] = means
    overall_tests[sample] = mean_test(means.agency_benefit)
    outcome_tests[sample] = benefit_by_outcome(pairs)
    print(f"\n{STUDY_NAMES[sample]} — agency benefit in mood points")
    results = {"overall": overall_tests[sample], **outcome_tests[sample]}
    print(pd.DataFrame(results).T.to_string(float_format=lambda value: f"{value:.10g}"))


# %% Mood–outcome coupling and exploratory outcome sensitivity
# Test Fisher-z correlations and untransformed OLS slopes within participants.
responses_by_study, response_tests = {}, {}
for sample, pairs in pairs_by_study.items():
    responses = participant_responses(pairs, include_ranks=True)
    responses_by_study[sample] = responses
    print(f"\n{STUDY_NAMES[sample]} — agency minus no agency")
    for measure in ["pearson_z", "slope"]:
        paired = paired_values_by_condition(responses, measure)
        response_tests[sample, measure] = mean_test(paired.agency, paired.no_agency)
    tests = {measure: response_tests[sample, measure] for measure in ["pearson_z", "slope"]}
    print(pd.DataFrame(tests).T.to_string(float_format=lambda value: f"{value:.8g}"))


# %% Figure 5B — Descriptive cubic splines
# Fit all pairs with equal total weight per participant and participant-clustered SEs.
# The pooled central 98% sets the display range only.
money_display_limits = all_outcomes.quantile([.01, .99]).to_numpy()
smooth_curves_by_study = {}
for sample, pairs in pairs_by_study.items():
    design = dmatrix("bs(net_outcome, df=5, degree=3)", pairs, return_type="dataframe")
    money_grid = np.linspace(max(money_display_limits[0], pairs.net_outcome.min()),
                             min(money_display_limits[1], pairs.net_outcome.max()), 300)
    grid_design = build_design_matrices([design.design_info], {"net_outcome": money_grid})[0]
    weights = 1 / pairs.groupby("sub")["sub"].transform("size")
    smooth = sm.WLS(pairs.agency_benefit, design, weights=weights).fit(
        cov_type="cluster", cov_kwds={"groups": pairs["sub"]}
    )
    prediction = smooth.get_prediction(np.asarray(grid_design))
    smooth_curves_by_study[sample] = (money_grid, prediction.predicted_mean, prediction.se_mean)


# %% Figure 5C — Individual slope markers
# Hide both markers and their line if either slope exceeds 5 SD from its condition mean.
# All participants contribute to the boxes, summary statistics, and tests.
hidden_slope_subjects = {}
for sample, responses in responses_by_study.items():
    slopes = paired_values_by_condition(responses, "slope")
    z = (slopes - slopes.mean()) / slopes.std()
    hidden_slope_subjects[sample] = slopes.index[z.abs().gt(5).any(axis=1)]
    print(f"{STUDY_NAMES[sample]} — hidden slope pairs in Fig. 5C: {len(hidden_slope_subjects[sample])}")


def significance_label(p, show_trend=False):
    if p < .001:
        return "***"
    if p < .01:
        return "**"
    if p < .05:
        return "*"
    return "#" if show_trend and p < .10 else "n.s."


# %% Figure 5 — Agency effects on mood dynamics
# A. Participant means, paired differences, and their smoothed distributions.
# Boxes show the median and interquartile range. Means include all participants.
condition_positions = [0, 1.3, 2.1]
density_borders = (-.9, 3.2)  # Left/right borders control the gaps beside the boxes.
summary_colors = ['#888888'] + [CONDITION_COLORS[c] for c in CONDITION_ORDER]
summary_labels = ['Agency − No agency\n(paired differences)', 'Agency', 'No\nagency']
summary_line_colors = ['#404040'] + [CONDITION_COLORS[c] for c in CONDITION_ORDER]
summary_fill_alpha = .25  # Identical fill opacity for boxes and distributions.
# Panel dimensions in inches.
combined_height = 15.65
lower_axes_height = 4.8
top_height = 9 * .95
left_width = 17 * .95
right_scale = 1.5
right_width = 7
panel_gap = .35
figure_width = left_width+panel_gap+right_width
right_origin = left_width+panel_gap
fig5 = plt.figure(figsize=(figure_width, combined_height))
top_origin = combined_height-top_height
top_layout = fig5.add_gridspec(1, 2, left=.14*left_width/figure_width, right=.985*left_width/figure_width,
                               bottom=(top_origin+.20*top_height)/combined_height,
                               top=(top_origin+.88*top_height)/combined_height, wspace=.04)
axes = []
for column, sample in enumerate((1, 2)):
    ax = fig5.add_subplot(top_layout[0, column], sharey=axes[0] if column else None)
    axes.append(ax)
    means = condition_means_by_study[sample]
    paired_values = means[['agency_benefit', 'agency_mood_change', 'replay_mood_change']].to_numpy()
    boxes = ax.boxplot(paired_values, positions=condition_positions, widths=.48, patch_artist=True, showfliers=False,
                       boxprops={'linewidth': 1.6}, medianprops={'linewidth': 1.6},
                       whiskerprops={'linewidth': 1.6}, capprops={'linewidth': 1.6})
    for x, color in enumerate(summary_colors):
        boxes['boxes'][x].set_facecolor(to_rgba(color, summary_fill_alpha))
        boxes['boxes'][x].set_edgecolor(summary_line_colors[x])
        boxes['boxes'][x].set_linewidth(2.8 if x == 0 else 1.8)
        for artist in [boxes['medians'][x], *boxes['whiskers'][2*x:2*x+2], *boxes['caps'][2*x:2*x+2]]:
            artist.set_color(summary_line_colors[x])
            artist.set_linewidth(2.8 if x == 0 else 1.8)
        values = paired_values[:, x]
        mean_key = ax.errorbar(condition_positions[x], values.mean(), yerr=stats.sem(values), fmt='o',
                               color='#B22222', mfc='white', mec='#B22222', ms=5.5, mew=1.4,
                               elinewidth=3.6, capsize=7, capthick=3.6, zorder=10, label='Mean ±1 SEM')
    significance = significance_label(overall_tests[sample]["p"])
    benefit_top = boxes['whiskers'][1].get_ydata().max()
    ax.annotate(significance, (condition_positions[0], benefit_top), xytext=(0, -5),
                textcoords='offset points', ha='center', va='bottom', fontsize=26, fontweight='bold')
    ax.margins(y=.13)
    ax.axhline(0, color='gray', ls='--', lw=1.3, alpha=.65, zorder=0)
    ax.set_title(STUDY_NAMES[sample], fontsize=30, pad=14)
    ax.set(xlim=density_borders, xticks=condition_positions, xticklabels=summary_labels)
    ax.set_ylabel('Mood change (points)' if column == 0 else '', fontsize=26, labelpad=-3)
    ax.tick_params(axis='x', labelsize=21, rotation=0)
    ax.tick_params(axis='y', labelsize=22)
    if column:
        ax.tick_params(axis='y', labelleft=False)
    ax.grid(axis='x', visible=False)
    ax.grid(axis='y', color='#cccccc', alpha=.35, linewidth=.8)
    ax.set_axisbelow(True)
# Draw densities inward from both borders, aligned with the mood-change axis.
density_grid = np.linspace(*axes[0].get_ylim(), 501)
condition_densities = {}
for sample in (1, 2):
    means = condition_means_by_study[sample]
    for condition, value in [('agency', 'agency_mood_change'), ('no_agency', 'replay_mood_change')]:
        condition_densities[(sample, condition)] = stats.gaussian_kde(means[value])(density_grid)
    # Estimate the density of within-participant differences.
    benefit = means.agency_benefit
    condition_densities[(sample, 'benefit')] = stats.gaussian_kde(benefit)(density_grid)
density_width = .60  # Maximum horizontal width of the sideways distributions.
density_scale = density_width / max(d.max() for d in condition_densities.values())
for ax, sample in zip(axes, (1, 2)):
    for condition in CONDITION_ORDER:
        density = condition_densities[(sample, condition)]
        edge = density_borders[1] - density_scale*density
        ax.fill_betweenx(density_grid, edge, density_borders[1], color=CONDITION_COLORS[condition],
                         alpha=summary_fill_alpha, linewidth=0, zorder=2)
        ax.plot(edge, density_grid, color=CONDITION_COLORS[condition], lw=1.8, zorder=3)
    benefit_edge = density_borders[0] + density_scale*condition_densities[(sample, 'benefit')]
    ax.fill_betweenx(density_grid, density_borders[0], benefit_edge,
                     color=summary_colors[0], alpha=summary_fill_alpha, linewidth=0, zorder=2)
    ax.plot(benefit_edge, density_grid, color=summary_line_colors[0], lw=2.8, zorder=3)
axes[0].set_ylim(-10, 14)  # Shared by both study panels.
axes[0].legend(handles=[mean_key], loc='upper right', bbox_to_anchor=(.98, .98),
               fontsize=20, markerscale=1.3, frameon=True, facecolor='white', edgecolor='#cccccc', framealpha=.95,
               borderpad=.65, handlelength=1.6, handleheight=1.6, handletextpad=.6)
axes[0].spines['right'].set_color('#cccccc')
axes[0].spines['right'].set_linewidth(.8)
axes[1].spines['left'].set_color('#cccccc')
axes[1].spines['left'].set_linewidth(.8)
fig5.text(.07*left_width/figure_width, top_layout.top+.012, 'A', fontsize=32, fontweight='bold', va='bottom')

# B. Spline with participant-clustered SEs and category estimates with model SEs.
layout = fig5.add_gridspec(1, 2, left=.14*left_width/figure_width, right=.985*left_width/figure_width,
                           top=(2.25+lower_axes_height)/combined_height, bottom=2.25/combined_height, wspace=.04)
smooth_axes, category_axes = [], []
for column, sample in enumerate((1, 2)):
    study_layout = layout[0, column].subgridspec(1, 2, width_ratios=[3, 2.1], wspace=0)
    ax = fig5.add_subplot(study_layout[0, 0], sharey=smooth_axes[0] if column else None)
    category_ax = fig5.add_subplot(study_layout[0, 1], sharey=ax)
    smooth_axes.append(ax)
    category_axes.append(category_ax)
    money_grid, mean, se = smooth_curves_by_study[sample]
    # Color the same fitted curve by outcome sign.
    plot_grid = np.unique(np.r_[money_grid, 0.])
    plot_mean = np.interp(plot_grid, money_grid, mean)
    plot_se = np.interp(plot_grid, money_grid, se)
    for outcome, mask in [('loss', plot_grid <= 0), ('win', plot_grid >= 0)]:
        ax.plot(plot_grid[mask], plot_mean[mask], color=OUTCOME_COLORS[outcome], lw=3.6, zorder=3)
        ax.fill_between(plot_grid[mask], (plot_mean-plot_se)[mask], (plot_mean+plot_se)[mask],
                        color=OUTCOME_COLORS[outcome], alpha=.18, linewidth=0, zorder=2)
    # The gray point marks the descriptive spline at zero.
    ax.scatter(0, np.interp(0, money_grid, mean), s=35, color=OUTCOME_COLORS['unchanged'],
               edgecolors='none', zorder=4)
    ax.axvline(0, color='.5', ls='--', lw=1.2, zorder=1)
    ax.set_xlim(money_display_limits)
    ax.set_xlabel('Net trial outcome (game dollars)', fontsize=22, labelpad=12)
    ax.set_ylabel('Agency benefit (mood points)' if column == 0 else '', fontsize=26, labelpad=9)
    ax.tick_params(axis='both', labelsize=22)
    for x, outcome in enumerate(OUTCOME_ORDER + ["win_minus_loss"]):
        row = outcome_tests[sample][outcome]
        color = OUTCOME_COLORS.get(outcome, "#404040")
        category_ax.errorbar(x, row["estimate"], yerr=row["se"], fmt="o", color=color,
                             mfc="white", mec=color, ms=7, mew=2.2, elinewidth=4,
                             capsize=7, capthick=4, zorder=5)
        upper = row["estimate"] + row["se"]
        significance = significance_label(row["p"], show_trend=True)
        label_offset = -7 if '*' in significance else 2
        category_ax.annotate(significance, (x, upper), xytext=(0, label_offset), textcoords='offset points',
                             ha='center', va='bottom', fontsize=21 if significance == 'n.s.' else 26,
                             fontweight='normal' if significance == 'n.s.' else 'bold', zorder=10)
    category_ax.set(xlim=(-.5, 3.5), xticks=[])
    category_ax.set_xlabel('Model estimates', fontsize=21, labelpad=12)
    for x, label in enumerate(['Win', 'Loss', 'Unchanged', 'Win − Loss\ndifference']):
        category_ax.text(x, .04, label, transform=category_ax.get_xaxis_transform(),
                         ha='center', va='bottom', fontsize=17, rotation=90)
    for panel in (ax, category_ax):
        panel.axhline(0, color='.5', ls='--', lw=1.2, zorder=1)
        panel.grid(axis='x', visible=False)
        panel.grid(axis='y', color='#cccccc', alpha=.4, linewidth=.8)
        panel.set_axisbelow(True)
    ax.spines['right'].set_visible(False)
    category_ax.spines['left'].set_color('#404040')
    category_ax.spines['left'].set_linewidth(1.3)
    category_ax.tick_params(axis='y', left=False, labelleft=False)
    if column:
        ax.tick_params(axis='y', left=False, labelleft=False)
    study_center = (ax.get_position().x0+category_ax.get_position().x1)/2
    fig5.text(study_center, layout.top+.40/combined_height, STUDY_NAMES[sample],
              ha='center', va='center', fontsize=30)
# Reserve headroom for the significance symbols on the shared lower y-axis.
lower_y_min, lower_y_max = smooth_axes[0].get_ylim()
smooth_axes[0].set_ylim(lower_y_min, lower_y_max+.10*(lower_y_max-lower_y_min))
category_axes[0].spines['right'].set_color('#cccccc')
category_axes[0].spines['right'].set_linewidth(.8)
smooth_axes[1].spines['left'].set_color('#cccccc')
smooth_axes[1].spines['left'].set_linewidth(.8)
fig5.text(.07*left_width/figure_width, layout.top+.012, 'B', fontsize=32, fontweight='bold', va='bottom')

# C. Plot raw correlations and slopes. The paired tests use Fisher z and raw slopes.
sns.set_style('whitegrid')
sns.set_context('notebook', font_scale=1.2)
condition_x = np.array([0, .8])
right_axes = np.empty((2, 2), dtype=object)
right_layout = fig5.add_gridspec(2, 2,
                                 left=(right_origin+.14*right_width)/figure_width,
                                 right=(right_origin+.99*right_width)/figure_width,
                                 bottom=layout.bottom, top=top_layout.top, hspace=.045, wspace=.025)
for row_index in (0, 1):
    for column in (0, 1):
        right_axes[row_index, column] = fig5.add_subplot(
            right_layout[row_index, column],
            sharex=right_axes[0, 0] if row_index or column else None,
            sharey=right_axes[row_index, 0] if column else None,
        )
for row_index, (measure, ylabel) in enumerate([
        ('pearson_r', 'Outcome–Mood Coupling'), ('slope', 'Outcome–Mood Sensitivity')]):
    for column, sample in enumerate((1, 2)):
        ax = right_axes[row_index, column]
        paired = paired_values_by_condition(responses_by_study[sample], measure)
        values = paired.to_numpy()
        jitter = np.random.default_rng(1).uniform(-.12, .12, len(paired))
        visible = np.ones(len(paired), dtype=bool)
        if measure == 'slope':
            visible = ~paired.index.isin(hidden_slope_subjects[sample])
        ax.plot(condition_x[:, None]+jitter[visible], values[visible].T,
                color='.45', alpha=.10, lw=.8, zorder=1)
        artists = ax.boxplot(values, positions=condition_x, widths=.5, patch_artist=True,
                             boxprops={'edgecolor': to_rgba('black', .6), 'linewidth': 2*right_scale},
                             medianprops={'color': 'black', 'linewidth': 2*right_scale, 'alpha': .6},
                             whiskerprops={'color': 'black', 'linewidth': 2*right_scale},
                             capprops={'color': 'black', 'linewidth': 2*right_scale}, showfliers=False, manage_ticks=False)
        for x, condition in enumerate(CONDITION_ORDER):
            artists['boxes'][x].set_facecolor(to_rgba(CONDITION_COLORS[condition], .25))
            artists['boxes'][x].set_edgecolor(CONDITION_COLORS[condition])
            for artist in [artists['medians'][x], *artists['whiskers'][2*x:2*x+2], *artists['caps'][2*x:2*x+2]]:
                artist.set_color(CONDITION_COLORS[condition])
                artist.set_alpha(1.)
            ax.scatter(condition_x[x]+jitter[visible], values[visible, x], s=20*right_scale**2,
                       color=CONDITION_COLORS[condition], alpha=.30, edgecolors='none', zorder=3)
        mean_error = ax.errorbar(condition_x, values.mean(axis=0), yerr=stats.sem(values, axis=0),
                                 fmt='o', color='darkred', markersize=4*right_scale, markerfacecolor='white',
                                 markeredgecolor='darkred', markeredgewidth=.8, elinewidth=2.5*right_scale,
                                 capsize=6*right_scale, capthick=2.5*right_scale, zorder=10, label='Mean ±1 SEM')
        for cap in mean_error[1]:
            cap.set_markeredgewidth(2.5*right_scale)
        ax.axhline(0, color='gray', linestyle='--', alpha=.5, linewidth=2*right_scale)
        ax.set(xlim=(-.4, 1.2), xticks=condition_x,
               xticklabels=[CONDITION_LABELS[c] for c in CONDITION_ORDER])
        ax.tick_params(labelsize=22)
        ax.tick_params(axis='x', labelbottom=(row_index == 1))
        if row_index == 0:
            ax.set_title(STUDY_NAMES[sample], fontsize=25, pad=14)
        if column == 0:
            ax.set_ylabel(ylabel, fontsize=26)
        else:
            ax.tick_params(axis='y', labelleft=False)
        if row_index == 0 and column == 0:
            ax.legend(handles=[mean_error], fontsize=20, loc='lower left')
        y_min, y_max = ax.get_ylim()
        y_span = y_max-y_min
        comparison_y = max(artists['whiskers'][1].get_ydata().max(),
                           artists['whiskers'][3].get_ydata().max())+.020*y_span
        test_measure = "pearson_z" if measure == "pearson_r" else "slope"
        stars = significance_label(response_tests[sample, test_measure]["p"])
        ax.plot(condition_x, [comparison_y, comparison_y], color='black',
                linewidth=1.5*right_scale, solid_capstyle='butt')
        ax.annotate(stars, xy=(condition_x.mean(), comparison_y),
                    xytext=(0, (.3 if stars == 'n.s.' else -6)*right_scale), textcoords='offset points',
                    ha='center', va='bottom', fontsize=21 if stars == 'n.s.' else 26,
                    fontweight='normal' if stars == 'n.s.' else 'bold', color='black')
# Divide the two studies across both rows.
for row_index in (0, 1):
    right_axes[row_index, 0].spines['right'].set_visible(False)
    right_axes[row_index, 1].spines['left'].set_visible(False)
separator_x = right_axes[0, 1].get_position().x0
fig5.add_artist(Line2D([separator_x, separator_x],
                       [right_axes[1, 1].get_position().y0, right_axes[0, 1].get_position().y1],
                       transform=fig5.transFigure, color='black', linewidth=1.4*right_scale,
                       solid_capstyle='butt', clip_on=False))
fig5.align_ylabels(right_axes[:, 0])
panel_c_x = right_axes[0, 0].get_position().x0-.08*left_width/figure_width
fig5.text(panel_c_x, right_axes[0, 0].get_position().y1+.012,
          'C', fontsize=32, fontweight='bold', va='bottom')
plt.show()


# %% Figure S4 — Distribution of net monetary outcomes
# One observation per pair. Only the displayed range is limited to the pooled central 99.9%.
outcome_bin_width = .01
outcome_bins = np.arange(np.floor(all_outcomes.min()/outcome_bin_width)-.5,
                         np.ceil(all_outcomes.max()/outcome_bin_width)+1.5)*outcome_bin_width
# Reserve headroom for the inset so it does not cover the histogram.
outcome_histogram_ymax = 1.55*max(100*np.histogram(data.net_outcome, bins=outcome_bins)[0].max()/len(data)
                                  for data in pairs_by_study.values())
outcome_display_limits = all_outcomes.quantile([.0005, .9995]).to_numpy()
print(
    f'Displayed net-outcome range: {outcome_display_limits[0]:.6g} to {outcome_display_limits[1]:.6g} game dollars')
for sample, data in pairs_by_study.items():
    below = int(data.net_outcome.lt(outcome_display_limits[0]).sum())
    above = int(data.net_outcome.gt(outcome_display_limits[1]).sum())
    print(f"{STUDY_NAMES[sample]} — pairs outside the display: {below + above:,} "
          f"({100 * (below + above) / len(data):.3f}%)")
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharex=True, sharey=True)
for column, sample in enumerate((1, 2)):
    ax = axes[column]
    data = pairs_by_study[sample]
    for outcome in ['loss', 'unchanged', 'win']:
        values = data.loc[data.trial_outcome.eq(outcome), 'net_outcome']
        ax.hist(values, bins=outcome_bins, weights=np.full(len(values), 100/len(data)),
                color=OUTCOME_COLORS[outcome], alpha=.65, edgecolor='white', linewidth=.3, label=OUTCOME_LABELS[outcome])
    ax.set_xlim(outcome_display_limits)
    ax.axvline(0, color='.4', ls='--', lw=1, zorder=.5)
    ax.set_title(STUDY_NAMES[sample], fontsize=28, pad=14)
    ax.set_xlabel('Net trial outcome (game dollars)', fontsize=22, labelpad=12)
    ax.set_ylabel('Agency–no-agency pairs (%)' if column == 0 else '', fontsize=22, labelpad=12)
    ax.tick_params(axis='both', labelsize=18)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.grid(axis='x', visible=False)
    ax.grid(axis='y', color='#cccccc', alpha=.4, linewidth=.8)
    ax.set_axisbelow(True)
    # Inset bar lengths show percentages of all pairs in this study.
    legend_count_x = 100*data.trial_outcome.value_counts().max()/len(data)+5
    legend_ax = ax.inset_axes([.15, .70, .83, .28], zorder=5)
    legend_ax.set(xlim=(-65, legend_count_x+95), ylim=(-.6, 2.6), xticks=[], yticks=[])
    legend_ax.set_facecolor('white')
    legend_ax.grid(False)
    for spine in legend_ax.spines.values():
        spine.set_color('#cccccc')
    for y, outcome in zip([2, 1, 0], ['loss', 'unchanged', 'win']):
        count = int(data.trial_outcome.eq(outcome).sum())
        percentage = 100*count/len(data)
        legend_ax.barh(y, percentage, height=.68, color=OUTCOME_COLORS[outcome], alpha=.65, edgecolor='none')
        legend_ax.text(-5, y, OUTCOME_LABELS[outcome], ha='right', va='center', fontsize=14)
        legend_ax.text(legend_count_x, y,
                       f'N = {count:,} ({percentage:.1f}%)', ha='left', va='center', fontsize=14)
    ax.set_ylim(0, outcome_histogram_ymax)
fig.tight_layout()
fig.subplots_adjust(wspace=.06)
plt.show()


# %% Figure S5 — Mood responses following net wins and losses
# Each box uses participant means for that category. Curves show the paired differences.
outcome_box_groups = [[('agency_benefit', 'win'), ('agency_benefit', 'loss')],
                      [('agency_mood_change', 'win'), ('replay_mood_change', 'win')],
                      [('agency_mood_change', 'loss'), ('replay_mood_change', 'loss')]]
outcome_group_positions = [[0, .9], [2.7, 3.6], [4.9, 5.8]]
outcome_measures = ['agency_benefit', 'agency_mood_change', 'replay_mood_change']
outcome_group_labels = ['Agency − No agency\n(paired differences)', 'Win', 'Loss']
outcome_density_border = -1.2
outcome_right_border = 6.45
outcome_density_width = .75
outcome_participant_means = {}
outcome_size_factor = .95
fig, axes = plt.subplots(1, 2, figsize=(17*outcome_size_factor, 9*outcome_size_factor), sharey=True)
for column, sample in enumerate((1, 2)):
    ax = axes[column]
    participant_outcomes = pairs_by_study[sample].groupby(
        ['sub', 'trial_outcome'], observed=True)[outcome_measures].mean().reset_index()
    outcome_participant_means[sample] = participant_outcomes
    for group_index, (specifications, positions) in enumerate(zip(outcome_box_groups, outcome_group_positions)):
        values = [participant_outcomes.loc[participant_outcomes.trial_outcome.eq(outcome), measure].dropna().to_numpy()
                  for measure, outcome in specifications]
        line_width = 2.8 if group_index == 0 else 1.8
        boxes = ax.boxplot(values, positions=positions, widths=.48, patch_artist=True, showfliers=False,
                           manage_ticks=False, boxprops=dict(linewidth=line_width),
                           medianprops=dict(linewidth=line_width),
                           whiskerprops=dict(linewidth=line_width),
                           capprops=dict(linewidth=line_width))
        for box_index, (x, (_, outcome), participant_values, box) in enumerate(
            zip(positions, specifications, values, boxes['boxes'])
        ):
            color = OUTCOME_COLORS[outcome]
            box.set_facecolor(to_rgba(color, .25))
            box.set_edgecolor(color)
            ends = slice(2 * box_index, 2 * box_index + 2)
            for artist in [boxes['medians'][box_index], *boxes['whiskers'][ends], *boxes['caps'][ends]]:
                artist.set_color(color)
            mean_key = ax.errorbar(x, participant_values.mean(), yerr=stats.sem(participant_values), fmt='o',
                                   color='#B22222', mfc='white', mec='#B22222', ms=5.5, mew=1.4,
                                   elinewidth=3.6, capsize=7, capthick=3.6, zorder=10, label='Mean ±1 SEM')
        ax.text(np.mean(positions), -.18, outcome_group_labels[group_index],
                transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=22)
    ax.axhline(0, color='gray', ls='--', lw=1.3, alpha=.65, zorder=0)
    ax.set_title(STUDY_NAMES[sample], fontsize=30, pad=14)
    ax.set(xlim=(outcome_density_border, outcome_right_border), xticks=np.ravel(outcome_group_positions),
           xticklabels=['Win', 'Loss', 'Agency', 'No\nagency', 'Agency', 'No\nagency'])
    ax.set_ylabel('Mood change (points)' if column == 0 else '', fontsize=26, labelpad=9)
    ax.tick_params(axis='x', labelsize=18, rotation=20)
    ax.tick_params(axis='y', labelsize=22)
    ax.grid(axis='x', visible=False)
    ax.grid(axis='y', color='#cccccc', alpha=.35, linewidth=.8)
    ax.set_axisbelow(True)
    ax.margins(y=.13)
# Use all participant category means for each KDE, with one shared density-width scale.
outcome_density_grid = np.linspace(*axes[0].get_ylim(), 501)
outcome_densities = {}
for sample, participant_outcomes in outcome_participant_means.items():
    for outcome in ('win', 'loss'):
        mask = participant_outcomes.trial_outcome.eq(outcome)
        values = participant_outcomes.loc[mask, 'agency_benefit'].dropna()
        outcome_densities[(sample, outcome)] = stats.gaussian_kde(values)(outcome_density_grid)
outcome_density_scale = outcome_density_width / max(d.max() for d in outcome_densities.values())
for ax, sample in zip(axes, (1, 2)):
    for outcome in ('win', 'loss'):
        edge = outcome_density_border + outcome_density_scale*outcome_densities[(sample, outcome)]
        ax.fill_betweenx(outcome_density_grid, outcome_density_border, edge,
                         color=OUTCOME_COLORS[outcome], alpha=.25, linewidth=0, zorder=2)
        ax.plot(edge, outcome_density_grid, color=OUTCOME_COLORS[outcome], lw=2.8, zorder=3)
axes[0].set_ylim(outcome_density_grid[0], outcome_density_grid[-1])
axes[0].legend(handles=[mean_key], loc='lower center', bbox_to_anchor=(.5, .025),
               fontsize=20, markerscale=1.3, frameon=True, facecolor='white', edgecolor='#cccccc', framealpha=.95,
               borderpad=.65, handlelength=1.6, handleheight=1.6, handletextpad=.6)
fig.subplots_adjust(left=.10, right=.985, top=.88, bottom=.28, wspace=.04)
axes[0].spines['right'].set_visible(False)
axes[1].spines['left'].set_color('black')
axes[1].spines['left'].set_linewidth(1.3)
plt.show()


# %% [markdown]
# ## Robustness and sensitivity of agency effects
# The joint benefit models exclude unchanged outcomes. All other checks retain
# eligible unchanged pairs. The active trial always precedes its replay.

# %% Trial-level covariates
def trial_data(pairs):
    """Stack both trials per pair, centering across conditions within this study."""
    rows = []
    for condition, change, start, position in [
        ("agency", "agency_mood_change", "starting_mood_agency", "active_task_trial"),
        ("no_agency", "replay_mood_change", "starting_mood_replay", "replay_task_trial"),
    ]:
        rows.append(pairs[["sub", "trial_outcome", "net_outcome"]].assign(
            matched_pair=np.arange(len(pairs)).astype(str), condition=condition,
            mood_change=pairs[change], starting_mood=pairs[start], trial_number=pairs[position],
        ))
    trials = pd.concat(rows, ignore_index=True)
    trials["condition"] = pd.Categorical(trials.condition, categories=["no_agency", "agency"])
    trials["starting_mood_c"] = (trials.starting_mood - trials.starting_mood.mean()) / 10
    trials["trial_number_c"] = (trials.trial_number - trials.trial_number.mean()) / 10
    trials["amount_c"] = (trials.net_outcome - trials.net_outcome.mean()) / .1
    return trials


# %% Adjusted agency benefit — preceding mood, signed outcome, and trial position
# The condition coefficient in the category model is the effect following gains.
adjusted_benefits = {}
for sample, pairs in pairs_by_study.items():
    trials = trial_data(pairs.loc[pairs.net_outcome.ne(0)])
    trials["trial_outcome"] = pd.Categorical(trials.trial_outcome, categories=["win", "loss"])
    print(f"\n{STUDY_NAMES[sample]} — joint adjustment, {trials['sub'].nunique()} participants, "
          f"{trials.matched_pair.nunique():,} pairs")
    controls = "starting_mood_c * trial_number_c * amount_c"
    overall = fit_model(
        f"mood_change ~ condition + {controls} + (1 + condition | sub) + (1 | matched_pair)", trials
    )
    category = fit_model(
        f"mood_change ~ condition * trial_outcome + {controls} "
        "+ (1 + condition * trial_outcome | sub) + (1 | matched_pair)", trials
    )
    adjusted_benefits[sample] = {
        "overall": contrast(overall, {"conditionagency": 1}),
        "win": contrast(category, {"conditionagency": 1}),
        "loss": contrast(category, {"conditionagency": 1, "conditionagency:trial_outcomeloss": 1}),
        "win_minus_loss": contrast(category, {"conditionagency:trial_outcomeloss": -1}),
    }


# %% Restrict both preceding mood ratings to 10–90 inclusive
# The overall benefit uses all eligible participants. Correlations and slopes
# require at least three eligible pairs per participant.
# Round only for the range check so subtraction preserves ratings at 10 and 90.
restricted_benefits, restricted_responses = {}, {}
for sample, pairs in pairs_by_study.items():
    restricted = pairs.loc[
        pairs.starting_mood_agency.round(2).between(10, 90)
        & pairs.starting_mood_replay.round(2).between(10, 90)
    ]
    benefit = restricted.groupby("sub").agency_benefit.mean()
    restricted_benefits[sample] = {
        "overall": mean_test(benefit),
        **benefit_by_outcome(restricted, test_unchanged=False),
    }
    print(f"\n{STUDY_NAMES[sample]} — both starts 10–90")
    print(f"Benefit, {len(benefit)} participants, {len(restricted):,} pairs")
    responses = participant_responses(restricted)
    for measure in ["pearson_z", "slope"]:
        paired = paired_values_by_condition(responses, measure)
        restricted_responses[sample, measure] = mean_test(paired.agency, paired.no_agency)
        n_pairs = restricted["sub"].isin(paired.index).sum()
        print(f"{measure}, {len(paired)} participants, {n_pairs:,} pairs")


# %% Adjusted coupling — partial Pearson correlations
# Control for pre-trial mood separately within each participant and agency condition.
adjusted_coupling = {}
for sample, pairs in pairs_by_study.items():
    rows = []
    for sub, group in pairs.groupby("sub", sort=False):
        if len(group) < 4:
            continue
        row = {"sub": sub}
        for condition, change, start in [
            ("agency", "agency_mood_change", "starting_mood_agency"),
            ("no_agency", "replay_mood_change", "starting_mood_replay"),
        ]:
            result = pg.partial_corr(
                data=group, x="net_outcome", y=change, covar=start, method="pearson",
            )
            correlation = float(result.loc["pearson", "r"])
            if np.isfinite(correlation):
                row[condition] = fisher_z(correlation)
        if all(condition in row for condition in CONDITION_ORDER):
            rows.append(row)
    paired = pd.DataFrame(rows).set_index("sub")
    adjusted_coupling[sample] = mean_test(paired.agency, paired.no_agency)
    print(f"{STUDY_NAMES[sample]} — partial coupling, {len(paired)} participants, "
          f"{pairs['sub'].isin(paired.index).sum():,} pairs")


# %% Adjusted sensitivity — trial-level outcome × agency interaction
# Convert the slope difference from mood points per $0.10 to points per game dollar.
adjusted_sensitivity = {}
for sample, pairs in pairs_by_study.items():
    trials = trial_data(pairs)
    print(f"{STUDY_NAMES[sample]} — adjusted sensitivity, {trials['sub'].nunique()} participants, "
          f"{trials.matched_pair.nunique():,} pairs")
    model = fit_model(
        "mood_change ~ amount_c * condition + amount_c * starting_mood_c "
        "+ (1 + amount_c * condition | sub) + (1 | matched_pair)", trials
    )
    adjusted_sensitivity[sample] = contrast(model, {"amount_c:conditionagency": 10})


# %% Table S6 — Robustness and sensitivity of agency effects
table_s6_rows = []
for sample, study in STUDY_NAMES.items():
    for check, benefits in [("Joint adjustment", adjusted_benefits[sample]),
                            ("Both starts 10–90", restricted_benefits[sample])]:
        for measure, result in benefits.items():
            table_s6_rows.append(dict(study=study, measure=measure, check=check, **result))
    for measure, adjusted in [("pearson_z", adjusted_coupling), ("slope", adjusted_sensitivity)]:
        table_s6_rows.append(dict(study=study, measure=measure, check="Mood adjustment", **adjusted[sample]))
        table_s6_rows.append(dict(study=study, measure=measure, check="Both starts 10–90",
                                  **restricted_responses[sample, measure]))

table_s6 = pd.DataFrame(table_s6_rows)
print("\nTable S6. Robustness and sensitivity of agency effects")
print(table_s6.to_string(index=False, float_format=lambda value: f"{value:.8g}"))


# %% Rank-based checks of coupling and sensitivity
for sample, responses in responses_by_study.items():
    print(f"\n{STUDY_NAMES[sample]} — paired rank-based checks")
    ranks = paired_values_by_condition(responses, "spearman_z")
    print("Fisher-z Spearman coupling", stats.ttest_rel(ranks.agency, ranks.no_agency))
    for measure in ["pearson_z", "slope"]:
        paired = paired_values_by_condition(responses, measure)
        print(f"{measure}, {len(paired)} participants", stats.wilcoxon(paired.agency - paired.no_agency))


# %% [markdown]
# ## Exploratory effects of major-event context
# The agency benefit model uses one row per matched pair.
# Coupling and sensitivity use one estimate per participant, condition and context.

# %% Context models and Type III tests
context_responses, context_models, context_anovas = {}, {}, {}
for sample, pairs in pairs_by_study.items():
    print(f"\n{STUDY_NAMES[sample]} — agency effects by major-event context")
    context_models[sample, "benefit"] = fit_model(
        "agency_benefit ~ trial_outcome * wheel_context + (1 | sub)", pairs
    )
    responses = participant_responses(pairs, by_context=True)
    responses["condition"] = pd.Categorical(responses.condition, categories=["no_agency", "agency"])
    responses["wheel_context"] = pd.Categorical(responses.wheel_context, categories=["loss", "win", "before_wheel"])
    context_responses[sample] = responses
    for measure in ["pearson_z", "slope"]:
        eligible = responses.dropna(subset=[measure])
        counts = eligible.groupby("wheel_context", observed=True)["sub"].nunique()
        print(f"{measure} participants by context", counts[CONTEXT_ORDER].to_dict())
        context_models[sample, measure] = fit_model(
            f"{measure} ~ condition * wheel_context + (1 | sub)", eligible
        )
    for measure in ["benefit", "pearson_z", "slope"]:
        tests = context_models[sample, measure].anova()
        context_anovas[sample, measure] = tests
        print(measure)
        print(tests[["NumDF", "DenomDF", "F-stat", "P-val"]].to_string(
            float_format=lambda value: f"{value:.9g}"
        ))


# %% Model estimates and follow-up contrasts for Figure S6B–C
# Compare the post-loss context with the initial and post-gain contexts.
context_estimates, context_contrasts = [], []
for sample in STUDY_NAMES:
    benefit = context_models[sample, "benefit"]
    coupling = context_models[sample, "pearson_z"]
    # The benefit model uses unchanged outcomes before either event as the reference.
    for context in CONTEXT_ORDER:
        for outcome in ["win", "loss"]:
            terms = ["(Intercept)", f"trial_outcome{outcome}"]
            if context != "before_wheel":
                terms += [f"wheel_context{context}", f"trial_outcome{outcome}:wheel_context{context}"]
            estimate = benefit.coefs.loc[terms, "Estimate"].sum()
            context_estimates.append(dict(study=sample, context=context, outcome=outcome, estimate=estimate))

    for reference in ["before_wheel", "win"]:
        # Each interaction coefficient is a change from the initial context.
        gap = {"trial_outcomewin:wheel_contextloss": 1, "trial_outcomeloss:wheel_contextloss": -1}
        if reference == "win":
            gap.update({"trial_outcomewin:wheel_contextwin": -1, "trial_outcomeloss:wheel_contextwin": 1})
        context_contrasts.append(dict(study=sample, measure="benefit", first="loss", second=reference,
                                      **contrast(benefit, gap)))
        # The coupling model uses post-loss as the reference. Reverse the sign for the paper.
        context_contrasts.append(dict(study=sample, measure="pearson_z", first="loss", second=reference,
                                      **contrast(coupling, {f"conditionagency:wheel_context{reference}": -1})))

context_estimates = pd.DataFrame(context_estimates)
context_contrasts = pd.DataFrame(context_contrasts)
print("\nEstimated agency benefit following ordinary gains and losses")
print(context_estimates.to_string(index=False))
print("\nChanges in the gain–loss difference and coupling difference, first context minus second")
print(context_contrasts.to_string(index=False, float_format=lambda value: f"{value:.8g}"))


# %% Figure S6 — Agency effects across major-event contexts
# A–B show participant means. C–D show within-participant differences, with medians in red.
# Brackets compare changes in the gain–loss gap (B) and coupling difference (C).
context_figure_labels = ['Before major\nevents', 'After major\nwin', 'After major\nloss']
context_figure_ylabels = [
    'Agency benefit\n(mood points)', 'Agency benefit\n(mood points)',
    'Agency − No agency\ncoupling (Fisher z)', 'Agency − No agency\nsensitivity\n(mood points per\ngame dollar)',
]
context_sig_fontsize = 26
context_trend_fontsize = 19
context_sig_linewidth = 1.5
fig, axes = plt.subplots(4, 2, figsize=(14, 18), sharey='row')
for column, sample in enumerate((1, 2)):
    data = pairs_by_study[sample]
    responses = context_responses[sample]
    overall = data.groupby(['sub', 'wheel_context'], observed=True).agency_benefit.mean().reset_index()
    by_outcome = data.groupby(['sub', 'wheel_context', 'trial_outcome'],
                              observed=True).agency_benefit.mean().reset_index()
    context_annotation_tops = {}
    for x, context in enumerate(CONTEXT_ORDER):
        # A: the red marker and error bars show the mean ±1 SEM across participants.
        values = overall.loc[overall.wheel_context.eq(context), 'agency_benefit'].dropna()
        axes[0, column].boxplot(
            [values], positions=[x], widths=.5, patch_artist=True, showfliers=False, manage_ticks=False,
            boxprops=dict(facecolor=to_rgba('#888888', .25), edgecolor='#404040', linewidth=2.4),
            medianprops=dict(color='#404040', linewidth=2.4), whiskerprops=dict(color='#404040', linewidth=2.4),
            capprops=dict(color='#404040', linewidth=2.4),
        )
        mean_key = axes[0, column].errorbar(x, values.mean(), yerr=values.sem(), fmt='o',
                                            color='#B22222', mfc='white', mec='#B22222', ms=5.5, mew=1.4,
                                            elinewidth=3.6, capsize=6, capthick=3.6, zorder=10, label='Mean ±1 SEM')
        # B: participant means within each ordinary outcome category.
        for offset, outcome in zip([-.25, 0, .25], OUTCOME_ORDER):
            mask = by_outcome.wheel_context.eq(context) & by_outcome.trial_outcome.eq(outcome)
            values = by_outcome.loc[mask, 'agency_benefit'].dropna()
            color = OUTCOME_COLORS[outcome]
            boxes = axes[1, column].boxplot(
                [values], positions=[x+offset], widths=.21, patch_artist=True, showfliers=False,
                manage_ticks=False, boxprops=dict(facecolor=to_rgba(color, .25), edgecolor=color, linewidth=2),
                medianprops=dict(color=color, linewidth=2), whiskerprops=dict(color=color, linewidth=2),
                capprops=dict(color=color, linewidth=2),
            )
            axes[1, column].errorbar(x+offset, values.mean(), yerr=values.sem(), fmt='o',
                                     color='#B22222', mfc='white', mec='#B22222', ms=5.5, mew=1.4,
                                     elinewidth=3.6, capsize=4, capthick=3.6, zorder=10)
            context_annotation_tops[(1, context)] = max(context_annotation_tops.get(
                (1, context), -np.inf), boxes['whiskers'][1].get_ydata().max(), values.mean()+values.sem())
        # C/D: difference first within each participant, then summarize across participants.
        for row, measure in [(2, "pearson_z"), (3, "slope")]:
            paired = paired_values_by_condition(responses.loc[responses.wheel_context.eq(context)], measure)
            differences = paired.agency-paired.no_agency
            axes[row, column].errorbar(x, differences.mean(), yerr=differences.sem(), fmt='o',
                                       color='#B22222', mfc='white', mec='#B22222', ms=5.5, mew=1.4,
                                       elinewidth=3.6, capsize=7, capthick=3.6, zorder=10)
            context_annotation_tops[(row, context)] = max(
                differences.mean()+differences.sem(), differences.median())
            median_key, = axes[row, column].plot([x-.13, x+.13], [differences.median()]*2,
                                                 color='#B22222', lw=3, solid_capstyle='butt', zorder=11, label='Median')
    axes[0, column].set_title(STUDY_NAMES[sample], fontsize=28, pad=14)
    for row in range(4):
        ax = axes[row, column]
        ax.axhline(0, color='gray', ls='--', lw=1.3, alpha=.65, zorder=0)
        ax.set(xlim=(-.6, 2.6), xticks=range(3), xticklabels=context_figure_labels)
        ax.set_ylabel(context_figure_ylabels[row] if column == 0 else '', fontsize=20, labelpad=12)
        ax.tick_params(axis='x', labelsize=17)
        ax.tick_params(axis='y', labelsize=18)
        ax.grid(axis='x', visible=False)
        ax.grid(axis='y', color='#cccccc', alpha=.35, linewidth=.8)
        ax.set_axisbelow(True)
        ax.margins(y=.15)
        if column == 0:
            ax.text(-.20, 1.04, 'ABCD'[row], transform=ax.transAxes, ha='left', va='bottom',
                    fontsize=28, fontweight='bold')
    # Show follow-ups below .10 only when the corresponding interaction is significant.
    for row, measure, term in [(1, "benefit", "trial_outcome:wheel_context"),
                               (2, "pearson_z", "condition:wheel_context")]:
        ax = axes[row, column]
        low, high = ax.get_ylim()
        span = high - low
        highest = high
        interaction_p = context_anovas[sample, measure].loc[term, "P-val"]
        comparisons = context_contrasts.loc[
            context_contrasts.study.eq(sample) & context_contrasts.measure.eq(measure)
            & context_contrasts.p.lt(.10)
        ]
        if interaction_p < .05 and not comparisons.empty:
            if row == 1:
                # Draw the shorter gain–loss comparison closest to the boxes.
                comparisons = comparisons.iloc[::-1]
                gap_y = max(context_annotation_tops[(row, c)] for c in CONTEXT_ORDER)+.02*span
                for context in set(comparisons['first']).union(comparisons['second']):
                    x = CONTEXT_ORDER.index(context)
                    ax.plot([x-.25, x-.25, x, x], [gap_y-.02*span, gap_y, gap_y, gap_y-.02*span],
                            color='black', lw=context_sig_linewidth, solid_capstyle='butt', zorder=12)
            for level, comparison in enumerate(comparisons.itertuples()):
                symbol = significance_label(comparison.p, show_trend=True)
                x1, x2 = sorted([CONTEXT_ORDER.index(comparison.first),
                                CONTEXT_ORDER.index(comparison.second)])
                if row == 1:
                    x1, x2 = x1-.125, x2-.125  # Center each bracket on the gain and loss boxes.
                    y = gap_y+(.08+.14*level)*span
                    ax.plot([x1, x1, x2, x2], [gap_y, y, y, gap_y], color='black',
                            lw=context_sig_linewidth, solid_capstyle='butt', zorder=12)
                else:
                    y = max(context_annotation_tops[(row, c)] for c in CONTEXT_ORDER)+(.035+.14*level)*span
                    ax.plot([x1, x2], [y, y], color='black', lw=context_sig_linewidth,
                            solid_capstyle='butt', zorder=12)
                ax.annotate(symbol, xy=((x1+x2)/2, y), xytext=(0, -6 if '*' in symbol else 2),
                            textcoords='offset points', ha='center', va='bottom',
                            fontsize=context_trend_fontsize if symbol == '#' else context_sig_fontsize,
                            fontweight='bold', color='black', zorder=13)
                highest = max(highest, y+.13*span)
        ax.set_ylim(low, highest)
    axes[3, column].set_xlabel('Major-event context', fontsize=21, labelpad=12)
axes[0, 1].legend(handles=[mean_key], loc='upper right', fontsize=15, frameon=True,
                  facecolor='white', edgecolor='#cccccc', framealpha=.95, borderpad=.6)
outcome_handles = [Patch(facecolor=to_rgba(OUTCOME_COLORS[o], .25), edgecolor=OUTCOME_COLORS[o],
                         linewidth=2, label=label) for o, label in zip(OUTCOME_ORDER, ['Net gain', 'Net loss', 'Unchanged'])]
axes[1, 0].legend(handles=outcome_handles, loc='upper right', fontsize=14, ncol=3,
                  frameon=True, facecolor='white', edgecolor='#cccccc', framealpha=.95, borderpad=.6,
                  columnspacing=.8, handlelength=1.2)
axes[2, 0].legend(handles=[mean_key, median_key], loc='upper right', fontsize=15, frameon=True,
                  facecolor='white', edgecolor='#cccccc', framealpha=.95, borderpad=.6)
fig.align_ylabels(axes[:, 0])
fig.subplots_adjust(left=.15, right=.985, top=.95, bottom=.09, hspace=.37, wspace=.06)
plt.show()
