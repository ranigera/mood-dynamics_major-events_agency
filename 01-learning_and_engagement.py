# %% [markdown]
# # Learning and task performance in both studies
# Reproduces Fig. S1 and the descriptive learning results in the manuscript.

# %% Load the figure inputs and apply the saved task exclusions
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
data_dir = ROOT / "parsed_data"
gamble_only_data_by_sample = {}
prob_recog_df_by_sample = {}

for sample in (1, 2):
    inclusion = pd.read_csv(data_dir / f"subject_exclusion_summary_sample{sample}.csv")
    excluded = inclusion.loc[inclusion["task_level_excluded"], "sub"]

    probability_data = pd.read_csv(
        data_dir / f"prob_recog_df_sample{sample}.csv", float_precision="round_trip"
    )
    prob_recog_df_by_sample[sample] = probability_data.loc[
        ~probability_data["sub"].isin(excluded)
    ].reset_index(drop=True)

    task_data = pd.read_csv(
        data_dir / f"main_data_df_sample{sample}.csv", float_precision="round_trip"
    )
    active_trials = task_data.loc[
        task_data["blockType"].eq("gambles_only") & ~task_data["sub"].isin(excluded)
    ].reset_index(drop=True)
    active_trials["gamble_only_trialNum"] = (
        active_trials.groupby(["sub", "phase"]).cumcount() + 1
    )
    # Unavailable machines have missing press counts for that trial.
    for probability in (0.2, 0.4, 0.6, 0.8):
        press_col = f"presses_on_{int(probability * 100)}"
        active_trials[press_col] = np.where(
            active_trials["bandit_left_winProb"].eq(probability),
            active_trials["left_bandit_presses"],
            np.where(
                active_trials["bandit_right_winProb"].eq(probability),
                active_trials["right_bandit_presses"],
                np.nan,
            ),
        )
    gamble_only_data_by_sample[sample] = active_trials

# %% Figure S1 — probability ratings, presses, and net earnings
sns.set_style("whitegrid")
sns.set_context("notebook", rc={"lines.linewidth": 3}, font_scale=1.8)

learning_fig, learning_axes = plt.subplots(
    3, 2, figsize=(12, 15.8), sharey="row",
    gridspec_kw={"height_ratios": [1, 0.92, 0.92]},
)
study_titles = {1: "Discovery Study", 2: "Replication Study"}
learning_phase_palette = {1: "blue", 2: "red", 3: "green"}
learning_probability_palette = sns.color_palette("deep", 4)
press_columns = ["presses_on_20", "presses_on_40", "presses_on_60", "presses_on_80"]

for column, sample in enumerate([1, 2]):
    # Top row: end-of-phase probability ratings averaged within participant.
    ax = learning_axes[0, column]
    probability_data = prob_recog_df_by_sample[sample].copy()
    probability_data["prob_rating"] = pd.to_numeric(
        probability_data["prob_rating"], errors="raise"
    )
    avg_prob_ratings = (
        probability_data.groupby(["sub", "actual_prob"], observed=True)["prob_rating"]
        .mean()
        .reset_index()
    )
    avg_prob_ratings["prob_rating"] = avg_prob_ratings["prob_rating"] / 100
    ax.set_title(study_titles[sample], fontsize=28, pad=24)
    sns.boxplot(
        data=avg_prob_ratings,
        x="actual_prob",
        y="prob_rating",
        color="lightblue",
        width=0.6,
        linewidth=3,
        boxprops={"linewidth": 3},
        medianprops={"linewidth": 3.2},
        whiskerprops={"linewidth": 3},
        capprops={"linewidth": 3},
        showfliers=False,
        ax=ax,
    )
    sns.stripplot(
        data=avg_prob_ratings,
        x="actual_prob",
        y="prob_rating",
        color="black",
        alpha=0.25,
        size=4,
        jitter=0.2,
        ax=ax,
    )
    means = avg_prob_ratings.groupby("actual_prob", observed=True)["prob_rating"].mean()
    ax.scatter(
        range(len(means)),
        means.values,
        marker="D",
        s=120,
        color="darkred",
        edgecolors="white",
        linewidth=2,
        zorder=10,
        label="Mean",
    )
    ax.set_xlabel("Actual Probability", fontsize=21)
    ax.set_ylabel("Probability Rating", fontsize=21)
    if column == 0:
        ax.legend(fontsize=18, loc="upper left")

    # Smooth active trials within each participant and phase.
    behavior_data = gamble_only_data_by_sample[sample][
        ["sub", "phase", "lastWheelType", "gamble_only_trialNum", "net_gold_change"]
        + press_columns
    ].copy()
    for press_col in press_columns:
        behavior_data[f"smoothed_{press_col}"] = behavior_data.groupby(
            ["sub", "phase"], observed=True
        )[press_col].transform(lambda x: x.rolling(window=5, min_periods=1).mean())
    behavior_data["smoothed_net_gold_change"] = behavior_data.groupby(
        ["sub", "phase", "lastWheelType"], observed=True
    )["net_gold_change"].transform(lambda x: x.rolling(window=5, min_periods=5).mean())

    # Middle row: participant means across phases, then group mean and SEM.
    ax = learning_axes[1, column]
    subject_means = (
        behavior_data.groupby(["sub", "gamble_only_trialNum"], observed=True)[
            [f"smoothed_{press_col}" for press_col in press_columns]
        ]
        .mean()
        .reset_index()
    )
    for press_col, label, color in zip(
        press_columns, ["0.2", "0.4", "0.6", "0.8"], learning_probability_palette
    ):
        sns.lineplot(
            data=subject_means,
            x="gamble_only_trialNum",
            y=f"smoothed_{press_col}",
            errorbar="se",
            linewidth=3,
            label=label if column == 1 else None,
            color=color,
            ax=ax,
        )
    ax.set_xlabel("Trial (regular trials)", fontsize=21)
    ax.set_ylabel("Number of presses", fontsize=21)
    if column == 1:
        ax.legend(
            title="Win probability",
            fontsize=18,
            title_fontsize=18,
            ncol=2,
            loc="upper right",
            bbox_to_anchor=(0.98, 0.88),
        )

    # Bottom row: net earnings from regular active trials, separated by phase.
    ax = learning_axes[2, column]
    sns.lineplot(
        data=behavior_data,
        x="gamble_only_trialNum",
        y="smoothed_net_gold_change",
        hue="phase",
        hue_order=[1, 2, 3],
        palette=learning_phase_palette,
        errorbar="se",
        linewidth=3,
        legend=column == 0,
        ax=ax,
    )
    ax.set_xlabel("Trial (regular trials)", fontsize=21)
    ax.set_ylabel("Earnings (game $)", fontsize=21)
    if column == 0:
        ax.legend(title="Phase", fontsize=18, title_fontsize=18, loc="lower right")

for ax in learning_axes.flat:
    ax.tick_params(axis="both", labelsize=18)

learning_fig.tight_layout(h_pad=1.1, w_pad=1.5)
for row, panel_label in enumerate("ABC"):
    row_position = learning_axes[row, 0].get_position()
    learning_fig.text(
        0.012, row_position.y1 + 0.006, panel_label,
        fontsize=30, fontweight="bold", ha="left", va="bottom",
    )
plt.show()
