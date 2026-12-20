"""Prepare mood reports, ordinary outcome intervals and consecutive ratings for both studies."""

import numpy as np
import pandas as pd


def monetary_change_at_reports(task):
    """Assign each mood report the net outcome since the preceding report."""
    changes = np.full(len(task), np.nan)
    for _, subject in task.groupby("sub", sort=False):
        total = np.nan
        for event in subject.itertuples():
            if event.blockType == "mood_report":
                changes[event.Index] = total
                total = 0.0
            else:
                if np.isnan(total):
                    total = 0.0
                if pd.notna(event.net_gold_change):
                    total += event.net_gold_change
    # Round interval totals to game cents so equal earnings tie in rank tests.
    return np.round(changes, 2)


def load_major_event_data(data_dir, contexts, context_keys):
    """Return mood reports, ordinary intervals and adjacent rating pairs by study."""
    task_columns = [
        "sub", "phase", "trial", "blockType", "mood_type", "lastWheelType",
        "mood_rating", "mood_rating_change", "net_gold_change", "end_of_trial_gold",
    ]
    reports_by_study = {}
    intervals_by_study = {}
    pairs_by_study = {}

    for study in (1, 2):
        inclusion = pd.read_csv(data_dir / f"subject_exclusion_summary_sample{study}.csv")
        included = inclusion.loc[inclusion["valid_subject"], "sub"]
        task = pd.read_csv(
            data_dir / f"main_data_df_sample{study}.csv", usecols=task_columns, float_precision="round_trip"
        )
        task = task.loc[task["sub"].isin(included)].reset_index(drop=True)
        task["current_gold"] = task.groupby("sub")["end_of_trial_gold"].ffill()
        task["money_change"] = monetary_change_at_reports(task)

        reports = task.loc[task["blockType"].eq("mood_report")].copy()
        reports["mood_report_number"] = reports.groupby("sub").cumcount()
        # Count actual trials independently of earnings. Played trials can sum to zero.
        machine_trial = task["blockType"].isin(["gambles_only", "yoked"])
        trial_count = machine_trial.groupby(task["sub"]).cumsum()
        reports["machine_trials"] = trial_count.loc[reports.index].groupby(reports["sub"]).diff()
        first_wheel = (
            reports.loc[reports["mood_type"].eq("post_wheel") & reports["phase"].eq(1)]
            .set_index("sub")["lastWheelType"]
        )
        reports["first_wheel_type"] = reports["sub"].map(first_wheel)
        reports_by_study[study] = reports

        # Exclude intervals between opening baseline ratings.
        intervals = reports.loc[
            reports["lastWheelType"].isin(contexts) & reports["money_change"].between(-6, 6)
        ].rename(columns={"lastWheelType": "wheel_type", "mood_rating_change": "mood_change"})
        intervals = intervals.dropna(subset=["mood_rating", "money_change", "mood_change"])
        intervals = intervals.sort_values(["sub", "phase", "trial"], kind="stable")
        intervals["starting_mood"] = intervals["mood_rating"] - intervals["mood_change"]

        ordered = reports.sort_values(["sub", "phase", "trial", "mood_report_number"], kind="stable")
        ordered = ordered.assign(
            report_index=ordered.groupby("sub").cumcount(),
            wheel_type=ordered["lastWheelType"],
        )
        pre_task = ordered["phase"].eq(1) & ordered["trial"].eq(1)
        ordered.loc[pre_task, "wheel_type"] = "baseline"
        ordinary = ordered.loc[
            ordered["mood_type"].eq("post_gamble") & ordered["wheel_type"].isin(contexts)
        ].copy()
        first_interval = ordinary.groupby(["sub", "phase"], observed=True).head(1)[
            ["sub", "phase", "trial"]
        ].assign(first_task_interval=True)
        intervals = intervals.merge(first_interval, on=["sub", "phase", "trial"],
                                    how="left", validate="many_to_one")
        intervals["first_task_interval"] = intervals["first_task_interval"].eq(True)

        # Verify each phase starts at baseline or the immediate post-wheel rating.
        baseline = ordered.loc[pre_task].groupby("sub").tail(1).assign(wheel_type="before_wheel")
        after_wheel = ordered.loc[ordered["mood_type"].eq("post_wheel")].copy()
        after_wheel["phase"] += 1
        phase_entries = pd.concat([baseline, after_wheel], ignore_index=True)[
            context_keys + ["mood_rating"]
        ].rename(columns={"mood_rating": "entry_mood"})
        first = intervals.loc[intervals["first_task_interval"]].merge(
            phase_entries, on=context_keys, validate="one_to_one"
        )
        assert len(first) == len(phase_entries) == 3 * len(included)
        assert np.allclose(first["starting_mood"], first["entry_mood"], atol=1e-7)
        intervals_by_study[study] = intervals

        groups = ordinary.groupby(context_keys, observed=True, sort=False)
        ordinary["previous_mood"] = groups["mood_rating"].shift()
        ordinary["previous_report_index"] = groups["report_index"].shift()
        pairs = ordinary.dropna(subset=["mood_rating", "previous_mood"]).copy()
        pairs["originally_adjacent"] = pairs["report_index"].sub(pairs["previous_report_index"]).eq(1)
        assert pairs["originally_adjacent"].all()
        pairs["abs_mood_change"] = pairs["mood_rating"].sub(pairs["previous_mood"]).abs()
        pairs_by_study[study] = pairs

    return reports_by_study, intervals_by_study, pairs_by_study


def trial_interval_variants(intervals):
    """Exclude trial-free intervals, using either starting rating for the first played interval."""
    empty = intervals["machine_trials"].eq(0)
    # Each exception starts at the verified post-wheel rating and ends at a pretrial rating.
    valid = intervals["first_task_interval"] & intervals["phase"].gt(1) & intervals["money_change"].eq(0)
    if not valid[empty].all() or not intervals.loc[~empty, "machine_trials"].gt(0).all():
        raise ValueError("Unexpected interval without a slot-machine trial.")

    previous = intervals.groupby(["sub", "phase"])[
        ["machine_trials", "mood_report_number", "starting_mood"]
    ].shift()
    follows_empty = previous["machine_trials"].eq(0)
    adjacent = intervals["mood_report_number"].eq(previous["mood_report_number"] + 1)
    if follows_empty.sum() != empty.sum() or not adjacent[follows_empty].all():
        raise ValueError("Expected a consecutive rating in the same phase after each pretrial rating.")

    # Keep the original pretrial-to-posttrial change. The earliest-interval check
    # must now omit the first interval containing play in each post-wheel phase.
    pretrial = intervals.loc[~empty].copy()
    pretrial["first_task_interval"] = ~pretrial.duplicated(["sub", "phase"])

    # Alternatively span both mood changes, keeping the same trial earnings.
    # Ratings and changes were recorded to one decimal place.
    post_wheel = pretrial.copy()
    idx = intervals.index[follows_empty]
    start = previous.loc[idx, "starting_mood"].round(1)
    post_wheel.loc[idx, "starting_mood"] = start
    post_wheel.loc[idx, "mood_change"] = (post_wheel.loc[idx, "mood_rating"] - start).round(1)
    return {"Pretrial": pretrial, "Post-wheel": post_wheel}
