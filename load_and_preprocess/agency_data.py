"""Load and verify matched active and no-agency trials for the agency analyses."""
from pathlib import Path

import numpy as np
import pandas as pd


def load_agency_pairs(data_dir):
    """Return one row per matched pair, ordered by the original active trial."""
    data_dir = Path(data_dir)
    pairs_by_study = {}
    for study in (1, 2):
        inclusion = pd.read_csv(
            data_dir / f"subject_exclusion_summary_sample{study}.csv",
            usecols=["sub", "valid_subject"],
        )
        included = inclusion.loc[inclusion.valid_subject, "sub"]
        source = pd.read_csv(data_dir / f"yoke_yoked_df_sample{study}.csv", float_precision="round_trip")
        source = source.loc[source["sub"].isin(included)].copy()

        # Every included participant has 36 distinct pairs within the same phase.
        assert set(source["sub"]) == set(included)
        assert source.groupby("sub").size().eq(36).all()
        assert not source.duplicated(["sub", "phase", "trial"]).any()
        assert not source.duplicated(["sub", "origTrial_phase", "origTrial_trial"]).any()
        assert source.phase.eq(source.origTrial_phase).all()
        assert source.lastWheelType.eq(source.origTrial_lastWheelType).all()
        assert source.trial.gt(source.origTrial_trial).all()
        assert np.allclose(source.net_gold_change, source.origTrial_net_gold_change, atol=1e-8, rtol=0)

        source = source.sort_values(["sub", "phase", "origTrial_trial"])
        pairs = pd.DataFrame({
            "sub": source["sub"].astype(str),
            "wheel_context": source.lastWheelType.replace({"baseline": "before_wheel"}),
            "net_outcome": source.net_gold_change.round(4),
            "agency_mood_change": source.post_origTrial_mood_rating_change,
            "replay_mood_change": source.yoked_mood_rating_change,
            # Within-phase position counts slot-machine trials only.
            "active_task_trial": source.origTrial_gambleTrial,
            "replay_task_trial": source.gambleTrial,
        })
        pairs["starting_mood_agency"] = source.post_origTrial_mood_rating - pairs.agency_mood_change
        pairs["starting_mood_replay"] = source.post_yoked_mood_rating - pairs.replay_mood_change
        pairs["agency_benefit"] = (pairs.agency_mood_change - pairs.replay_mood_change).round(4)
        pairs["trial_outcome"] = pd.Categorical(
            np.select([pairs.net_outcome > 0, pairs.net_outcome < 0], ["win", "loss"], "unchanged"),
            categories=["unchanged", "loss", "win"],
        )
        assert pairs.notna().all().all()
        assert pairs.wheel_context.isin(["before_wheel", "win", "loss"]).all()
        assert pairs.active_task_trial.between(1, 48).all() and pairs.replay_task_trial.between(1, 48).all()
        pairs_by_study[study] = pairs.reset_index(drop=True)
    return pairs_by_study
