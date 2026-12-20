# %% Choose the sample and whether to save the results

# Enter 1 or 2 to choose the sample to process.
sample_number = input("Which sample should be processed? Enter 1 or 2: ").strip()
while sample_number not in ("1", "2"):
    sample_number = input("Please enter 1 for Sample 1 or 2 for Sample 2: ").strip()
SAMPLE = int(sample_number)
SAVE_REPORTS = True  # Set to False to inspect results without saving.

# %% Imports and data location
import json
import math
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DATA_DIR = ROOT / "parsed_data"

# %% Load the behavioral data used to calculate exclusions

columns = [
    "sub",
    "phase",
    "trial",
    "blockType",
    "surveyTrial",
    "mood_rating",
    "end_of_trial_gold",
    "net_gold_change",
]
data = pd.read_csv(
    DATA_DIR / f"main_data_df_sample{SAMPLE}.csv",
    usecols=columns,
    float_precision="round_trip",
)

participant_ids = sorted(data["sub"].dropna().unique())
number_completed = len(participant_ids)
print(f"Sample {SAMPLE}: {number_completed} participants in the parsed table")

# %% Check that the parsed task data are complete

# Stop on missing task data; these checks do not exclude participants.
if data.empty or data[["sub", "phase", "trial"]].isna().any().any():
    raise ValueError("Empty task data or missing subject/phase/trial identifiers")

for sub, subject_data in data.groupby("sub"):
    if set(subject_data["phase"]) != {1, 2, 3}:
        raise ValueError(f"Participant {sub} does not have all three phases")

for block, expected_count in [("gambles_only", 36), ("yoked", 12)]:
    trials = data.loc[data["blockType"] == block]
    trial_counts = trials.groupby(["sub", "phase"]).size()
    if (
        len(trial_counts) != number_completed * 3
        or not trial_counts.eq(expected_count).all()
    ):
        raise ValueError(f"Incomplete {block} trials; inspect trial_counts")
    if not trials["net_gold_change"].map(math.isfinite).all():
        raise ValueError(f"Missing/nonfinite {block} outcomes")

wheel_counts = data.loc[data["blockType"] == "wheel"].groupby("sub").size()
if len(wheel_counts) != number_completed or not wheel_counts.eq(2).all():
    raise ValueError("Incomplete wheel data; inspect wheel_counts")
all_mood = data.loc[data["blockType"] == "mood_report"].copy()
if not all_mood["mood_rating"].map(math.isfinite).all():
    raise ValueError("Missing/nonfinite mood ratings")
print("All participants passed the task-data completeness checks")

# %% Select the ratings used by the task's mood-SD calculation

mood = all_mood.loc[
    all_mood["surveyTrial"].notna() & all_mood["surveyTrial"].ne(0)
].copy()

# %% Calculate mood SD separately for each participant and phase

# Calculate population SD per phase, keeping decimals.
sd_records = []
for (sub, phase), phase_mood in mood.groupby(["sub", "phase"]):
    ratings = phase_mood["mood_rating"].to_numpy()
    phase_sd = float(np.std(ratings, ddof=0))
    sd_records.append({"sub": sub, "phase": phase, "mood_sd": phase_sd})

sd = pd.DataFrame(sd_records).pivot(index="sub", columns="phase", values="mood_sd")
if set(sd.columns) != {1, 2, 3} or sd.isna().any().any() or len(sd) != number_completed:
    raise ValueError("Missing phase SD inputs")
print(sd.head())

# %% Load the final cash bonus and the final game balance

screen = pd.read_csv(
    DATA_DIR / f"summary_screen_data_df_sample{SAMPLE}.csv",
    usecols=["sub", "moneyWonGold"],
    float_precision="round_trip",
)
if (
    screen["sub"].duplicated().any()
    or not screen["moneyWonGold"].map(math.isfinite).all()
):
    raise ValueError("Duplicate or invalid summary-screen bonuses")
screen_bonus = screen.set_index("sub")["moneyWonGold"].to_dict()

ending = (
    data.loc[data["end_of_trial_gold"].notna()]
    .sort_values(["sub", "phase", "trial"])
    .groupby("sub")["end_of_trial_gold"]
    .last()
)
if set(ending.index) != set(sd.index):
    raise ValueError("Missing final game balance")

# %% Convert game money to dollars and verify the summary-screen bonus
bonus_records = []
for sub in participant_ids:
    game_balance = ending.loc[sub]
    if not math.isfinite(game_balance):
        raise ValueError(f"Nonfinite final game balance: {sub}")

    # Apply the task payment formula: divide by 3, cap at $20, round to cents.
    dollars = Decimal(str(game_balance)) / Decimal("3")
    dollars = min(Decimal("20"), max(Decimal("0"), dollars))
    converted_bonus = float(dollars.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))

    bonus = screen_bonus.get(sub, converted_bonus)
    if bonus != converted_bonus:
        raise ValueError(f"Summary bonus differs from converted final balance: {sub}")
    bonus_source = (
        "summary_screen" if sub in screen_bonus else "final_game_balance_conversion"
    )
    bonus_records.append(
        {"sub": sub, "final_cash_bonus_usd": bonus, "bonus_source": bonus_source}
    )

# %% Assemble one row per participant with all exclusion inputs
inclusion = pd.DataFrame(bonus_records).set_index("sub").join(sd)
inclusion = inclusion.rename(
    columns={1: "mood_sd_phase_1", 2: "mood_sd_phase_2", 3: "mood_sd_phase_3"}
).reset_index()
inclusion["sub"] = inclusion["sub"].astype(int)
inclusion.insert(0, "sample", SAMPLE)

# %% Apply the two task exclusion criteria

# Exclude if the real-dollar bonus is below $2.
inclusion["excluded_bonus"] = inclusion["final_cash_bonus_usd"] < 2

# Exclude if SD is below 2 in phase 1 and at least one other phase.
inclusion["excluded_mood_variability"] = (inclusion["mood_sd_phase_1"] < 2) & (
    (inclusion["mood_sd_phase_2"] < 2) | (inclusion["mood_sd_phase_3"] < 2)
)

inclusion["task_level_excluded"] = (
    inclusion["excluded_bonus"] | inclusion["excluded_mood_variability"]
)
inclusion["valid_subject"] = ~inclusion["task_level_excluded"]

# %% Add readable reasons and expose the included/excluded participant lists

inclusion["task_exclusion_reasons"] = ""
inclusion.loc[inclusion["excluded_bonus"], "task_exclusion_reasons"] = (
    "final_cash_bonus_below_2"
)
for row_index in inclusion.index[inclusion["excluded_mood_variability"]]:
    previous_reason = inclusion.at[row_index, "task_exclusion_reasons"]
    separator = ";" if previous_reason else ""
    inclusion.at[row_index, "task_exclusion_reasons"] = (
        previous_reason + separator + "mood_sd_below_2_phase1_and_another_phase"
    )
Included_subs = inclusion.loc[inclusion["valid_subject"], "sub"].tolist()
Excluded_subs = inclusion.loc[inclusion["task_level_excluded"], "sub"].tolist()

# %% Count exclusions, their overlap, and the final included sample
bonus_count = int(inclusion["excluded_bonus"].sum())
mood_count = int(inclusion["excluded_mood_variability"].sum())
both_count = int(
    (inclusion["excluded_bonus"] & inclusion["excluded_mood_variability"]).sum()
)
excluded_count = len(Excluded_subs)
counts = {
    "completed_with_complete_task_data": len(inclusion),
    "excluded_bonus": bonus_count,
    "excluded_mood_variability": mood_count,
    "excluded_both": both_count,
    "excluded_bonus_only": bonus_count - both_count,
    "excluded_mood_only": mood_count - both_count,
    "excluded_total": excluded_count,
    "included": len(Included_subs),
}

print(f"\nSample {SAMPLE}: participant exclusions")
print(
    f"Completed with complete task data: {counts['completed_with_complete_task_data']}"
)
print(f"Bonus below $2 (including both rules): {counts['excluded_bonus']}")
print(
    f"Low mood variability (including both rules): {counts['excluded_mood_variability']}"
)
print(f"Bonus below $2 only: {counts['excluded_bonus_only']}")
print(f"Low mood variability only: {counts['excluded_mood_only']}")
print(f"Both rules: {counts['excluded_both']}")
print(f"Total excluded (counting each participant once): {counts['excluded_total']}")
print(f"Included: {counts['included']}")

# %% Demographics of included participants
# Unpack the saved responses, e.g. {"Q0": "28"} becomes "28".
demographics = pd.read_csv(
    DATA_DIR / f"demographics_sample{SAMPLE}.csv", usecols=["sub", "age", "gender"]
)
if demographics["sub"].isna().any() or demographics["sub"].duplicated().any():
    raise ValueError("Missing or duplicate participant IDs in demographics")
for column in ["age", "gender"]:
    for row_index in demographics.index[demographics[column].notna()]:
        response = json.loads(demographics.at[row_index, column])["Q0"]
        demographics.at[row_index, column] = str(response).strip()
    demographics[column] = demographics[column].replace("", pd.NA)

# Keep only participants who passed the task exclusion rules.
included_demographics = demographics.loc[demographics["sub"].isin(Included_subs)].copy()
missing_demographic_ids = sorted(set(Included_subs) - set(included_demographics["sub"]))
if missing_demographic_ids:
    raise ValueError(
        f"Missing demographic rows for included participants: {missing_demographic_ids}"
    )
included_demographics["age"] = pd.to_numeric(
    included_demographics["age"], errors="raise"
)
ages = included_demographics["age"].dropna().to_numpy(dtype=float)
if len(ages) < 2 or not np.isfinite(ages).all():
    raise ValueError("At least two finite ages are needed to report age mean and SD")

# Age SD summarizes differences across participants (sample SD, N-1).
age_mean = float(np.mean(ages))
age_sd = float(np.std(ages, ddof=1))
age_min = float(np.min(ages))
age_max = float(np.max(ages))
gender_counts = included_demographics["gender"].value_counts().sort_index().to_dict()
missing_demographics = included_demographics[["age", "gender"]].isna().sum().to_dict()
demographics_summary = {
    "included_participants": len(included_demographics),
    "age_n": len(ages),
    "age_mean": age_mean,
    "age_sd": age_sd,
    "age_sd_ddof": 1,
    "age_min": age_min,
    "age_max": age_max,
    "gender_counts": gender_counts,
    "missing_responses": missing_demographics,
}

print(
    f"\nSample {SAMPLE}: demographics after exclusions (N = {len(included_demographics)})"
)
print(
    f"Age: {age_mean:.2f} ± {age_sd:.2f} years (mean ± SD; range {age_min:g}–{age_max:g}; n = {len(ages)})"
)
print("Gender:")
for category, number in gender_counts.items():
    print(f"  {category}: {number} ({100 * number / len(included_demographics):.1f}%)")
print(
    f"Missing responses: age = {missing_demographics['age']}, gender = {missing_demographics['gender']}"
)

excluded_participants = inclusion.loc[inclusion["task_level_excluded"]].copy()
print(excluded_participants.to_string(index=False))

# %% Save exclusion decisions, counts and demographics summary

if SAVE_REPORTS:
    inclusion.to_csv(
        DATA_DIR / f"subject_exclusion_summary_sample{SAMPLE}.csv", index=False
    )
    counts_path = DATA_DIR / f"task_inclusion_counts_sample{SAMPLE}.json"
    saved_counts = {f"sample{SAMPLE}": {**counts, "demographics": demographics_summary}}
    counts_path.write_text(json.dumps(saved_counts, indent=2) + "\n")
    print(f"Saved Sample {SAMPLE} inclusion report and counts to {DATA_DIR}")

# %%
