Repository for the paper:
# Recent major events and agency shape how experience influences mood

This repository contains the data and analysis code for the discovery study (*n* = 103) and the preregistered replication study (*n* = 500).

[Study preregistration](https://aspredicted.org/7hs6mj.pdf) · [Task demo](https://ranigera.github.io/MOCO_TASK_DEMO/)

## Data and analyses

The [data files](parsed_data/) are labeled `_sample1` for the discovery study and `_sample2` for the replication study.

The main scripts are:
- [00 – Participant inclusion and demographics](00-task_inclusion_and_demographics_summary.py)
- [01 – Learning and task engagement](01-learning_and_engagement.py)
- [02 – Effects of major events on mood dynamics](02-major_event_effects_on_mood.py)
- [03 – Mood recovery](03-mood_recovery.py)
- [04 – Effects of agency on mood](04-agency_effects_on_mood.py)

Each script can be run independently, either in full or one section at a time. Script `00` prompts you to choose a sample. Scripts `01`–`04` analyze both samples.

For mood recovery, we also provide the [saved model fits](mood_recovery_cache/) and scripts for [group](mood_recovery_helpers/run_recovery_group_cv.py) and [leave-one-participant-out](mood_recovery_helpers/run_recovery_participant_cv.py) cross-validation.

## Software and dependencies

We ran the analyses on macOS using **Python 3.11.3** and **R 4.3.2**. The Python scripts call R to fit mixed-effects models.

[requirements.txt](requirements.txt) lists the Python package versions we used. After first installing R, you can install these Python packages with `pip install -r requirements.txt`.

The R packages we used were `Matrix` (1.6-3), `nlme` (3.1-163), `lme4` (1.1-35.1), `lmerTest` (3.1-3) and `emmeans` (1.10.0).
