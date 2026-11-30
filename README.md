# Estimating emotional effort with a single worker check-in

How much does one answer from a call agent tell us about the effort they will report later in the same conversation? This analysis uses EmoWork to compare information a system could collect from sensors, from an earlier call, or from one brief check-in during the current call.

The target is the worker's own rating of the effort it took to hold back emotion, on a 1–20 scale. The original researchers collected ratings during replay. Here, an early replay rating stands in for an answer the worker might give. Whether the same question works during a live call remains open.

## Findings

Each comparison holds the scoring windows fixed across methods. Mean absolute error (MAE) measures the distance from the reported rating in scale points, averaged within each worker and then across workers. Lower is better.

| Question | Comparison | Worker-average MAE |
|---|---|---:|
| Which call should an exact rating describe? | Timing alone / previous call / current call | 5.22 / 4.30 / **2.93** |
| How much precision does the answer need? | Timing alone / context-relative yes or no / exact score | 4.79 / **3.62** / 3.19 |
| What should the question ask? | Yes or no about stress / about effort to hold back emotion | 4.36 / **3.48** |

The first row covers 534 later windows from the second difficult call. The other two cover 1,063 windows across both difficult calls. All three use 31 workers, an early window centered at 55 seconds, and scoring windows centered at 65 seconds or later. In the precision experiment, two possible answers recovered about 73% of the error reduction obtained with the exact score. In the wording experiment, asking about effort lowered error for 20 of 31 workers. The estimated advantage was 0.88 points (paired worker bootstrap interval 0.22–1.56). When scoring started at 125 seconds, that interval included zero. The wording comparison learns its correction from later training ratings, which accounts for the different binary scores in rows two and three.

[Across-call results](results/transfer_metrics.csv) · [Response precision](results/feedback_precision.csv) · [Question comparison](results/rating_specificity.csv) · [Paired intervals](results/rating_specificity_intervals.csv)

![Comparison of simulated feedback formats](figures/response_precision.png)

## How the check-in works

1. Set one worker aside. Fit a ridge regression on the other workers to estimate the usual rating at each point in a call from elapsed time, call position and sequence.
2. At the early window, set the cutoff to the baseline prediction plus the median early prediction error from training calls. Each of those training errors is calculated with its group held out.
3. Use the replay rating to simulate which side of the cutoff the worker would choose. For that group of answers, take the typical early prediction error learned from training calls.
4. Add that correction to later baseline predictions for the held-out worker and keep estimates between 1 and 20. Repeat until every worker has served as the test case.

The scripts also compare fixed and adaptive timing, one and two ratings, three- and five-category responses, feedback from another worker, noisy answers, and transfer to held-out customer actors. The passive experiments include voice, peripheral physiology, EEG, facial features and motion. Some passive baselines use whole-call summaries available only offline.

## Reproduce the experiments

Obtain authorized access to the [EmoWork data release](https://zenodo.org/records/17513978). The release directory passed to the two extraction commands must contain both CSV/ and META/meta.csv. Individual recordings, window-level data, predictions and worker scores stay local. The aggregate tables and figures in this repository can be read without dataset access.

From the repository root, install the pinned packages in a Python environment. Replace /path/to/EmoWorker_v2 below with the unpacked release directory.

~~~sh
python -m pip install -r requirements.txt
python analysis/extract_call_windows.py --data "/path/to/EmoWorker_v2"
python analysis/evaluate_passive_models.py
python analysis/calibrate_from_one_rating.py
python analysis/compare_feedback_across_calls.py
python analysis/evaluate_checkin_timing.py
python analysis/evaluate_response_precision.py
python analysis/compare_stress_and_effort.py
python analysis/compare_sensor_modalities.py --data "/path/to/EmoWorker_v2"
python analysis/evaluate_sensors_after_feedback.py
python analysis/evaluate_history_and_response_errors.py
python analysis/validate_study_outputs.py
~~~

The analysis writes aggregate CSVs to [results](results/) and participant-level intermediates to the Git-ignored private_local/ directory. The last command checks cohort size, prediction bounds, disjoint window pairs and identical evaluation windows across feedback sources. The [figures](figures/) directory contains selected exports from the original analysis.

## Interpretation and attribution

This is an exploratory secondary analysis of two difficult simulated calls per worker and four customer actors. Repeated windows from one worker are related. Uncertainty intervals resample workers and leave the fitted predictions fixed. They are unadjusted for multiple comparisons. The strongest result concerns the source and wording of personal feedback. The study provides limited evidence that additional sensors improve prediction after an exact rating, and it does not establish that the calibration rule is globally new.

**Data:** Lee et al., [EmoWork dataset descriptor](https://doi.org/10.1038/s41597-025-06531-2). Access to the original recordings and features is governed by the dataset provider.

**Related work:** Park et al., [Hide-and-seek](https://doi.org/10.1145/3678593), on multimodal recognition in call-center interactions.

**Analysis:** Shubham Negi.
