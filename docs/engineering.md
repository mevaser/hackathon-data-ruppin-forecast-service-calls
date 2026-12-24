## Data and evaluation contract

The historical notebook paths are preserved. The Python package is a standalone reconstruction of the subsequent evaluation. It trains four binary CatBoost models, orders their cumulative probabilities and compares six calibration strategies. The volume task compares three historical rules with Poisson CatBoost.

### Optional local data

Run `python -m forecast --csv /local/requests.csv --coverage /local/coverage.json`. Keep both files outside the repository. Output contains aggregate metrics only. Python 3.12 and the dependencies in requirements.txt are sufficient.

Required UTF-8 CSV fields are תאריך פתיחה (DD/MM/YYYY), שעת פתיחה (HH:MM), נושא, נושא משנה and תאריך סגירה (DD/MM/YYYY HH:MM or empty). Use local civil time consistently. Supply topics and subtopics as known at intake. Later recoding can bias the evaluation. Coverage is an explicit predeclared taxonomy and a list of dates without observations, e.g. `{"topics":["water","roads"],"missing":["2024-06-02"]}`. Every other date from January 2024 through February 2025 is assumed fully covered. The example is illustrative. No municipal data is included.

### How to read the results

- Demand is a one-day forecast with observed history refreshed daily. Each day × topic exists once. A missing day is excluded, a covered day without calls counts as zero. For each method the report includes total daily MAE and mean positive shortfall on days at or above the observed 90th percentile.
- The closure target is a **recorded** close by 24, 48, 72 or 168 hours. An absent timestamp counts as no recorded close. The timestamped-only row is a sensitivity check and can be biased. A full seven-day follow-up is required even for the first horizon.
- Starting May 2024, generate out-of-sample forecasts in two-month blocks. For each subsequent block fit calibrators only to older predictions with mature labels. Select the lowest mean validation Brier score, refit calibration on eligible 2024 predictions and evaluate January–February 2025 once. Lower Brier means less squared probability error. Raw, offset, Platt, beta, isotonic and 24h-only isotonic scores are reported. Cross-horizon ordering is enforced.
- Local alternatives vary the date while holding time, topic and subtopic fixed. Only weekday changes in the classifier. Seven days later should have identical predictions. Differences express model sensitivity, not the effect of delaying a real request.
- The time boundary tests mutate future outcomes and verify that earlier features and calibration selection do not change. The original notebooks remain historical evidence. Their random splits and group-level targets are unsuitable benchmarks for this daily task.
