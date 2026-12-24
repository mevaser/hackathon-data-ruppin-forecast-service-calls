# [![Ruppin Data Hackathon — open the interactive demo](.github/cover.png)](https://mevaserzehoray.com/ruppin/index.html?lang=en)

**3rd place at Ruppin Academic Center** · [Try the forecasting game and dashboard](https://mevaserzehoray.com/ruppin/index.html?lang=en) · [Competition slides](presentation/Hackathon%20Data.pdf)

## Engineering evolution

**Which forecast would I put in front of a dispatcher?** I revisited the team's submission using a chronological test. For total daily volume, a simple weekday baseline had the smallest average error among these four methods.

| Daily demand · Jan–Feb 2025 | Mean absolute error, calls per day ↓ |
| --- | ---: |
| Same weekday over 12 weeks | **9.26** |
| CatBoost · Poisson | 10.78 |
| Previous week | 10.83 |
| Trailing 28 days | 18.38 |

These are saved results from the follow-up study on 59 dates. The original competition placement belongs to the team submission.

**When will an individual request close?** We evaluated 2,288 requests with a full week of follow-up, including 117 without a recorded closing time. The calibration selected on 2024 folds did not improve mean Brier in 2025. Platt helped on three horizons in retrospect and slightly worsened the weekly score. The demo keeps it optional pending another test window.

| Brier ↓ | 24h | 48h | 72h | 7 days |
|---|---:|---:|---:|---:|
| Raw | .20053 | .17275 | .15011 | **.09414** |
| Platt · exploratory | **.19839** | **.17094** | **.14859** | .09485 |

### Run the offline example

Use Python 3.12 in a fresh environment. No account, credentials or municipal records required.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m forecast
```

The seeded synthetic run uses fewer training iterations for speed. It exercises the pipeline and prints a weekday sensitivity example. The historical results above require the private dataset.

```mermaid
flowchart LR
  A[Local input] --> B[Coverage and time checks]
  B --> C[Daily volume]
  B --> D[Intake features]
  C --> E[Daily MAE and peak shortfall]
  D --> F[Four closure horizons]
  F --> G[Forward calibration and Brier scores]
  F --> H[What if the day changes?]
```

[Evaluation protocol](docs/engineering.md) · [Forecast package](forecast/) · [Regression tests](tests/) · [CI workflow](.github/workflows/forecast.yml)

### Original competition work

How many service requests should Emek Hefer expect, and how long might they take to resolve? Our team used historical municipal records to explore both questions. In the demo, make a prediction and compare it with the model and the actual outcome.

## My contribution

I worked on preprocessing, modeling and LSTM evaluation. I introduced explainable AI (XAI) to the team so we could investigate individual forecasts. A useful question for a dispatcher was **what would have to change for this forecast to be different?**

We used LIME to approximate the model's behavior near an individual prediction and counterfactual examples to explore alternative inputs. These explanations describe model behavior and cannot establish cause and effect.

## Engineering decisions

- **Separate the prediction tasks.** A forecast of request volume helps with staffing. Handling time is a separate question about individual cases.
- **Give the model context.** We combined request records with weather, calendar and service categories.
- **Compare model families.** We tried tree ensembles, an MLP and LSTM models for volume, and an LSTM for handling time. We considered MAE, RMSE and R² together. MAE expresses the typical absolute error in the original units.

## Explore the original work

1. [Explore the records](notebooks/Data_Exploration_EDA.ipynb) and [inspect the preparation steps](notebooks/Data_Preprocessing_EDA.ipynb).
2. Compare [tree models](notebooks/GB_XGB_No_TempR.ipynb) with the [LSTM notebook](notebooks/LSTM_Model.ipynb).
3. Review the [handling-time model](notebooks/LSTM_TreatmentDuration_Predictor.ipynb) and [figures](images/).

The notebooks document the competition submission. Reproducing training requires the original municipal data, which is excluded from this repository. The portfolio includes later work on chronological evaluation and closure probabilities. The competition placement applies to the original submission.

## Contributors

- [@mevaser](https://github.com/mevaser) – modeling, preprocessing, and LSTM evaluation
- [@galazulay3](https://github.com/galazulay3) – modeling, creative feature engineering, and joint data preparation

---

## License

This project is open for educational use and collaboration. Credit is appreciated.
