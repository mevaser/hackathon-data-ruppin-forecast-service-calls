# [![Ruppin Data Hackathon — open the interactive demo](.github/cover.png)](https://mevaserzehoray.com/ruppin/index.html?lang=en)

**[Try the demo](https://mevaserzehoray.com/ruppin/index.html?lang=en) · [Improved code](https://github.com/mevaser/hackathon-data-ruppin-forecast-service-calls/tree/engineering/forecast-quality) · [Test results](https://github.com/mevaser/hackathon-data-ruppin-forecast-service-calls/actions/runs/51670589882) · [Original version](https://github.com/mevaser/hackathon-data-ruppin-forecast-service-calls/tree/cbba2de7678a6283be328cb3cb1279d9778e3df3)**

> **Engineering follow-up** — I compared daily forecasts in chronological order and tested how well closure probabilities matched observed outcomes.

**3rd place at Ruppin Academic Center** · [Try the forecasting game and dashboard](https://mevaserzehoray.com/ruppin/index.html?lang=en) · [Competition slides](presentation/Hackathon%20Data.pdf)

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
