# Forecasting the >2 MeV electron flux at geostationary orbit

Machine learning forecasts of the daily >2 MeV electron flux measured by GOES-16, 1 to 3 days ahead, with a separate evaluation during geomagnetic storms.

Relativistic electrons in the outer Van Allen belt damage satellite electronics through internal charging. Operators want to know a day or more in advance when the flux will be high. This project builds that forecast from public NOAA and NASA data, compares four models, and checks how each one behaves during storms, including the May 2024 superstorm (Dst = −406 nT).

![Daily >2 MeV electron flux and Dst, 2018-2024](figures/fig1_overview.png)

## Results

Test year: 2024, never used for training or model selection. Errors are in log10 flux units. Skill is `1 − MSE / MSE(persistence)`: above 0 means the model beats the forecast "tomorrow equals today".

| Model | RMSE 1 day | RMSE 2 days | RMSE 3 days | Skill 1 day | Skill 2 days | Skill 3 days |
|---|---|---|---|---|---|---|
| Persistence | 0.222 | 0.319 | 0.370 | 0 | 0 | 0 |
| Ridge regression | 0.223 | 0.331 | 0.401 | −0.01 | −0.08 | −0.18 |
| Gradient boosting | **0.195** | **0.273** | **0.320** | **0.23** | **0.27** | **0.25** |
| Neural network (MLP) | 0.239 | 0.336 | 0.382 | −0.16 | −0.11 | −0.07 |

During storm windows (minimum Dst ≤ −50 nT between the forecast day and the target day; 70 to 101 days depending on horizon):

| Model | RMSE 1 day | RMSE 2 days | RMSE 3 days |
|---|---|---|---|
| Persistence | 0.322 | 0.444 | 0.500 |
| Gradient boosting | **0.308** | **0.399** | **0.426** |
| Neural network (MLP) | 0.439 | 0.555 | 0.558 |

![Skill against persistence by horizon, on all, quiet and storm days](figures/fig4_skill.png)

### What the results show

1. **Gradient boosting is the only model that beats persistence at every horizon, on quiet and storm days.** It reduces squared error by about 25 % on all days. Its advantage over persistence grows with horizon during storms: 9 % at 1 day, 28 % at 3 days.
2. **The neural network works on quiet days and fails during storms.** It had the lowest error of all models on the 2023 validation year and beats persistence on quiet days in 2024 (skill 0.31 at 1 day). During storms it is the worst model. The May 2024 storm drove the solar wind and Dst far outside anything in the 2018–2023 training data, and the network extrapolated badly. Tree models cannot predict outside the range of values they were trained on, which makes them safer here.
3. **Validation scores did not predict storm performance.** 2023 had few strong storms. A model chosen on an average year can still fail on an extreme one, so storm-time evaluation has to be separate.
4. **Today's flux carries most of the information.** In the gradient boosting model, the current flux matters most, followed by solar wind dynamic pressure, IMF Bz, and the flux trend (see `figures/fig5_feature_importance.png`).

### The May 2024 superstorm

![1-day-ahead forecasts during May 2024](figures/fig3_may2024_storm.png)

The flux dropped during the storm main phase (10–11 May), then rose by more than an order of magnitude during the recovery (14–15 May). Both ML models predicted the rise one to two days too early, on 12–13 May. Persistence lags by one day, as it does by construction. None of the models predicted the sudden drop on 17 May.

## Data

| Source | Product | Use |
|---|---|---|
| NOAA NCEI | [GOES-16 SEISS MPS-HI L2, 5-minute averages](https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes/goes16/l2/data/mpsh-l2-avg5m/) | >2 MeV integral electron flux (E11) and differential channels E1–E10 |
| NASA SPDF | [OMNI2 hourly](https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/) | Solar wind speed, density, dynamic pressure, IMF Bz, Kp, Dst, AE |

- **Period:** 2018–2024. 2,534 of 2,557 days have GOES data.
- **Processing:** for each 5-minute record I take the median over the 5 MPS-HI telescopes, then the hourly median, then the daily mean of log10 flux. Days with fewer than 18 valid hours are dropped.
- **File format change:** files from 27 April 2022 onward (version 2) rename the time variable from `L2_SciData_TimeStamp` to `time`. The downloader handles both.

## Method

- **Target:** daily mean of log10 >2 MeV flux on day t + h, for h = 1, 2 and 3 days. The forecast is issued at the end of day t.
- **Features (34):**
  - flux today and on the 3 previous days, and the change from yesterday;
  - flux 26 days earlier, for 27-day solar rotation recurrence;
  - lower-energy "seed" electron channels (~380 keV, ~900 keV, ~1.5 MeV);
  - solar wind speed, density, dynamic pressure and southward IMF;
  - Kp, Dst and AE, today and yesterday.
- **Split:** chronological, with no shuffling. Train 2018–2022, validation 2023, test 2024.
- **Models:**
  - persistence;
  - ridge regression;
  - gradient-boosted trees (`HistGradientBoostingRegressor`);
  - multilayer perceptron (`MLPRegressor`).
- **Model selection:** each model's hyperparameters were chosen by error on the 2023 validation year. The chosen model was then refit on 2018–2023 and run once on 2024.
- **What the models predict:** the change in log flux from today, not the flux itself. Mean flux in 2024 was about 0.4 orders of magnitude lower than in 2018–2023, and the day-to-day change is more stable across years than the level.
- **Metrics:** RMSE, prediction efficiency, correlation, and skill against persistence. Each is reported on all days, quiet days and storm windows.

## Limitations

- **Test results influenced two choices.** I chose to predict the change, and to widen the neural network's hyperparameter grid, after seeing early 2024 results. Both choices are documented above. Hyperparameters were still picked only on 2023. A clean check would test on 2025 data.
- **Noise floor:** the >2 MeV channel has a background level near 10^1.3–10^1.5 that hides the lowest fluxes, and this floor drifts over time (it is lower in 2024). The compressed range lowers every model's scores.
- **Possible proton contamination:** solar energetic proton events can contaminate the electron channels. I did not remove these periods.
- **Resolution:** daily means hide the strong day-night variation along the orbit. Hourly forecasts would need local time as a feature.
- **Sample size:** about 2,000 training days is small for a neural network. A sequence model such as an LSTM, trained on hourly data and several satellites, could do better.

## Reproduce

```bash
pip install -r requirements.txt
python src/download_goes.py 2018-01-01 2024-12-31   # ~20 min, 2 GB downloaded, 20 MB kept
python src/download_omni.py 2018 2024
python src/build_dataset.py
python src/train_evaluate.py
python src/make_figures.py
```

`results/` holds all metrics (`metrics.csv`, `metrics.md`), the test predictions, the chosen hyperparameters and the validation scores.

## Next steps

- Test on 2025 GOES-16 data as an independent year.
- Train a PyTorch LSTM on hourly sequences and compare it with gradient boosting during storms.
- Add GOES-18 (GOES-West) to forecast at a second longitude.
- Give probabilistic forecasts (quantile regression) so operators get a risk level, not one number.

