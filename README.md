# Flood Risk Prediction — Mumbai & Pune

Can daily weather tell us when a city is likely to flood? This project builds a machine learning model that flags flood-risk days in Mumbai and Pune, using 14 years of real weather data and India's national flood record.

**Result:** a Random Forest reaches **ROC-AUC 0.90 on held-out test data** (0.89 cross-validated), about 0.10 above a logistic regression baseline. On the 26 July 2005 Mumbai deluge, a day the model never saw, it gives a flood probability of **0.54**, far above any surrounding day.

## The data

| Source | What it gives | Coverage |
| --- | --- | --- |
| [NASA POWER](https://power.larc.nasa.gov/) | Daily rainfall, temperature, humidity, wind at the Santacruz (Mumbai) and Shivajinagar (Pune) stations | 2010–2023 |
| [India Flood Inventory v3](https://doi.org/10.5281/zenodo.11275211) (IIT Delhi HydroSense Lab) | Every recorded flood event in India with dates and affected districts | 1967–2023 |

Each city-day is labelled a flood day if an inventory event covering that city spans that date. The final dataset has **10,226 daily rows and 477 flood days (4.7%)**, so the classes are heavily imbalanced.

Before settling on these sources I tested two popular Kaggle flood datasets. Cross-validation showed one was synthetic noise and the other deterministic, so I dropped both and built the dataset from primary sources instead.

## Approach

1. **Features.** Floods follow saturated ground, not single storms, so the model gets rolling rainfall totals (1, 3, 7 and 14 days) alongside temperature, humidity, wind, month, a monsoon flag and the city.
2. **Split.** 70% train, 15% validation (for threshold tuning), 15% untouched test set, all stratified.
3. **Models.** Logistic regression baseline, Random Forest (main model) and XGBoost (comparison), all with class weighting for the imbalance.
4. **Evaluation.** 5-fold stratified cross-validation, ROC-AUC, precision-recall, a cost-based decision threshold (a missed flood costs far more than a false alarm), a calibration check, and an out-of-sample test on the 2005 deluge.

## Findings

- Multi-day cumulative rainfall is the strongest predictor, consistent with how catchments flood.
- Random Forest and XGBoost are effectively tied at this data size; Random Forest edges ahead.
- The model is under-confident: when it says 30%, floods happen less often than that, so the probabilities need calibration before being used as real risk scores.

## Limitations

- Flood labels are at district level, not street level.
- NASA POWER smooths extreme local rain (the 2005 event reads ~211 mm versus 944 mm at the gauge).
- It classifies today's risk from today's weather; a true forecast would shift the target forward a day and use lagged features only.
- Trained on two cities, so it would need retraining elsewhere.

## Run it

Open `flood_risk_prediction.ipynb` in Google Colab or Jupyter and run all cells. The notebook downloads both datasets itself (no API keys needed).

```
pip install -r requirements.txt
```

## Tools

Python · pandas · NumPy · scikit-learn · XGBoost · matplotlib · seaborn

## Author

**Harsh Wangikar** — Master of Business Analytics (Extension), University of Technology Sydney
[LinkedIn](https://www.linkedin.com/in/harshwangikar) · harshwangikar14@gmail.com
