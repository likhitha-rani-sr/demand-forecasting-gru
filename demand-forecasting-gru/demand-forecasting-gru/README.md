# Demand Forecasting using GRU (Deep Learning)

Supermarket product demand forecasting with a 2-layer GRU (PyTorch).
Predicts the next 7 days of demand per item from the previous 28 days plus
seasonal features (weekday, day-of-year, weekend, holiday, promo).
Evaluated with RMSE, MAE and MAPE against a seasonal-naive baseline.

## Run
```
pip install -r requirements.txt
python gru_demand_forecast.py --demo                      # built-in simulated supermarket data (named items)
python gru_demand_forecast.py --kaggle comp:demand-forecasting-kernels-only   # real Kaggle data (needs kaggle.json)
python gru_demand_forecast.py --csv train.csv             # Kaggle train.csv downloaded manually
```
Kaggle dataset: https://www.kaggle.com/c/demand-forecasting-kernels-only

## Results (demo data, last 90 days, 7-day-ahead)
| | GRU | Seasonal-naive |
|---|---|---|
| RMSE | 23.22 | 32.86 |
| MAE | 16.40 | 23.32 |
| MAPE % | 13.43 | 18.84 |

Outputs: `metrics.csv`, `future_forecast.csv`, `forecast_plots.png`, `training_history.json`, `gru_demand.pt`.
