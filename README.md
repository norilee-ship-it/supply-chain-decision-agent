# Supply Chain Decision Agent

**v0.1.0 · Demand forecasting preview**  |  [中文说明](README.zh-CN.md)  |  [Release & offline reports](https://github.com/norilee-ship-it/supply-chain-decision-agent/releases/tag/v0.1.0)

At 16:00, how much demand should a warehouse plan for tomorrow? This project uses public Olist order arrivals to compare hourly forecasting with four-hour forecasts allocated back to hours. **This release covers forecasting.** Staffing optimization and the decision agent are planned.

Python 3.13 · pandas · DuckDB · scikit-learn · LightGBM · Optuna · TreeSHAP · pytest

![Validation WAPE for comparable forecasts and the cost of targeting higher demand quantiles](docs/validation.png)

## What the backtest found

The April–May 2018 validation window contains **61 forecast dates, 13,812 orders, 1,464 hours and 366 four-hour blocks**. Lower WAPE is better. Compare methods within each row because aggregation can cancel errors.

| Evaluation window | Reference | LightGBM M6 | Reduction |
|---|---:|---:|---:|
| 1 hour | 35.30% · 8-week mean | 31.86% | 3.44 pp |
| 4 hours | 25.53% · prior week | 20.24% | 5.29 pp |
| 1 hour after historical allocation | 35.24% · prior-week blocks | 31.08% | 4.17 pp |

- **Granularity.** Splitting M6 block forecasts by smoothed historical shares lowered hourly WAPE from 31.86% to 31.08%. Peak shortfall rose from 21.07% to 21.76%. A staffing simulation is needed to value that trade-off.
- **Stability.** Over the first 52 days, hourly M6 scored 29.87% against 29.53% for the eight-week mean. Much of the full-period improvement came during the late-May downturn. [Sensitivity check](reports/ml/first52.csv)
- **Tuning.** Optuna ran 30 trials per resolution on five training-only folds. The selected settings scored 35.30% and 20.46% on validation. Both trailed the original M6. [Search code](src/optimize.py) · [Results](reports/optimization/scores.csv)
- **Risk.** Hourly Q50 reached 30.88% WAPE but missed 25.20% of peak demand. Q80 cut that shortfall to 9.66% while overpredicting total demand by 31.47%. These are forecast errors. Staffing cost and service levels remain unmeasured. [Quantiles](reports/optimization/quantiles.csv)

WAPE = sum of absolute errors / total actual demand. Peak shortfall = sum of positive shortfalls in peak windows / actual demand in those windows. Peaks exceed the training P90, 15 orders per hour or 56 per four-hour block. Quantile coverage measures the share of windows at or below a forecast.

## How the experiments work

1. [Aggregate orders](src/prepare.py) by purchase time, including later cancellations. Preserve source timestamps. Olist is a marketplace, so these arrivals are a proxy for warehouse workload.
2. [Build 29 features](src/features.py) from calendar, lag, same-slot and rolling statistics. A window must end by the previous day's 16:00 cutoff. Unavailable prior-day lags fall back to the previous week.
3. [Replay baselines](src/baselines.py) and [refit ML models](src/ml.py) daily on an expanding history. Only completed labels can enter fitting, including earlier observations from the validation period. Historical allocation uses predicted totals and the previous eight weeks of hourly shares with add-one smoothing.
4. [Remove feature groups](src/opt_reference.py), explain each forecast with native TreeSHAP, and compare Q50/Q70/Q80/Q90. Sorting each row removes quantile crossings but does not guarantee calibration.

Training starts 2017-02-01. After warm-up, targets start 2017-03-30. Validation runs 2018-04-01 through 2018-05-31. **2018-06-01 through 2018-08-28 is reserved for final evaluation.** The full grid was checked for integrity. Reported performance is validation only.

## Project status

| Module | Status |
|---|---|
| Data checks, hourly and four-hour grids, EDA and leakage tests | Complete |
| M0–M3 baselines, M4 ridge, M5 random forest, M6–M8 LightGBM | Complete |
| Optuna, group ablation, TreeSHAP, quantile calibration checks | Complete |
| Independent holdout evaluation | Planned |
| Constrained workforce scheduling and queue simulation | [Scenario inputs only](configs/scenarios.json) |
| Decision agent, tool calls and policy evaluation | Planned |

[Validation metrics](reports/ml/scores.csv) · [Ablation results](reports/optimization/ablation.csv) · [SHAP comparison](reports/optimization/04_shap.png) · [Data contract in Chinese](docs/contract.md)

## Reproduce

[Setup and run instructions / 复现步骤](docs/reproduce.md) include the source fingerprint, exact commands and tests. The offline HTML reports are in Chinese. Download the [report bundle](https://github.com/norilee-ship-it/supply-chain-decision-agent/releases/download/v0.1.0/forecasting-reports-v0.1.0.zip) to view them without running Python.

Data credit goes to Olist for the [Brazilian E-Commerce Public Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). [Attribution and reuse](DATA_NOTICE.md) covers the derived summaries. Raw orders and the local database are excluded.
