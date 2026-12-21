# Supply Chain Decision Agent

**Stage 3.2 · Demand forecasting and workforce scheduling** | [中文说明](README.zh-CN.md) | [Reproduce](docs/reproduce.md)

At 16:00, how many people should start each shift tomorrow? This project uses Olist order arrivals to forecast demand, plan shifts and replay a FIFO queue in a simulated warehouse. Staffing, productivity and costs are assumptions. The decision agent is planned.

Python 3.13 · pandas · DuckDB · LightGBM · Optuna · TreeSHAP · SciPy / HiGHS · pytest

## What happened over 89 days

**The solver minimized planned cost every day, yet only 42.69% of orders finished within four hours.** From June 1 to August 28, 2018, 8,091 of 18,952 orders met the target. After seven warm-up days, each plan uses only information available by 16:00 the previous day to estimate the midnight queue. Independent enumeration of 42,924 feasible shift combinations per day confirmed all 89 daily MILP objectives. Savings versus a fixed roster remain untested.

![Daily arrivals, capacity and four-hour completion](reports/staffing/01_service.png)

**Why was 95% out of reach?** Even granting full use of all 250 daily slots, at least 250 orders would already be waiting each morning from August 4 through 25. With strict FIFO, 4,519 orders arriving at 00:00 through 20:00 on those dates must miss the deadline. The resulting **76.16% upper bound** applies to this trace and these constraints. It is not a performance estimate. [Daily bounds](reports/staffing/capacity_bound.csv) · [Queue plot](reports/staffing/02_bound.png)

**Holdout results reversed the validation ranking.** The frozen four-hour M6 allocation had higher hourly WAPE than direct M6 (34.23% vs 32.26%) but lower peak shortfall (21.09% vs 23.50%). The scheduling experiment retained the prespecified allocation. [Forecast comparison](reports/holdout/scenarios.csv) · [Protocol](configs/holdout_v1.json)

[Model, Chinese](reports/3.1_仓库人力排班MILP数学建模报告.docx) · [Analysis, Chinese](reports/3.2_仓库人力排班优化与可行性验证.docx) · [Solver](src/staffing.py) · [Shift heatmap](reports/staffing/05_shifts.png) · [Schedules](reports/staffing/schedule.csv) · [Metrics](reports/staffing/summary.csv)

## Earlier forecasting experiments · validation

![Validation WAPE for comparable forecasts and the cost of targeting higher demand quantiles](docs/validation.png)

The April–May 2018 validation window contains **61 forecast dates, 13,812 orders, 1,464 hours and 366 four-hour blocks**. Lower WAPE is better. Compare methods within each row because aggregation can cancel errors.

| Evaluation window | Reference | LightGBM M6 | Reduction |
|---|---:|---:|---:|
| 1 hour | 35.30% · 8-week mean | 31.86% | 3.44 pp |
| 4 hours | 25.53% · prior week | 20.24% | 5.29 pp |
| 1 hour after historical allocation | 35.24% · prior-week blocks | 31.08% | 4.17 pp |

- **Granularity.** Splitting M6 block forecasts by smoothed historical shares lowered hourly WAPE from 31.86% to 31.08%. Peak shortfall rose from 21.07% to 21.76%. A direct comparison of both staffing policies remains open.
- **Stability.** Over the first 52 days, hourly M6 scored 29.87% against 29.53% for the eight-week mean. Much of the full-period improvement came during the late-May downturn. [Sensitivity check](reports/ml/first52.csv)
- **Tuning.** Optuna ran 30 trials per resolution on five training-only folds. The selected settings scored 35.30% and 20.46% on validation. Both trailed the original M6. [Search code](src/optimize.py) · [Results](reports/optimization/scores.csv)
- **Risk.** Hourly Q50 reached 30.88% WAPE but missed 25.20% of peak demand. Q80 cut that shortfall to 9.66% while overpredicting total demand by 31.47%. These are forecast errors. Quantile-based shifts remain untested. [Quantiles](reports/optimization/quantiles.csv)

WAPE = sum of absolute errors / total actual demand. Peak shortfall = sum of positive shortfalls in peak windows / actual demand in those windows. Peaks exceed the training P90, 15 orders per hour or 56 per four-hour block. Quantile coverage measures the share of windows at or below a forecast.

## How the experiments work

1. [Aggregate orders](src/prepare.py) by purchase time, including later cancellations. Preserve source timestamps. Olist is a marketplace, so these arrivals are a proxy for warehouse workload.
2. [Build 29 features](src/features.py) from calendar, lag, same-slot and rolling statistics. A window must end by the previous day's 16:00 cutoff. Unavailable prior-day lags fall back to the previous week.
3. [Replay baselines](src/baselines.py) and [refit ML models](src/ml.py) daily on an expanding history. Only completed labels can enter fitting, including earlier observations from the validation period. Historical allocation uses predicted totals and the previous eight weeks of hourly shares with add-one smoothing.
4. [Remove feature groups](src/opt_reference.py), explain each forecast with native TreeSHAP, and compare Q50/Q70/Q80/Q90. Sorting each row removes quantile crossings but does not guarantee calibration.

Training starts 2017-02-01. After warm-up, targets start 2017-03-30. Validation runs 2018-04-01 through 2018-05-31. **2018-06-01 through 2018-08-28 is the holdout window.** The full grid was checked for integrity. See the holdout results above.

## Project status

| Module | Status |
|---|---|
| Data checks, hourly and four-hour grids, EDA and leakage tests | Complete |
| M0–M3 baselines, M4 ridge, M5 random forest, M6–M8 LightGBM | Complete |
| Optuna, group ablation, TreeSHAP, quantile calibration checks | Complete |
| Independent holdout evaluation | Complete |
| Constrained workforce scheduling and queue simulation | Complete for the base scenario |
| Fixed roster comparison and resource scenarios | Planned |
| Decision agent, tool calls and policy evaluation | Planned |

[Validation metrics](reports/ml/scores.csv) · [Ablation results](reports/optimization/ablation.csv) · [SHAP comparison](reports/optimization/04_shap.png) · [Data contract in Chinese](docs/contract.md)

## Reproduce

[Setup and run instructions / 复现步骤](docs/reproduce.md) include the source fingerprint, exact commands and tests. The offline HTML reports are in Chinese. Download the [v0.1.0 validation reports](https://github.com/norilee-ship-it/supply-chain-decision-agent/releases/download/v0.1.0/forecasting-reports-v0.1.0.zip) to view them without running Python.

Data credit goes to Olist for the [Brazilian E-Commerce Public Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). [Attribution and reuse](DATA_NOTICE.md) covers the derived summaries. Raw orders and the local database are excluded.
